"""Local STS2 Mod connection. Never synthesize cursor or keyboard input."""

import ctypes as C
from ctypes import wintypes as W
import json
import sys
import time
from uuid import uuid4

from ..capture import WindowsCapture


ERRORS = {
    1: "操作已过期，请重新采集。",
    2: "仅限单人战斗。",
    3: "请先关闭菜单，等待玩家回合和手牌就绪。",
    4: "可操作手牌数量或位置不一致。",
    5: "回合、牌名、升级情况或费用未通过核对。",
    6: "敌人位置或目标类型不一致。",
    7: "当前无法对该目标出牌。",
    8: "游戏未接受这次出牌。",
    9: "出牌接口异常，请检查 Mod 版本。",
}


def _name(pid):
    return rf"\\.\pipe\GuanyiPlay.v3.{pid}"


def _kernel():
    k = C.WinDLL("kernel32", use_last_error=True)
    count = C.POINTER(W.DWORD)
    for name, args, result in (
        ("WaitNamedPipeW", [W.LPCWSTR, W.DWORD], W.BOOL),
        ("CreateFileW", [W.LPCWSTR, W.DWORD, W.DWORD, W.LPVOID, W.DWORD, W.DWORD, W.HANDLE], W.HANDLE),
        ("CloseHandle", [W.HANDLE], W.BOOL),
        ("GetNamedPipeServerProcessId", [W.HANDLE, count], W.BOOL),
        ("WriteFile", [W.HANDLE, W.LPCVOID, W.DWORD, count, W.LPVOID], W.BOOL),
        ("PeekNamedPipe", [W.HANDLE, W.LPVOID, W.DWORD, count, count, count], W.BOOL),
    ):
        fn = getattr(k, name)
        fn.argtypes, fn.restype = args, result
    return k


def available(window):
    return sys.platform == "win32" and bool(_kernel().WaitNamedPipeW(_name(window.pid), 1))


def encode(payload, action, *, session=None, batch=None, offset=0, energy=None, start=True):
    op = action["action"]
    if op not in ("play_card", "end_turn", "settle", "ended", "next_turn"):
        raise ValueError("未知操作。")
    enemies = payload["enemies"]
    message = dict(action=op, issued=time.time_ns() // 1_000_000, turn=payload["turn"],
                   session=session or uuid4().hex, batch=batch or uuid4().hex, start=start,
                   offset=offset, count=len(payload["hand"]), enemies=len(enemies),
                   energy=payload["player"]["energy"] if energy is None else energy)
    if op in ("play_card", "end_turn"):
        message["alive"] = action.get("expected_alive", [True] * len(enemies))
    if op == "end_turn":
        # The Mod rejects any playable card in a slot sent as (None, None).
        # This also catches an unexpected free play after a draw.
        message["hand"] = [
            (None, None) if (action.get("require_unplayable") or c.get("playable") is False
                             or "不能被打出" in c.get("keywords", []))
            else (c["name"], c["cost"]) for c in action.get("expected_hand", payload["hand"])
        ]
    if op == "play_card":
        index, target = action["card_index"], action["target_index"]
        card = payload["hand"][index]
        if type(card.get("upgraded")) is not bool or type(card.get("cost")) is not int:
            raise ValueError("费用或升级状态不明确，请先核对。")
        if target is not None and (not enemies[target].get("name") or any(not e.get("hp") for e in enemies)):
            raise ValueError("敌人名称或位置待核对。")
        expected = action.get("expected_card", card)
        message.update(index=index, card=expected["name"], cost=action.get("cost", card["cost"]), upgraded=expected["upgraded"],
                       target=-1 if target is None else target,
                       enemy=None if target is None else enemies[target]["name"])
    data = json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(data) > 1024:
        raise ValueError("出牌信息过长。")
    return len(data).to_bytes(2, "little") + data


def _check_window(window, size):
    cap = WindowsCapture()
    u = cap.u
    previous = None
    if hasattr(u, "SetThreadDpiAwarenessContext"):
        previous = u.SetThreadDpiAwarenessContext(C.c_void_p(-4))
    try:
        current = cap.info(window.hwnd)
        rect = W.RECT()
        if (current.pid != window.pid or current.process != window.process
                or u.IsIconic(window.hwnd) or not u.IsWindowVisible(window.hwnd)
                or not u.GetClientRect(window.hwnd, C.byref(rect)) or (rect.right, rect.bottom) != size):
            raise ValueError("游戏窗口已变化或最小化。")
    finally:
        if previous:
            u.SetThreadDpiAwarenessContext(previous)


def send(window, size, payload, action, cancel, **context):
    """Wait only on an explicit busy response. A lost acknowledgement is never retried."""
    wait_turn = action["action"] == "next_turn"
    deadline = time.monotonic() + 6
    while not cancel.is_set():
        status = _request(window, size, payload, action, cancel, context)
        if status == 0:
            return "accepted"
        if status == 11:
            return "finished"
        if status == 12:
            return "replan"
        if status != 10:
            raise RuntimeError(ERRORS.get(status, "无法识别出牌接口响应。"))
        if not wait_turn and time.monotonic() >= deadline:
            raise RuntimeError("游戏仍在结算，或需要手动选择。")
        cancel.wait(.15 if wait_turn else .025)
    raise ValueError("已停止。")


def _request(window, size, payload, action, cancel, context):
    if sys.platform != "win32":
        raise ValueError("后台出牌仅支持 Windows。")
    _check_window(window, size)
    k = _kernel()
    # GENERIC_READ | GENERIC_WRITE, OPEN_EXISTING, SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION.
    # The server recreates the pipe after each response. WaitNamedPipe can fail
    # immediately in that short gap. Only reconnect before writing anything.
    deadline = time.monotonic() + .65
    while not cancel.is_set():
        pipe = k.CreateFileW(_name(window.pid), 0xc0000000, 0, None, 3, 0x110000, None)
        if pipe != W.HANDLE(-1).value:
            break
        if C.get_last_error() not in (2, 231) or time.monotonic() >= deadline:
            raise ValueError("未连接出牌接口，请启用新版 Mod 并重启游戏。")
        cancel.wait(.006)
    else:
        raise ValueError("已停止。")
    try:
        pid, written = W.DWORD(), W.DWORD()
        if not k.GetNamedPipeServerProcessId(pipe, C.byref(pid)) or pid.value != window.pid:
            raise ValueError("出牌接口与游戏进程不符。")
        packet = encode(payload, action, **context)
        if cancel.is_set():
            raise ValueError("已停止。")
        if not k.WriteFile(pipe, packet, len(packet), C.byref(written), None) or written.value != len(packet):
            raise RuntimeError("未能完整投递出牌请求。")
        deadline = time.monotonic() + 1.5
        status = C.c_ubyte()
        while time.monotonic() < deadline:
            if not k.PeekNamedPipe(pipe, C.byref(status), 1, C.byref(written), None, None):
                break
            if written.value:
                return status.value
            time.sleep(.005)
        raise RuntimeError("游戏未及时确认指令。")
    finally:
        k.CloseHandle(pipe)
