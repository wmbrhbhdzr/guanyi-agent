"""Execute one checked segment of an automated battle."""

from dataclasses import dataclass, field
import json
import time
from uuid import uuid4

from ..core.errors import GuanyiError, UnreadFrame
from .observation_service import timestamp


def supported(window):
    return bool(window and window.profile == "sts2" and window.supported and
                window.process.lower() in ("slaythespire2.exe", "sts2.exe"))


def first_step(job):
    steps = (job.get("turn_plan") or {}).get("steps")
    return (steps[0] if steps else job.get("proposal")) or {}


def _check_source(job, window, reading, run_id, backend):
    source = job["input"]["source"]
    capture = reading.get("capture") or {}
    if (job.get("restored") or job["state"] != "succeeded" or job.get("game") != "sts2"
            or (job.get("check") or {}).get("ok") is not True
            or job["run_id"] != run_id or job["backend"] != backend):
        raise ValueError("建议未通过检查或已失效，请重新获取。")
    if (not supported(window) or source.get("kind") != "window"
            or not reading.get("ok") or reading.get("game_profile") != "sts2"
            or not reading.get("request_id") or source.get("request_id") != reading["request_id"]
            or not reading.get("capture_hash") or capture.get("pixel_sha256") != reading["capture_hash"]
            or source.get("capture") != capture
            or (capture.get("hwnd"), capture.get("pid"), capture.get("process"))
            != (window.hwnd, window.pid, window.process)):
        raise ValueError("建议与当前游戏窗口或画面不符，请重新采集。")


@dataclass(frozen=True)
class Outcome:
    verified: bool
    message: str
    dispatch_ms: float | None = None
    played: int = 0
    ended_turn: bool = False
    finished: bool = False
    retry_vision: bool = False
    manual: bool = False


@dataclass
class AutoTurn:
    """Pin the window, models, run and encounter for the lifetime of the user's request."""

    full: bool = False
    session: str = field(default_factory=lambda: uuid4().hex)
    scope: tuple | None = None
    number: int | None = None
    position: tuple | None = None
    count: int = 0
    turns: int = 0
    vision_retries: int = 0
    pending_upgrade: str | None = None

    def check(self, job, reading):
        payload = job["input"]["payload"]
        source = reading["capture"]
        scope = (source["hwnd"], source["pid"], source["process"], tuple(source["size"]),
                 job["run_id"], reading.get("backend"), reading.get("model"),
                 job["backend"], job.get("settings", {}).get("model"),
                 (reading.get("battle_memory") or {}).get("battle_id"))
        if self.scope is None:
            self.scope, self.number = scope, payload["turn"]
        if self.scope != scope or self.number != payload["turn"]:
            raise ValueError("窗口、模型、战斗或回合与预期不符，请核对。")
        position = (payload["turn"], payload["hand"], payload["player"], payload["enemies"])
        if self.position == position:
            raise ValueError("结算后未识别到局面变化，已阻止重复出牌。")
        self.position = position

    def advance(self, outcome):
        self.count += outcome.played
        if outcome.played or outcome.ended_turn:
            self.vision_retries = 0
        if outcome.ended_turn:
            self.turns += 1
            self.number += 1


def _automatic(actions, payload, before, capture, cancel, auto, issue, record, progress):
    from ..exec.sts2 import wait_ready

    energy = payload["player"]["energy"]
    batch = uuid4().hex
    played = 0
    ended = False

    def command(action):
        return issue(action, session=auto.session, batch=batch, offset=played, energy=energy,
                     start=not (auto.count or auto.turns or played or ended))

    def result(message, finished=False):
        return Outcome(True, message, record.get("dispatch_ms"), played, ended, finished)

    def done():
        return result("战斗已结束，自动出牌已停止。", True)

    for action in actions:
        op = action["action"]
        if op == "end_turn":
            progress("正在结束回合")
        status = command(action)
        if status == "finished":
            return done()
        if status == "replan":
            if not played:
                raise ValueError("需要重新核对起始局面。")
            break
        if op == "end_turn":
            ended = True
            if command({"action": "ended"}) == "finished":
                return done()
            if not auto.full:
                return result("本回合已结束。")
            progress("本回合已结束，等待下一回合")
            if command({"action": "next_turn"}) == "finished":
                return done()
            break
        played += 1
        record["played"] = played
        energy = action.get("energy_after", energy - action["cost"])
        progress(f"本次已出 {played} 张")

    if not ended and command({"action": "settle"}) == "finished":
        return done()
    progress("等待新回合画面稳定" if ended else "等待出牌效果结算")
    status = wait_ready(capture, before, cancel, next_turn=ended)
    if status == "ended":
        return done()
    if status != "ready" or cancel.is_set():
        raise ValueError("已停止。")
    interrupted = record.get("interrupted_before")
    if not ended and interrupted and interrupted["step"] == played + 1:
        return result(f"第 {played+1} 步未执行，{interrupted['reason']}")
    return result("正在识别新回合。" if ended else "结算完成，正在重新识图决策。")


def play_segment(vision, analyses, analysis_id, window, reading, run_id, backend, cancel, *,
                 auto, progress=lambda message: None):
    """Consume a frame once. Only this worker may dispatch actions from the plan."""
    from ..exec import sts2, bridge
    from .play_plan import automatic_actions, manual_choice

    mode = "full" if auto.full else "turn"
    record = {"analysis_id": analysis_id, "mode": mode, "started_at": timestamp(),
              "state": "rejected", "run_id": run_id, "capture_hash": reading.get("capture_hash"),
              "commands": []}
    path = analyses.out_dir.parent / "executions" / (analysis_id + ".json")
    attempted = False
    previous_position = auto.position
    try:
        with vision.consume_frame(window, reading) as original:
            job = analyses.snapshot(analysis_id)
            _check_source(job, window, reading, run_id, backend)
            auto.check(job, reading)
            actions = automatic_actions(job)
            if job.get("model_sequence"):
                record["model_sequence"] = job["model_sequence"]
                record["adopted_steps"] = job["turn_plan"]["steps"]
            choice = manual_choice(job)
            prefix = len(actions)
            if choice and choice[0] == prefix:
                record["manual_at"] = {"step": prefix + 1, "reason": choice[1]}
            payload = job["input"]["payload"]
            record.update(observation_id=job["observation_id"], revision=job["observation_revision"],
                          hwnd=window.hwnd, pid=window.pid, backend=backend, turn=payload["turn"],
                          model=job.get("model"), vision_model=reading.get("model"))

            def capture():
                frame, current = vision.backend.capture(window)
                if ((current.hwnd, current.pid, current.process) != (window.hwnd, window.pid, window.process)
                        or frame.size != original.size):
                    raise ValueError("窗口或分辨率已变化。")
                return frame

            before = capture()
            try:
                sts2.check_before(original, before, recognition=reading)
            except sts2.HandMotion:
                # A hovered card or animation can obscure the hand for one
                # frame. Check against the original, never adopt a changed hand.
                if cancel.wait(.16):
                    raise ValueError("已停止。")
                record["rechecked_hand"] = True
                before = capture()
                sts2.check_before(original, before, recognition=reading)
            # Use the same frame for the entire prefix. Never relocate a card after the fan moves.
            for index, action in enumerate(actions):
                try:
                    sts2.locate(before, payload, action, recognition=reading, after_play=index > 0)
                except ValueError as exc:
                    if not index:
                        raise
                    record["interrupted_before"] = {"step": index + 1, "reason": str(exc)}
                    actions = actions[:index]
                    break

            def issue(action, **context):
                nonlocal attempted
                op = action["action"]
                control = op not in ("play_card", "end_turn")
                if cancel.is_set() or (not control and analyses.snapshot(analysis_id)["state"] != "succeeded"):
                    raise ValueError("已停止或局面已修改。")
                attempted = True
                event = dict(action=op, card_index=action.get("card_index"),
                             target_index=action.get("target_index"), status="uncertain")
                record["commands"].append(event)
                start = time.monotonic()
                status = bridge.send(window, before.size, payload, action, cancel, **context)
                elapsed = round((time.monotonic() - start) * 1000, 1)
                event.update(status=status, elapsed_ms=elapsed)
                record.setdefault("dispatch_ms", elapsed)
                return status

            outcome = _automatic(actions, payload, before, capture, cancel, auto, issue, record, progress)
            if (outcome.played == 1 and actions[0].get("upgrade_all")
                    and not outcome.finished and not outcome.ended_turn):
                auto.pending_upgrade = analysis_id
            if (choice and choice[0] == prefix == outcome.played and not outcome.finished
                    and not outcome.ended_turn and not actions[-1].get("wait_for")):
                # No input is pending. Do not re-plan over the user's pending
                # selection, and do not automatically resume after a manual play.
                outcome = Outcome(True, choice[1] + "，再点“看本回合”。", outcome.dispatch_ms,
                                  outcome.played, manual=True)
            record.update(state="verified", played=outcome.played, ended_turn=outcome.ended_turn,
                          finished=outcome.finished)
    except Exception as exc:
        # A visual preflight can be repeated before sending anything. Never
        # repeat a dispatch, and never transfer the request to a new turn.
        retry_vision = not attempted and isinstance(exc, UnreadFrame)
        if retry_vision:
            # No command left the desktop. Keep the guard for the previous
            # played position, but allow a clearer view of this unread one.
            auto.position = previous_position
        if attempted:
            record.update(state="uncertain")
        reason = str(exc) if isinstance(exc, (GuanyiError, RuntimeError, ValueError, OSError)) else "后台操作异常。"
        outcome = Outcome(False, reason + (" 请检查游戏，不会重试。" if attempted else ""),
                          record.get("dispatch_ms"), record.get("played", 0), retry_vision=retry_vision)
    record.update(finished_at=timestamp(), message=outcome.message, retry_vision=outcome.retry_vision,
                  manual=outcome.manual, vision_retries=auto.vision_retries)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2)
    except FileExistsError:
        # Another request for a consumed frame must not overwrite the first result.
        pass
    except OSError:
        return Outcome(False, outcome.message + " 本地执行记录保存失败。", outcome.dispatch_ms, outcome.played)
    return outcome
