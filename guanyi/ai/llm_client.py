# -*- coding: utf-8 -*-
"""基于标准库的云端模型客户端。返回调用结果和用量，费用按内置参数估算。"""

import json
import os
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MODEL = os.environ.get("MODEL_NAME", "deepseek-flash")
DEFAULT_BASE_URL = "https://api.deepseek.com"

PRICE = {
    "input_cached": {"offpeak": 0.02, "peak": 0.04},
    "input_miss": {"offpeak": 1.0, "peak": 2.0},
    "output": {"offpeak": 4.0, "peak": 8.0},
}
#: 高峰时段（北京时间，周一至周五 09:00–12:00、14:00–18:00）
PEAK_WINDOWS = ((9 * 60, 12 * 60), (14 * 60, 18 * 60))


def load_dotenv(path: Optional[str] = None) -> Dict[str, str]:
    """极简 .env 解析器（不依赖 python-dotenv）。"""
    env: Dict[str, str] = {}
    path = path or os.path.join(PROJECT_ROOT, ".env")
    if not os.path.exists(path):
        return env
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fp:
        for line in fp:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def is_offpeak(now: Optional[datetime] = None) -> bool:
    """当前是否适用空闲价。"""
    now = now or datetime.now()
    if now.weekday() >= 5:
        return True
    cur = now.hour * 60 + now.minute
    return not any(start <= cur < end for start, end in PEAK_WINDOWS)


def compute_cost(usage: Dict, offpeak: bool) -> Dict:
    """按内置单价估算调用费用，实际金额以服务商账单为准。"""
    tier = "offpeak" if offpeak else "peak"
    hit = usage.get("prompt_cache_hit_tokens") or 0
    miss = usage.get("prompt_cache_miss_tokens")
    if miss is None:
        miss = max((usage.get("prompt_tokens") or 0) - hit, 0)
    out = usage.get("completion_tokens") or 0
    c_hit = hit / 1e6 * PRICE["input_cached"][tier]
    c_miss = miss / 1e6 * PRICE["input_miss"][tier]
    c_out = out / 1e6 * PRICE["output"][tier]
    return {
        "tier": tier,
        "input_cached_tokens": hit,
        "input_miss_tokens": miss,
        "output_tokens": out,
        "cost_input_cached_yuan": round(c_hit, 8),
        "cost_input_miss_yuan": round(c_miss, 8),
        "cost_output_yuan": round(c_out, 8),
        "cost_total_yuan": round(c_hit + c_miss + c_out, 8),
    }


@dataclass
class LlmResult:
    """一次调用的结果（成功或失败都用同一个结构，便于记录与展示）。"""

    ok: bool
    text: str = ""
    error: Dict = field(default_factory=dict)
    usage: Dict = field(default_factory=dict)
    cost: Dict = field(default_factory=dict)
    latency_ms: float = 0.0
    model: str = ""
    finish_reason: str = ""
    attempts: int = 0
    tool_calls: List[Dict] = field(default_factory=list)   # 模型提出的工具调用请求
    timings: Dict = field(default_factory=dict)  # Optional server-side measurements, not token usage.

    def to_dict(self) -> Dict:
        return {
            "ok": self.ok, "text": self.text, "error": self.error, "usage": self.usage,
            "cost": self.cost, "latency_ms": self.latency_ms, "model": self.model,
            "finish_reason": self.finish_reason, "attempts": self.attempts,
            "tool_calls": self.tool_calls,
            **({"timings": self.timings} if self.timings else {}),
        }


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class LlmClient:
    """文本与多模态模型客户端（OpenAI 兼容的 chat/completions）。"""

    def __init__(self, model: Optional[str] = None, base_url: Optional[str] = None,
                 api_key: Optional[str] = None, timeout: int = 60, retries: int = 2,
                 temperature: float = 0.3, max_tokens: int = 800):
        env = load_dotenv()
        self.api_key = api_key if api_key is not None else (
            os.environ.get("DEEPSEEK_API_KEY") or env.get("DEEPSEEK_API_KEY", ""))
        self.base_url = (base_url or os.environ.get("DEEPSEEK_BASE_URL")
                         or env.get("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.model = model or DEFAULT_MODEL
        self.deepseek = urlsplit(self.base_url).hostname == "api.deepseek.com"
        self.timeout = timeout
        self.retries = retries
        self.temperature = temperature
        self.max_tokens = max_tokens

    # ---------- 对外接口 ----------
    def chat(self, messages: List[Dict], **overrides) -> LlmResult:
        """发一次 chat 请求；网络类错误按 `retries` 次退避重试，其余错误直接返回。"""
        if not self.api_key or self.api_key.startswith("your_"):
            return LlmResult(ok=False, error={
                "code": "missing_api_key",
                "message": "未找到有效的 DEEPSEEK_API_KEY，请在项目根目录 .env 中填写"})

        payload = {
            "model": overrides.get("model", self.model),
            "messages": messages,
            "temperature": overrides.get("temperature", self.temperature),
            "max_tokens": overrides.get("max_tokens", self.max_tokens),
            "stream": False,
        }
        if self.deepseek and "thinking" in overrides:
            payload["thinking"] = overrides["thinking"]
        if "response_format" in overrides:
            payload["response_format"] = overrides["response_format"]
        tools = overrides.get("tools")
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = overrides.get("tool_choice", "auto")
        url = self.base_url + "/chat/completions"
        timeout = overrides.get("timeout", self.timeout)
        deadline = overrides.get("deadline")  # Harness 的单调时钟截止时间，含退避与重试。
        attempts = 0
        cancel = overrides.get("cancel")
        last_error: Dict = {}
        retries = overrides.get("retries", self.retries)
        for attempt in range(retries + 1):
            if cancel is not None and cancel.is_set():
                last_error={"code":"cancelled","message":"调用已取消，不再发起后续网络尝试"}
                break
            remaining = deadline - time.monotonic() if deadline is not None else timeout
            if remaining <= 0:
                last_error = {"code": "timeout", "message": "模型调用等待预算已耗尽"}
                break
            attempts = attempt + 1
            try:
                body, elapsed_ms = self._post(url, payload, min(timeout, remaining))
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", "replace")[:300]
                except Exception:                       # noqa: BLE001
                    pass
                last_error = {"code": "http_%s" % exc.code,
                              "message": "接口返回 HTTP %s %s" % (exc.code, exc.reason),
                              "detail": detail}
                if exc.code in (400, 401, 402, 403, 404, 422):     # 参数/鉴权类错误，重试无意义
                    break
            except urllib.error.URLError as exc:
                reason = exc.reason
                # WSAEACCES at connect time is a local permission denial, not HTTP 403.
                if getattr(reason, "winerror", None) == 10013:
                    last_error = {"code": "network_error", "winerror": 10013,
                                  "message": "Windows 拒绝建立网络连接（WinError 10013），已停止重试。"}
                    break
                if isinstance(reason, TimeoutError) or "timed out" in str(reason).lower():
                    last_error = {"code": "timeout",
                                  "message": "调用超时（%.1f 秒）：%s" % (timeout, reason)}
                else:
                    last_error = {"code": "network_error", "message": "网络不可达：%s" % reason}
            except TimeoutError:
                last_error = {"code": "timeout", "message": "调用超时（%.0f 秒）" % timeout}
            except Exception as exc:                    # noqa: BLE001
                last_error = {"code": "unexpected", "message": "%s: %s" % (type(exc).__name__, exc)}
            else:
                if deadline is not None and time.monotonic() >= deadline:
                    last_error = {"code": "timeout", "message": "模型结果在截止时间之后返回"}
                    break
                return self._parse(body, elapsed_ms, attempts)
            if attempt < retries:
                delay = 1.5 * (attempt + 1)
                if deadline is not None and time.monotonic() + delay >= deadline:
                    last_error = {"code": "timeout", "message": "剩余预算不足以退避重试"}
                    break
                if cancel is not None:
                    if cancel.wait(delay):
                        last_error={"code":"cancelled","message":"已取消退避，不再重试"}
                        break
                else: time.sleep(delay)                # 退避后重试
        return LlmResult(ok=False, error=last_error, attempts=attempts,
                         model=payload["model"])

    # ---------- 内部 ----------
    def _post(self, url: str, payload: Dict, timeout: float):
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + self.api_key,
                     "Accept": "application/json"},
            method="POST")
        started = time.perf_counter()
        with urllib.request.build_opener(NoRedirect()).open(request, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", "replace"))
        return body, (time.perf_counter() - started) * 1000.0

    def _parse(self, body: Dict, elapsed_ms: float, attempts: int) -> LlmResult:
        message = (body.get("choices") or [{}])[0].get("message") or {}
        text = str(message.get("content") or "").strip()
        tool_calls = message.get("tool_calls") or []
        finish = (body.get("choices") or [{}])[0].get("finish_reason") or ""
        usage = body.get("usage") or {}
        result = LlmResult(
            ok=True, text=text, tool_calls=tool_calls, usage=usage,
            cost=compute_cost(usage, is_offpeak()) if self.deepseek else {},
            latency_ms=round(elapsed_ms, 1), model=body.get("model", self.model),
            finish_reason=finish, attempts=attempts)
        if not result.text and not result.tool_calls:
            result.ok = False
            result.error = {"code": "empty_response",
                            "message": "模型返回为空（可能是 max_tokens 被推理占满或被截断）"}
        return result
