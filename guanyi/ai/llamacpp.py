"""Local llama-server clients for screenshot recognition and confirmed-text decisions."""

import json
import math
import os
import time
import urllib.request
import urllib.error

from .llm_client import LlmResult, NoRedirect
from .vision_grammar import vision_output_format
from ..analysis.config import reason_first
from ..analysis.sts2 import FINISHES


def request_format(messages):
    """Constrain structure and identity only. A prior play can change a later cost."""
    user = next(msg for msg in reversed(messages) if msg["role"] == "user")
    content = json.loads(user["content"])
    payload = content["visual_observation"]
    rules = content.get("public_target_rules", [])
    slots = [r["card_index"] for r in rules if not r.get("unplayable")
             and r.get("card_source_id") and r.get("requires_enemy_target") is not None]
    targets = [i for i, enemy in enumerate(payload.get("enemies") or []) if enemy.get("hp")]
    upgrade = [i for i, card in enumerate(payload.get("hand") or []) if card.get("upgraded") is False]
    move = {"card_index": {"enum": slots} if slots else {"type": "integer"},
            "target_index": {"enum": [*targets, None]},
            "upgrade_index": {"enum": [*upgrade, None]} if any(
                r.get("单张升级") for r in rules) else {"type": "null"}}
    tactics = content.get("tactics", {})
    limit = min(tactics.get("本回合出牌上限", len(slots)),
                tactics.get("按当前费用最多可打张数", len(slots)))
    steps = {"type": "array", "maxItems": min(len(slots), limit),
             "items": {"type": "object", "properties": move, "required": list(move),
                       "additionalProperties": False}}
    finishes = list(FINISHES)
    if content.get("tactics", {}).get("allowed_actions"):
        finishes = content["tactics"]["allowed_actions"]
        steps = {"enum": [[]]}
    fields = {"steps": steps, "finish": {"type": "string", "enum": finishes},
              "reason": {"type": "string", "minLength": 1}}
    if reason_first(tactics, correction="重新决策" in content):
        fields = {name: fields[name] for name in ("reason", "steps", "finish")}
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


LOCAL_MODEL = os.environ.get("GUANYI_LOCAL_MODEL") or "qwen3.5-4b"


def _server_timings(result):
    """Keep optional server timings and coherent speculative decoding counts."""
    timings = result.get("timings")
    if not isinstance(timings, dict):
        return {}
    valid = {key: value for key in ("prompt_ms", "predicted_ms", "predicted_per_second")
             if type(value := timings.get(key)) in (int, float) and 0 <= value < math.inf}
    # Use the server's own output count when measuring draft coverage, not
    # the combined token usage after follow-up vision requests.
    predicted = timings.get("predicted_n")
    if type(predicted) is int and predicted >= 0:
        valid["predicted_n"] = predicted
    draft, accepted = timings.get("draft_n"), timings.get("draft_n_accepted")
    if (type(draft) is int and type(accepted) is int and 0 <= accepted <= draft
            and accepted <= valid.get("predicted_n", math.inf)):
        valid.update(draft_n=draft, draft_n_accepted=accepted)
    return valid


def _local_chat(payload, timeout):
    request = urllib.request.Request(
        "http://127.0.0.1:18080/v1/chat/completions", data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    started = time.monotonic()
    try:
        with opener.open(request, timeout=timeout) as response:
            result = json.load(response)
            choice = result["choices"][0]
            answer = choice["message"]["content"]
            if not isinstance(answer, str):
                raise ValueError("llama.cpp 返回了无效的正文")
    except TimeoutError as error:
        return LlmResult(ok=False, error={"code": "timeout", "message": str(error)}, attempts=1)
    except urllib.error.HTTPError as error:
        detail = error.read(800).decode("utf-8", errors="replace")
        return LlmResult(ok=False, error={"code": f"http_{error.code}", "message": str(error), "detail": detail}, attempts=1)
    except (ValueError, IndexError, KeyError, TypeError) as error:
        return LlmResult(ok=False, error={"code": "invalid_response", "message": str(error)}, attempts=1)
    except OSError as error:
        return LlmResult(ok=False, error={"code": "network_error", "message": str(error)}, attempts=1)
    if result.get("model") and result["model"] != payload["model"]:
        return LlmResult(ok=False, model=result["model"], attempts=1, error={
            "code": "model_mismatch", "message": "本机服务加载的模型与选择不符，请切换模型或重启本地服务。"})
    return LlmResult(
        ok=True, text=answer, model=result.get("model", payload["model"]),
        finish_reason=choice.get("finish_reason", ""), attempts=1,
        latency_ms=(time.monotonic() - started) * 1000,
        usage=result.get("usage", {}),
        timings=_server_timings(result),
    )


class LlamaCppVisionClient:
    def __init__(self, model=LOCAL_MODEL):
        self.model = model

    def chat(self, messages, **options):
        timeout = options["timeout"]
        if options.get("deadline") is not None:
            timeout = min(timeout, options["deadline"] - time.monotonic())
        if timeout <= 0:
            return LlmResult(ok=False, model=self.model, error={"code": "timeout"})
        return _local_chat({
            "model": self.model, "messages": messages, "stream": False,
            "temperature": 0, "max_tokens": options["max_tokens"],
            **vision_output_format(options.get("response_format", {"type": "json_object"})),
        }, timeout)


class LlamaCppTextClient:
    def __init__(self, model=LOCAL_MODEL):
        self.model = model

    max_tokens = 576

    def chat(self, messages, **options):
        text_messages = []
        for item in messages:
            content = item["content"]
            if isinstance(content, list):
                content = "\n".join(p["text"] for p in content if p["type"] == "text")
            text_messages.append({"role": item["role"], "content": content})
        schema = request_format(text_messages)
        # Archive the exact prompt and schema used for this request.
        if (trace := options.get("decision_trace")) is not None:
            trace.update(system=text_messages[0]["content"], schema=schema)
        return _local_chat({
            "model": self.model, "messages": text_messages,
            "stream": False, "temperature": 0, "max_tokens": self.max_tokens,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "decision", "strict": True, "schema": schema,
            }},
        }, options["timeout"])
