"""Local llama-server clients for screenshot recognition and confirmed-text decisions."""

import copy
import json
import math
import os
import time
import urllib.request
import urllib.error

from .llm_client import LlmResult, NoRedirect
from .vision_grammar import vision_output_format
from ..analysis.sts2 import SETTLEMENTS, known_path


INDEX = {"anyOf": [{"type": "integer", "minimum": 0}, {"type": "null"}]}
PROPERTIES = {
    "action": {"type": "string", "enum": ["play_card", "end_turn", "abstain"]},
    "card_index": INDEX,
    "target_index": INDEX,
    "reason": {"type": "string", "minLength": 1},
}
for key, limit in (("evidence", 4), ("citations", 3), ("cautions", 4)):
    PROPERTIES[key] = {
        "type": "array", "maxItems": limit, "items": {"type": "string", "minLength": 1},
    }
PROPOSAL_SCHEMA = {
    "type": "object", "properties": PROPERTIES,
    "required": list(PROPERTIES), "additionalProperties": False,
}


def request_format(messages):
    """Limit references to non-null fields in this confirmed observation."""
    schema = copy.deepcopy(PROPOSAL_SCHEMA)
    user = next(msg for msg in reversed(messages) if msg["role"] == "user")
    content = json.loads(user["content"])
    payload = content["visual_observation"]
    rules = content.get("public_target_rules", [])
    tactics = content.get("tactics", {})
    if tactics.get("分段决策"):
        timing = {"type": "string", "enum": list(SETTLEMENTS)}
        step = {"card_index": {"type": "integer", "minimum": 0}, "target_index": INDEX, "settlement": timing}
        schema["properties"].update(settlement=timing, continuation={
            "type": "array", "maxItems": min(9, max(0, len(rules)-1)),
            "items": {"type": "object", "properties": step, "required": list(step), "additionalProperties": False},
        })
        schema["required"].extend(["settlement", "continuation"])
    slots = [r["card_index"] for r in rules if r["allowed_target_indices"]]
    # When a direct alternative exists, the conservative local policy avoids
    # high-risk life payments. Keep the original rules for checks and review.
    if tactics.get("优先比较的其他牌位"):
        risky = {r["card_index"] for r in tactics.get("自损牌", []) if r["高风险"]}
        slots = [i for i in slots if i not in risky]
    limits = tactics.get("allowed_actions")
    if limits:
        schema["properties"]["action"]["enum"] = limits
        for key in ("card_index", "target_index"):
            schema["properties"][key] = {"type": "null"}
    elif slots and len(slots) != len(rules):
        schema["properties"]["card_index"] = {"enum": [*slots, None]}
    if slots and all(i in tactics.get("随机目标牌位", ()) for i in slots):
        schema["properties"]["target_index"] = {"type": "null"}
        schema["properties"]["reason"] = {"type": "string", "enum": [
            "让游戏随机选敌人。", "随机目标无法预先指定。"]}
    if tactics.get("可单击解围的牌位"):
        schema["properties"]["card_index"] = {"enum": [*tactics["可单击解围的牌位"], None]}
        schema["properties"]["target_index"] = {"enum": [0, None]}
    if slots and (tactics.get("费用不明的牌位") or tactics.get("可单击解围的牌位")):
        schema["properties"]["action"]["enum"] = ["play_card", "abstain"]
    reasons = tactics.get("可选理由")
    if reasons:
        schema["properties"]["reason"] = {"type": "string", "enum": reasons}
    refs = [item["id"] for item in content.get("knowledge", [])]
    if refs:
        schema["properties"]["citations"]["items"] = {"type": "string", "enum": refs}
        if any(len(h["citations"]) > 3 for r in rules for h in r.get("single_hits", [])):
            schema["properties"]["citations"]["maxItems"] = 4
    paths = []

    def collect(value, path):
        if isinstance(value, dict):
            for name, child in value.items():
                collect(child, f"{path}.{name}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                collect(child, f"{path}[{index}]")
        elif value is not None and known_path(payload, path):
            paths.append(path)

    for name in ("player", "hand", "enemies"):
        if name in payload:
            collect(payload[name], f"payload.{name}")
    paths = list(dict.fromkeys(paths))
    # Prefer relevant intent fields in long lists, without changing
    # the allowed set or filling in any evidence on the model's behalf.
    intent_paths = content.get("tactics", {}).get("攻击意图依据", [])
    if intent_paths:
        paths.sort(key=lambda path: path not in intent_paths)
    if paths:
        schema["properties"]["evidence"]["items"] = {"type": "string", "enum": paths}
        content["allowed_evidence_paths"] = paths
        user["content"] = json.dumps(content, ensure_ascii=False)
        messages[0]["content"] += (
            "\n依据字段只能逐字选用 allowed_evidence_paths 中的路径，"
            "只选与该动作真正相关的 1 到 4 个字段，不自行拼路径或列举所有字段。"
        )
    return schema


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

    max_tokens = 384

    def chat(self, messages, **options):
        text_messages = []
        for item in messages:
            content = item["content"]
            if isinstance(content, list):
                content = "\n".join(p["text"] for p in content if p["type"] == "text")
            text_messages.append({"role": item["role"], "content": content})
        schema = request_format(text_messages)
        return _local_chat({
            "model": self.model, "messages": text_messages,
            "stream": False, "temperature": 0, "max_tokens": self.max_tokens,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "decision", "strict": True, "schema": schema,
            }},
        }, options["timeout"])
