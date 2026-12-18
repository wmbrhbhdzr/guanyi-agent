"""Canonical envelope keeps game payload separate from UI and source metadata."""

import copy
import json

from ..core.errors import ValidationError
from ..vision.schema import OBSERVATION_EXAMPLE, ObservationError, parse_observation

CONTRACT_VERSION = "observation-1"
STATES = ("review", "confirmed", "discarded")
CARD_TEMPLATE = {"name": None, "cost": None, "upgraded": None}
ENEMY_TEMPLATE = copy.deepcopy(OBSERVATION_EXAMPLE["enemies"][0])
ENEMY_TEMPLATE["statuses"] = None


def empty_payload():
    value = copy.deepcopy(OBSERVATION_EXAMPLE)
    value.update(scene="unknown", hand=None, enemies=None, tooltips=[])
    value["player"]["statuses"] = None
    return value


def extract_payload(observation):
    """Separate immutable knowledge citations from editable visual facts."""
    value = copy.deepcopy(observation)
    annotations = []
    if not isinstance(value, dict):
        raise ValidationError("识别局面必须是对象")
    for i, card in enumerate(value.get("hand") or []):
        citation = card.pop("rules_source", None)
        if citation:
            annotations.append({"path": ["hand", i], "source": citation,
                                "values": {k: copy.deepcopy(card.get(k)) for k in ("card_type", "playable", "keywords")}})
    for label, owner in [("player", value.get("player") or {})] + [
            ("enemies.%d" % i, e) for i, e in enumerate(value.get("enemies") or [])]:
        for i, status in enumerate(owner.get("statuses") or []):
            extra = {key: status.pop(key) for key in ("rules_source", "rule_id", "effect_type", "stack_type") if key in status}
            if extra:
                annotations.append({"path": [int(k) if k.isdigit() else k for k in label.split(".")] + ["statuses", i], **extra})
    return value, annotations


class CardBattleAdapter:
    """Current card-battle payload. PVZ can register a different schema later."""
    def __init__(self, *, supports_unmarked=False, supports_exhaust=False):
        self.supports_unmarked = supports_unmarked
        self.supports_exhaust = supports_exhaust

    def validate(self, payload):
        value = copy.deepcopy(payload)
        try:
            if self.supports_exhaust and isinstance(value.get("player"), dict) and "exhaust_count" in value["player"]:
                count = value["player"].pop("exhaust_count")
                if count is not None and (type(count) is not int or not 0 <= count <= 1_000_000):
                    raise ObservationError("消耗牌堆张数应为非负整数或未知")
            for card in value.get("hand") or []:
                if self.supports_unmarked and "cost_marked" in card:
                    if (card.pop("cost_marked") is not False or card.get("cost") is not None
                            or card.get("upgraded") is not None or str(card.get("name")).rstrip().endswith(("+", "＋"))):
                        raise ObservationError("无费用标记的牌不适用升级；请先核对费用和牌名末尾的加号")
                for key in ("card_type", "playable", "keywords"):
                    if key not in card:
                        continue
                    item = card.pop(key)
                    if key == "card_type" and item is not None and (not isinstance(item, str) or len(item) > 80):
                        raise ObservationError("卡牌类型应为短文本或null")
                    if key == "playable" and item is not None and type(item) is not bool:
                        raise ObservationError("可打出应为true/false或null")
                    if key == "keywords" and (not isinstance(item, list) or len(item) > 30 or
                            any(not isinstance(x, str) or len(x) > 80 for x in item)):
                        raise ObservationError("关键词应为短文本数组")
            parse_observation(json.dumps(value, ensure_ascii=False, allow_nan=False))
        except (ObservationError, TypeError, ValueError, AttributeError) as exc:
            raise ValidationError("局面未通过检查：%s" % exc) from exc
        return copy.deepcopy(payload)

    def summary(self, payload):
        unknown = []
        def visit(value, path):
            if value is None:
                unknown.append(".".join(map(str, path)))
            elif isinstance(value, dict):
                for key, item in value.items():
                    if value.get("cost_marked") is False and key in ("cost", "upgraded"):
                        continue
                    visit(item, path+[key])
            elif isinstance(value, list):
                for index, item in enumerate(value): visit(item, path+[index])
        visit(payload, [])
        return {"scene": payload["scene"], "unknown_fields": unknown,
                "card_count": None if payload["hand"] is None else len(payload["hand"]),
                "enemy_count": None if payload["enemies"] is None else len(payload["enemies"])}


ADAPTERS = {"generic": CardBattleAdapter(), "sts2": CardBattleAdapter(supports_unmarked=True, supports_exhaust=True)}


def adapter_for(game):
    if game not in ADAPTERS:
        raise ValidationError("尚未接入该游戏的局面编辑适配：%s" % game)
    return ADAPTERS[game]
