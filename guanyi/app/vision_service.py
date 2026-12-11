"""Screenshot -> multimodal model -> validated observation -> local evidence."""

import json
import re
import time
import uuid
from datetime import datetime
from pathlib import Path

from ..agent.runtime import wait_call
from ..ai.llm_client import LlmClient
from ..ai.llamacpp import LlamaCppVisionClient
from ..vision.images import ImageInputError, prepare_image
from ..vision.prompts import PROMPT_VERSION, build_messages
from ..vision.schema import ObservationError, observation_response_format, observation_warnings, parse_observation, summarize_observation, annotate_tooltip_sources
from ..vision.profiles import apply_rules, apply_intent_tooltips, load_references
from ..vision.sts2_icons import match_status_icons, apply_icon_matches, icon_hint, status_detail
from ..vision.sts2_monsters import match_monsters, apply_monster_names, monster_hint, intent_detail, read_enemy_intents
from ..vision.status_counters import read_status_counters
from ..vision.card_upgrades import verify_card_upgrades
from ..vision.diagnostics import model_error
from ..vision.game_detection import detect_game
from ..vision import config


class VisionService:
    """Independent of session storage/RAG; input is a user-selected image only."""

    def __init__(self, client=None, out_dir="data/vision", local_client=None):
        self.client = client if client is not None else LlmClient(model=config.MODEL, max_tokens=config.MAX_TOKENS, retries=config.RETRIES)
        self.local_client = local_client if local_client is not None else LlamaCppVisionClient()
        self.out_dir = Path(out_dir)

    prepare_image = staticmethod(prepare_image)

    def recognize(self, image_path, timeout_s=config.TIMEOUT_S, save=True, game="generic", cancel=None, backend="cloud",
                  *, cloud_gallery=False, cloud_crops=()):
        if backend not in ("local", "cloud"):
            raise ValueError("请选择本地或云端识图")
        crops = frozenset(cloud_crops)
        if crops - {"hand", "intent", "status"} or (crops and not cloud_gallery):
            raise ValueError("云端局部图需要启用图库，并选择 hand、intent 或 status")
        local = backend == "local"
        client = self.local_client if backend == "local" else self.client
        started = time.monotonic()
        record = {"ok": False, "status": "failed", "observation": None, "summary": "",
                  "warnings": [], "error": None, "prompt_version": "local-vl-v10" if backend == "local" else PROMPT_VERSION,
                  "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
                  "request_id": "vision-" + uuid.uuid4().hex,
                  "usage": {}, "cost": {}, "model": "", "saved_path": None,
                  "image_path": None, "elapsed_ms": 0.0}
        record["game_profile"] = game
        record["requested_profile"] = game
        record["backend"] = backend
        record["request_settings"] = {"model": getattr(client, "model", config.MODEL), "max_tokens": config.MAX_TOKENS,
                                      "temperature": config.TEMPERATURE, "thinking": config.THINKING["type"]}
        folder = None

        def finish():
            if backend == "local" and record.get("error", {}) and record["error"]["code"] in (
                "network_error", "timeout", "http_400", "http_404", "http_503", "http_422"
            ):
                record["error"]["action"] = f"请检查本机 18080 端口的 llama-server，并确认已加载 {getattr(client, 'model', '视觉模型')} 和配套 mmproj。"
            if cancel is not None and cancel.is_set():
                record.update(ok=False,status="stopped",observation=None,summary="本次识别已取消，未采用结果")
            record["elapsed_ms"] = round((time.monotonic() - started) * 1000, 1)
            if folder is not None:
                target = folder / "result.json"
                record["saved_path"] = str(target)
                try:
                    target.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
                except OSError:
                    record["saved_path"] = None
                    record["warnings"].append("结果未能保存，请检查目录写入权限；识别结果仍可在界面查看")
            return record

        try:
            if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not 0 < timeout_s <= 300:
                raise ImageInputError("等待时间应在0到300秒之间")
            frame = prepare_image(image_path, keep_source=(local or cloud_gallery) and game in ("sts2","auto"))
            record["image"] = frame.metadata()
            if game not in ("auto", "generic", "sts2"):
                raise ImageInputError("请选择通用识别或杀戮尖塔2适配")
        except ImageInputError as exc:
            record["error"] = {"code": "invalid_image", "message": str(exc)}
            return finish()

        if save:
            try:
                folder = self.out_dir / record["request_id"]
                folder.mkdir(parents=True, exist_ok=False)
                target = folder / "input.png"
                target.write_bytes(frame.png)
                record["image_path"] = str(target)
            except OSError:
                folder = None
                record["error"] = {"code": "storage_error", "message": "无法保存输入截图，尚未请求模型，请检查保存目录权限"}
                return finish()

        # One deadline covers network retries. Timed-out background requests cannot alter UI/storage.
        deadline = started + timeout_s
        if cancel is not None and cancel.is_set():return finish()
        detection = None
        if game == "auto":
            try:
                game, evidence, detection = detect_game(client, frame, deadline, wait_call,cancel=cancel)
                record["game_profile"] = game
                record["profile_detection"] = {**evidence, "usage": detection.usage, "cost": detection.cost}
                if not detection.ok:
                    record["error"] = model_error(detection, config.TITLE_MAX_TOKENS)
                    record["status"] = "timeout" if record["error"]["code"] == "timeout" else "failed"
                    return finish()
            except TimeoutError:
                record["status"] = "timeout"
                record["error"] = {"code": "timeout", "message": "识别游戏标题时等待超时，尚未进行局面提取。",
                                   "action": "可以手动选择游戏模式后重试，跳过自动标题检查。"}
                return finish()
            except Exception:
                game = "generic"
                record["game_profile"] = game
                record["profile_detection"] = {"reason": "标题检查未完成，使用通用模式；可手动指定游戏"}
        try:
            if cancel is not None and cancel.is_set():return finish()
            use_gallery = game == "sts2" and (local or cloud_gallery)
            references = [] if local or use_gallery else load_references(game)
            gallery = match_status_icons(frame) if use_gallery else None
            monsters = match_monsters(frame, gallery) if gallery is not None else None
        except (OSError, ValueError, ImageInputError) as exc:
            record["error"] = {"code": "reference_error", "message": "本地敌人参考图无法读取，尚未请求模型。",
                               "action": "检查knowledge/visual/sts2中的图片与清单，或切换通用识别。"}
            return finish()
        try:
            record["references"] = [{k: v for k, v in entry.items() if k != "frame"} for entry in references]
            messages = build_messages(frame, game=game, references=references, local=local,
                                      include_hand_crop=local or (use_gallery and "hand" in crops))
            options = {"response_format": observation_response_format()} if local else {}
            if use_gallery and not local:
                record["request_settings"]["same_frame_crops"] = sorted(crops)
                record["prompt_version"] = PROMPT_VERSION + "-gallery"
            if local or use_gallery:
                record["reference_layout"] = "local_power_templates" if gallery is not None else "screenshot_only"
                if monsters is not None:
                    record["monster_gallery"] = monsters
                    hint = monster_hint(monsters)
                    if hint:
                        messages[1]["content"].append({"type":"text","text":hint})
                    if local or "intent" in crops:
                        messages[1]["content"].extend(intent_detail(frame, monsters))
                if gallery is not None:
                    record["icon_gallery"] = gallery
                    hint = icon_hint(gallery)
                    if hint:
                        if local or "status" in crops:
                            messages[1]["content"].extend(status_detail(frame, gallery))
                        messages[1]["content"].append({"type":"text","text":hint})
            if cancel is not None and cancel.is_set():return finish()
            llm = wait_call(lambda: client.chat(messages, temperature=config.TEMPERATURE,
                            thinking=config.THINKING, max_tokens=config.MAX_TOKENS, timeout=timeout_s, deadline=deadline,cancel=cancel, **options),
                            deadline - time.monotonic())
        except TimeoutError:
            record["status"] = "timeout"
            record["error"] = {"code": "timeout", "message": "识别等待超过%.0f秒；远端请求可能仍在处理，本次不自动重发" % timeout_s,
                               "action": "检查网络或稍后重试；不要连续发起多次识别。"}
            return finish()
        except Exception:
            record["error"] = {"code": "model_error", "message": "模型请求未完成，请检查服务配置或稍后重试"}
            return finish()

        record.update(model=llm.model, usage=llm.usage, cost=llm.cost,
                      latency_ms=llm.latency_ms, attempts=llm.attempts, finish_reason=llm.finish_reason)
        if llm.finish_reason=="content_filter":
            record["error"]={"code":"model_refusal","message":"模型未处理这次输入，可更换画面或转手工录入。"}
            return finish()
        if detection is not None:
            record["recognition_cost"] = dict(llm.cost)
            record["cost"] = {**llm.cost, "cost_total_yuan": round(
                (llm.cost.get("cost_total_yuan", 0) or 0) +
                (detection.cost.get("cost_total_yuan", 0) or 0), 8)}
        if not llm.ok:
            record["error"] = model_error(llm, config.MAX_TOKENS)
            record["status"] = "timeout" if record["error"]["code"] == "timeout" else "failed"
            return finish()
        record["raw_response"] = re.sub(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{6,}", "sk-***", llm.text)
        try:
            if llm.finish_reason == "length":
                raise ObservationError("模型输出达到长度上限，本次结果未采用")
            observation = parse_observation(llm.text)
        except ObservationError as exc:
            record["error"] = (model_error(llm, config.MAX_TOKENS) if llm.finish_reason == "length" else
                               {"code": "invalid_observation", "message": str(exc),
                                "action": "完整结果页可查看原始回答与错误；不必因格式错误反复检查网络。"})
            return finish()
        try:
            annotate_tooltip_sources(observation)
            if gallery is not None:
                apply_icon_matches(observation, gallery)
                if local and observation["scene"] == "combat":
                    counters = read_status_counters(frame, observation, gallery, client, deadline, cancel, folder)
                    record["counter_pass"] = counters
                    if cancel is not None and cancel.is_set():
                        return finish()
                    record["first_pass_usage"] = dict(record["usage"] or {})
                    record["usage"] = dict(record["first_pass_usage"])
                    for batch in counters["batches"]:
                        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                            extra = (batch.get("usage") or {}).get(key)
                            if type(extra) is int:
                                record["usage"][key] = record["usage"].get(key, 0) + extra
            record["normalizations"] = apply_rules(observation, game, check_enemy_names=gallery is not None)
            if local and game == "sts2" and observation["scene"] == "combat":
                upgrade_pass, upgrade_changes = verify_card_upgrades(
                    frame, observation, client, deadline, cancel, folder
                )
                if upgrade_pass["checked"]:
                    record["upgrade_pass"] = upgrade_pass
                    if cancel is not None and cancel.is_set():
                        return finish()
                    if "first_pass_usage" not in record:
                        record["first_pass_usage"] = dict(record["usage"] or {})
                        record["usage"] = dict(record["first_pass_usage"])
                    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        extra = (upgrade_pass.get("usage") or {}).get(key)
                        if type(extra) is int:
                            record["usage"][key] = record["usage"].get(key, 0) + extra
                    record["normalizations"].extend(upgrade_changes)
            if monsters is not None:
                apply_monster_names(observation, monsters)
                if local and game == "sts2" and observation["scene"] == "combat":
                    intents = read_enemy_intents(frame, observation, monsters, client, deadline, cancel, folder)
                    if intents["checked"]:
                        record["intent_pass"] = intents
                        if cancel is not None and cancel.is_set():
                            return finish()
                        if "first_pass_usage" not in record:
                            record["first_pass_usage"] = dict(record["usage"] or {})
                            record["usage"] = dict(record["first_pass_usage"])
                        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                            extra = (intents.get("usage") or {}).get(key)
                            if type(extra) is int:
                                record["usage"][key] = record["usage"].get(key, 0) + extra
                    record["normalizations"].extend(apply_intent_tooltips(observation))
        except (OSError, ValueError, KeyError):
            record["error"] = {"code": "reference_error", "message": "本地卡牌规则资料无法读取，本次未采用识别结果。",
                               "action": "检查knowledge/visual/sts2/card_rules.json，或切换通用识别。"}
            return finish()
        record.update(ok=True, observation=observation, summary=summarize_observation(observation),
                      warnings=observation_warnings(observation))
        if references:
            record["summary"] += "\n\n已提供%d张敌人/增减益参考图：名称可按外形比对，并非都在画面上直接显示；当前数值仍取自当前截图。" % len(references)
            record["identity_evidence"] = "visual_reference_candidates_not_verified"
        if gallery is not None:
            if observation["scene"] != "combat" and observation.get("enemies") and any(
                    row["owner"] == "enemy" and row["matches"] for row in gallery["rows"]):
                warning = "画面分类与检测到的敌人状态栏不一致，请核对场景；本次未进行状态数值二次识别。"
                record["warnings"].append(warning)
                record["summary"] += "\n" + warning
            count = sum(bool(hit.get("applied")) for row in gallery["rows"] for hit in row["matches"])
            record["summary"] += f"\n\n本地状态图库：{gallery['gallery_size']}种，已按当前画面匹配并采用{count}处图标名称。数值请对照图标旁文字核对。"
            counters = record.get("counter_pass")
            if counters and counters["total"]:
                record["summary"] += f"\n原图二次读数：{counters['read']}/{counters['total']} 个状态数值已读出。"
                if counters["read"] < counters["total"]:
                    record["warnings"].append("部分状态数值未能从局部图确认，已保留未知。")
            upgrades = record.get("upgrade_pass")
            if upgrades and upgrades["checked"]:
                record["summary"] += f"\n原图升级复核：核对{upgrades['checked']}张矛盾手牌，确认{upgrades['resolved']}张。"
            if gallery.get("enemy_alignment") == "ambiguous":
                warning = "敌人数量与可定位血条数不一致，请核对敌人及对应状态。"
                record["warnings"].append(warning)
                record["summary"] += "\n" + warning
        if monsters and monsters["rows"] and observation["scene"] == "combat":
            applied = sum(bool(r.get("applied")) for r in monsters["rows"])
            record["summary"] += f"\n本地敌人外形图库：{monsters['templates']}个可比对条目，已采用{applied}个外形候选，请对照原图。"
            if monsters.get("alignment") == "ambiguous" or any(r.get("conflict") for r in monsters["rows"]):
                warning = "敌人位置或名称证据有冲突，建议悬停核对。"
                record["warnings"].append(warning)
                record["summary"] += "\n" + warning
        record["status"] = ("unrecognized" if observation["scene"] == "unknown"
                            else "partial" if record["warnings"] else "recognized")
        return finish()
