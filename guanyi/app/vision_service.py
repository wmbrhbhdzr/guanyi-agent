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
from ..vision.images import ImageFrame, ImageInputError, prepare_image
from ..vision.prompts import PROMPT_VERSION, STS2_CLOUD_PROMPT_VERSION, build_messages
from ..vision.schema import ObservationError, observation_response_format, observation_warnings, parse_observation, summarize_observation, annotate_tooltip_sources
from ..vision.profiles import apply_rules, apply_intent_tooltips, load_references
from ..vision.sts2_icons import (match_status_icons, apply_icon_matches, clear_resolved_status_notes,
                                 icon_hint, status_detail)
from ..vision.sts2_monsters import (match_monsters, apply_monster_names, monster_hint, intent_detail, intent_hint,
                                    check_first_pass_intents, read_enemy_intents, supports_compact_rows,
                                    supports_inline_edges, clear_resolved_icon_notes)
from ..vision.status_counters import block_warnings, read_status_counters
from ..vision.card_upgrades import check_overlapping_upgrades, verify_card_upgrades
from ..vision.hand_slots import verify_hand_slots
from ..vision.cost_markers import check_cost_markers
from ..vision.sts2_intents import intent_parts
from ..vision.sts2_piles import energy_orb, exhaust_pile
from ..vision.enemy_rows import verify_enemy_rows
from ..vision.diagnostics import model_error
from ..vision.game_detection import detect_game
from ..vision import config


def _add_review_usage(record, review):
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        extra = (review.get("usage") or {}).get(key)
        if type(extra) is int:
            record["usage"][key] = record["usage"].get(key, 0) + extra


class VisionService:
    """Independent of session storage/RAG; input is a user-selected image only."""

    def __init__(self, client=None, out_dir="data/vision", local_client=None):
        self.client = client if client is not None else LlmClient(model=config.MODEL, max_tokens=config.MAX_TOKENS, retries=config.RETRIES)
        self.local_client = local_client if local_client is not None else LlamaCppVisionClient()
        self.out_dir = Path(out_dir)

    prepare_image = staticmethod(prepare_image)

    def recognize(self, image_path, timeout_s=config.TIMEOUT_S, save=True, game="generic", cancel=None, backend="cloud",
                  *, cloud_gallery=None, cloud_crops=(), local_review=None):
        """Read a file or the validated ImageFrame supplied by window capture.

        For cloud_gallery, False replays static references; True uses the specified crops.
        Local STS2: 'full' always rereads located counters and intents; 'adaptive'
        allows same-frame pixel checks to corroborate clear first-pass values;
        'guarded' also aligns adjacent or shielded bars and checks contradictory
        escape and hand slot readings; 'anchored' adds detailed template checks.
        'compact' experiments with tighter first-pass JSON under guarded review.
        'balanced' trims player/card line breaks with complete visual candidates,
        extending this to other rows only for well-located enemy groups.
        """
        if backend not in ("local", "cloud"):
            raise ValueError("请选择本地或云端识图")
        crops = frozenset(cloud_crops)
        if crops - {"hand", "intent", "status"} or (crops and not cloud_gallery):
            raise ValueError("云端局部图需要启用图库，并选择 hand、intent 或 status")
        local = backend == "local"
        if local_review is None:
            local_review = config.STS2_LOCAL_REVIEW
        elif not local or local_review not in ("full", "adaptive", "guarded", "anchored", "compact", "balanced"):
            raise ValueError("本地识图复核模式须为 full、adaptive、guarded、anchored、compact 或 balanced，不能用于云端")
        anchored = local_review == "anchored"
        guarded = local_review in ("guarded", "anchored", "compact", "balanced")
        adaptive = guarded or local_review == "adaptive"
        if cloud_gallery is None and not local and game in ("sts2", "auto"):
            # Keep native pixels before title detection. Only a resolved STS2 frame uses them.
            cloud_gallery = True
            crops = config.STS2_CLOUD_CROPS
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
                                      "temperature": config.TEMPERATURE,
                                      "thinking": config.THINKING["type"] if getattr(client, "deepseek", True) else None}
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
            frame = image_path if isinstance(image_path, ImageFrame) else prepare_image(
                image_path, keep_source=(local or cloud_gallery) and game in ("sts2", "auto"))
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
            gallery = monsters = None
            if use_gallery:
                before_icons = time.monotonic()
                # One bar layout for both providers. Only legacy local replays opt out.
                align_rows = not local or guarded
                record["request_settings"]["align_rows"] = align_rows
                gallery = match_status_icons(frame, anchored=anchored, align_rows=align_rows)
                before_monsters = time.monotonic()
                if gallery is not None:
                    monsters = match_monsters(frame, gallery)
                record["gallery_timings"] = {
                    "icons_ms": round((before_monsters - before_icons) * 1000, 1),
                    "monsters_ms": round((time.monotonic() - before_monsters) * 1000, 1),
                }
        except (OSError, ValueError, ImageInputError) as exc:
            record["error"] = {"code": "reference_error", "message": "本地敌人参考图无法读取，尚未请求模型。",
                               "action": "检查knowledge/visual/sts2中的图片与清单，或切换通用识别。"}
            return finish()
        try:
            record["references"] = [{k: v for k, v in entry.items() if k != "frame"} for entry in references]
            include_hand = use_gallery and (local or "hand" in crops)
            messages = build_messages(frame, game=game, references=references, local=local,
                                      include_hand_crop=include_hand)
            if use_gallery:
                # Unlike the requested set, this lists only crops in the first model call.
                record["attached_crops"] = ["hand"] if include_hand else []
                if local:
                    record["request_settings"]["local_review"] = local_review
                    if anchored:
                        record["prompt_version"] = "local-vl-v17"
                    elif adaptive:
                        record["prompt_version"] = "local-vl-v16" if guarded else "local-vl-v11"
            options = {"response_format": observation_response_format()} if local else {}
            if local and local_review == "balanced" and monsters and monsters["rows"]:
                if supports_inline_edges(monsters):
                    options["response_format"]["json_schema"]["name"] = "inline_observation"
                    record["request_settings"]["inline_edges"] = True
                    record["prompt_version"] = "local-vl-v19"
                elif all((row.get("candidate") or {}).get("name") for row in monsters["rows"]):
                    options["response_format"]["json_schema"]["name"] = "player_observation"
                    record["request_settings"]["player_rows"] = True
                    record["prompt_version"] = "local-vl-v20"
            elif local and local_review == "compact" and monsters and supports_compact_rows(monsters):
                options["response_format"]["json_schema"]["name"] = "row_observation"
                record["request_settings"]["compact_rows"] = True
                record["prompt_version"] = "local-vl-v18"
            if local and anchored and monsters and monsters["rows"] and all(
                    row["candidate"] for row in monsters["rows"]):
                # Single-line JSON saves decoding work, but may stop after one enemy
                # if the list of visual identities has gaps. Keep the original grammar then.
                options["response_format"]["json_schema"]["name"] = "compact_observation"
                record["request_settings"]["compact_observation"] = True
            if game == "sts2" and not local:
                record["prompt_version"] = STS2_CLOUD_PROMPT_VERSION
                if use_gallery:
                    record["request_settings"]["same_frame_crops"] = sorted(crops)
                    record["prompt_version"] += "-gallery"
            if local or use_gallery:
                record["reference_layout"] = "local_power_templates" if gallery is not None else "screenshot_only"
                if monsters is not None:
                    record["monster_gallery"] = monsters
                    hint = monster_hint(monsters, keep_slots=local and guarded)
                    if hint:
                        messages[1]["content"].append({"type":"text","text":hint})
                    if local or "intent" in crops:
                        detail = intent_detail(frame, monsters)
                        if detail:
                            messages[1]["content"].extend(detail)
                            record["attached_crops"].append("intent")
                if gallery is not None:
                    record["icon_gallery"] = gallery
                    hint = icon_hint(gallery)
                    if local or "status" in crops:
                        detail = status_detail(frame, gallery)
                        if detail:
                            messages[1]["content"].extend(detail)
                            record["attached_crops"].append("status")
                    if hint:
                        messages[1]["content"].append({"type":"text","text":hint})
                if not local and monsters is not None:
                    before_hints = time.monotonic()
                    hint = intent_hint(frame, monsters)
                    record["gallery_timings"]["intent_hints_ms"] = round((time.monotonic() - before_hints) * 1000, 1)
                    record["request_settings"]["intent_hints"] = bool(hint)
                    if hint:
                        messages[1]["content"].append({"type": "text", "text": hint})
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
        if local and getattr(llm, "timings", None):
            # Do not mix the first pass with title detection or follow-up crops.
            record["first_pass_timings"] = dict(llm.timings)
        if llm.finish_reason=="content_filter":
            record["error"]={"code":"model_refusal","message":"模型未处理这次输入，可更换画面或转手工录入。"}
            return finish()
        if detection is not None and (llm.cost or detection.cost):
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
            review_combat = local and game == "sts2" and observation["scene"] == "combat"
            if review_combat:
                record["first_pass_usage"] = dict(record["usage"] or {})
                record["usage"] = dict(record["first_pass_usage"])
                if guarded and monsters:
                    row_pass = verify_enemy_rows(frame, observation, monsters, client, deadline, cancel, folder)
                    if row_pass:
                        record["enemy_row_pass"] = row_pass
                        _add_review_usage(record, row_pass)
                        if cancel is not None and cancel.is_set():
                            return finish()
            if gallery is not None:
                apply_icon_matches(observation, gallery)
                if review_combat:
                    counters = read_status_counters(frame, observation, gallery, client, deadline, cancel, folder,
                                                    verify_digits=adaptive)
                    record["counter_pass"] = counters
                    if cancel is not None and cancel.is_set():
                        return finish()
                    for batch in counters["batches"]:
                        _add_review_usage(record, batch)
                clear_resolved_status_notes(observation, gallery)
            record["normalizations"] = apply_rules(observation, game, check_enemy_names=gallery is not None)
            if record.get("enemy_row_pass", {}).get("inserted_indices"):
                record["normalizations"].append({
                    "field": "enemies", "previous_count": record["enemy_row_pass"]["first_count"],
                    "reason": "同帧连续血条复读与原有血量顺序一致，补入初读遗漏的同名敌人",
                })
            if review_combat:
                upgrade_pass, upgrade_changes = verify_card_upgrades(
                    frame, observation, client, deadline, cancel, folder
                )
                if upgrade_pass["checked"]:
                    record["upgrade_pass"] = upgrade_pass
                    if cancel is not None and cancel.is_set():
                        return finish()
                    _add_review_usage(record, upgrade_pass)
                    record["normalizations"].extend(upgrade_changes)
            if monsters is not None:
                apply_monster_names(observation, monsters)
                if review_combat:
                    intents = read_enemy_intents(frame, observation, monsters, client, deadline, cancel, folder,
                                                 verify_icon=adaptive, check_escape=guarded)
                    if intents["checked"]:
                        record["intent_pass"] = intents
                        if cancel is not None and cancel.is_set():
                            return finish()
                        _add_review_usage(record, intents)
                    record["normalizations"].extend(apply_intent_tooltips(observation))
                elif not local:
                    record["normalizations"].extend(check_first_pass_intents(frame, observation, monsters))
                if any(row.get("intent_hint") == "stun" for row in monsters["rows"]):
                    record["prompt_version"] += "-stars1"
                if any(row.get("intent_hint") == "sleep" for row in monsters["rows"]):
                    record["prompt_version"] += "-sleep2" if local else "-sleep1"
                if any(row.get("intent_hint") in ("summon", "summon_mixed") for row in monsters["rows"]):
                    record["prompt_version"] += "-summon1"
                clear_resolved_icon_notes(observation, monsters)
            if review_combat and guarded:
                slots = verify_hand_slots(frame, observation["hand"], client, deadline, cancel, folder)
                if slots:
                    record["hand_pass"] = slots
                    _add_review_usage(record, slots)
                    if cancel is not None and cancel.is_set():
                        return finish()
                    if "removed_index" in slots:
                        record["normalizations"].append({
                            "field": f"hand[{slots['removed_index']}]", "previous": slots["removed_card"],
                            "reason": "同帧分槽复读确认相邻同名手牌多读一张",
                        })
                    elif "inserted_index" in slots:
                        record["normalizations"].append({
                            "field": f"hand[{slots['inserted_index']}]", "previous": None,
                            "reason": "同帧分槽复读确认相邻同名手牌漏读一张",
                        })
            if (game == "sts2" and observation["scene"] == "combat" and use_gallery
                    and observation.get("hand") is not None and (observation["hand"] or observation.get("turn"))):
                with frame.native_image() as image:
                    pile = exhaust_pile(image)
                    orb = energy_orb(image)
                player = observation["player"]
                if orb and player.get("max_energy") in (None, orb["max_energy"]):
                    record["energy_orb"] = orb
                    for key in ("energy", "max_energy"):
                        if player.get(key) != orb[key]:
                            record["normalizations"].append({
                                "field": "player." + key, "previous": player.get(key), "box": orb["box"],
                                "reason": "同帧能量球斜杠和两侧数字匹配，分别读取当前能量和上限",
                            })
                            player[key] = orb[key]
                # A tooltip elsewhere cannot hide a digit we actually matched.
                # An apparently empty slot under an overlay is weaker evidence.
                if pile and pile["method"] == "empty_slot" and observation.get("tooltips"):
                    pile = None
                observation["player"]["exhaust_count"] = pile["count"] if pile else None
                if pile:
                    record["exhaust_pile"] = pile
            # Do not override a conflicting local reread or renumber its slots.
            hand_changes = []
            if (use_gallery and observation["scene"] == "combat" and len(observation.get("hand") or []) >= 3
                    and "upgrade_pass" not in record and "hand_pass" not in record):
                before_hand = time.monotonic()
                record["normalizations"].extend(check_cost_markers(frame, observation))
                hand_changes = check_overlapping_upgrades(frame, observation)
                record["gallery_timings"]["hand_check_ms"] = round((time.monotonic() - before_hand) * 1000, 1)
                record["normalizations"].extend(hand_changes)
        except (OSError, ValueError, KeyError):
            record["error"] = {"code": "reference_error", "message": "本地卡牌规则资料无法读取，本次未采用识别结果。",
                               "action": "检查knowledge/visual/sts2/card_rules.json，或切换通用识别。"}
            return finish()
        if game == "sts2":
            enemies = observation["enemies"]
            record["intent_details"] = None if enemies is None else [intent_parts(e) or None for e in enemies]
        record.update(ok=True, observation=observation, summary=summarize_observation(observation, game=game),
                      warnings=observation_warnings(observation, game=game))
        if hand_changes:
            warning = "重叠手牌：本机依据原图补了升级标记，请核对：" + "、".join(
                f"第{item['hand_index'] + 1}张 {item['previous']['name'].strip()}+" for item in hand_changes) + "。"
            record["warnings"].append(warning)
            record["summary"] += "\n" + warning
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
            if not local:
                for warning in block_warnings(observation, gallery):
                    record["warnings"].append(warning)
                    record["summary"] += "\n" + warning
            counters = record.get("counter_pass")
            if counters and counters["total"]:
                record["summary"] += f"\n原图复核：{counters['read']}/{counters['total']} 个状态或格挡数值已读出。"
                if counters["pixel_verified"]:
                    record["summary"] += f"其中 {counters['pixel_verified']} 个与原图字形一致，未请求模型复读。"
                if counters["read"] < counters["total"]:
                    record["warnings"].append("部分状态或格挡数值未能从局部图确认，已保留未知。")
            upgrades = record.get("upgrade_pass")
            if upgrades and upgrades["checked"]:
                record["summary"] += f"\n原图升级复核：核对{upgrades['checked']}张矛盾手牌，确认{upgrades['resolved']}张。"
            slots = record.get("hand_pass")
            if slots:
                if "inserted_index" in slots or "removed_index" in slots:
                    record["summary"] += f"\n原图手牌复核：确认相邻同名牌，手牌从{slots['first_count']}张修正为{len(observation['hand'])}张。"
                else:
                    warning = "画面中的费用球与手牌数量不符，复核未能确认差异，已保留初读。请核对手牌顺序与数量。"
                    record["warnings"].append(warning)
                    record["summary"] += "\n" + warning
            row_pass = record.get("enemy_row_pass")
            if row_pass and row_pass.get("inserted_indices"):
                numbers = "、".join(str(i+1) for i in row_pass["inserted_indices"])
                warning = f"同帧血条复核补入敌人 {numbers}，请核对顺序、血量、意图和状态。"
                record["warnings"].append(warning)
                record["summary"] += "\n" + warning
            elif gallery.get("enemy_alignment") == "ambiguous":
                located = sum(r["owner"] == "enemy" for r in gallery["rows"])
                warning = (f"敌人数量与可定位血条数不一致（识别 {len(observation['enemies'] or [])}，定位 {located}），"
                           "未按血条行号合并，请对照原图核对敌人及对应状态。")
                record["warnings"].append(warning)
                record["summary"] += "\n" + warning
        if any(item.get("pixel_guard") == "unreadable_card_count"
               for item in record.get("intent_pass", {}).get("items", {}).values()):
            warning = "状态牌意图的张数未读清，请对照敌人头顶的紫色牌形图标核对。"
            record["warnings"].append(warning)
            record["summary"] += "\n" + warning
        if monsters and monsters["rows"] and observation["scene"] == "combat":
            applied = sum(bool(r.get("applied")) for r in monsters["rows"])
            record["summary"] += f"\n本地敌人外形图库：{monsters['templates']}个可比对条目，已采用{applied}个外形候选，请对照原图。"
            for row in monsters["rows"]:
                if row.get("post_candidate") and row.get("applied"):
                    hit = row["post_candidate"]
                    name = hit["name"]
                    if hit.get("matched_size"):
                        evidence = "同帧缩图的外形匹配结果"
                    else:
                        evidence = "轮廓和配色" if hit.get("surface") else "两处外形匹配"
                    warning = f"敌人{row['index'] + 1}：模型未读出名称，本机按{evidence}补为“{name}”，请核对。"
                    record["warnings"].append(warning)
                    record["summary"] += "\n" + warning
                if row.get("intent_warning"):
                    warning = f"敌人{row['index'] + 1}：{row['intent_warning']}"
                    record["warnings"].append(warning)
                    record["summary"] += "\n" + warning
            if monsters.get("alignment") == "ambiguous" or any(r.get("conflict") for r in monsters["rows"]):
                warning = "敌人位置或名称证据有冲突，建议悬停核对。"
                record["warnings"].append(warning)
                record["summary"] += "\n" + warning
        record["status"] = ("unrecognized" if observation["scene"] == "unknown"
                            else "partial" if record["warnings"] else "recognized")
        return finish()
