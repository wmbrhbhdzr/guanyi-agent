"""Visual recognition tests use synthetic pixels and fake clients, never network."""

import base64
import copy
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, PngImagePlugin

from guanyi.ai.llm_client import LlmResult
from guanyi.app.vision_service import VisionService
from guanyi.vision.images import ImageInputError, prepare_image
from guanyi.vision.prompts import build_messages
from guanyi.vision.schema import OBSERVATION_EXAMPLE, ObservationError, parse_observation


def valid_observation():
    value = copy.deepcopy(OBSERVATION_EXAMPLE)
    value.update(turn=2, hand=[{"name": "打击", "cost": 1, "upgraded": False}],
                 enemies=[{"name": "敌人", "hp": 23, "max_hp": 30, "block": 0,
                           "intent": "攻击10×1", "intent_damage": 10, "intent_hits": 1}])
    value["player"].update(hp=68, max_hp=80, energy=3, max_energy=3, block=5)
    value["player"]["statuses"] = []
    return value


class FakeClient:
    def __init__(self, result=None):
        self.result = result or LlmResult(ok=True, text=json.dumps(valid_observation(), ensure_ascii=False),
                                          model="fake", finish_reason="stop")
        self.messages = []
        self.options = []

    def chat(self, messages, **kwargs):
        self.messages.append(messages)
        self.options.append(kwargs)
        return self.result


class VisionTests(unittest.TestCase):
    def test_local_sts2_full_window_ablation_sends_only_original_frame(self):
        frame = prepare_image(self.image)
        single = build_messages(frame, game="sts2", local=True, include_hand_crop=False)
        usual = build_messages(frame, game="sts2", local=True)
        def images(messages):
            return [part["image_url"]["url"] for part in messages[1]["content"] if part["type"] == "image_url"]
        self.assertEqual(single[0], usual[0])
        self.assertEqual(images(single), [frame.data_uri])
        self.assertEqual(len(images(usual)), 2)

    def test_local_vision_preserves_pixels_in_title_and_extraction(self):
        from unittest.mock import patch
        from guanyi.ai.llamacpp import LOCAL_MODEL
        title = LlmResult(ok=True, text='{"game":"sts2","title":"Slay the Spire 2"}')
        answer = LlmResult(ok=True, text=json.dumps(valid_observation()), model=LOCAL_MODEL)
        with patch("guanyi.ai.llamacpp._local_chat", side_effect=[title, answer]) as chat:
            record = self.service.recognize(self.image, game="auto", save=False, backend="local")
        self.assertTrue(record["ok"], record["error"])
        self.assertEqual((record["backend"], record["request_settings"]["model"]), ("local", LOCAL_MODEL))
        self.assertEqual(record["prompt_version"], "local-vl-v16")
        self.assertEqual(record["request_settings"]["local_review"], "balanced")
        self.assertEqual(self.client.messages, [])
        requests = [call.args[0] for call in chat.call_args_list]
        for request in requests:
            self.assertEqual(request["model"], LOCAL_MODEL)
            self.assertTrue(any(p["type"] == "image_url" for p in request["messages"][1]["content"]))
        self.assertEqual(record["references"], [])
        self.assertEqual(record["reference_layout"], "local_power_templates")
        self.assertGreaterEqual(record["icon_gallery"]["gallery_size"], 11)
        self.assertEqual(record["icon_gallery"]["rows"], [])

    def test_local_first_pass_timings_are_separate_from_title_and_usage(self):
        def reply(content, timings):
            return io.BytesIO(json.dumps({
                "choices": [{"message": {"content": json.dumps(content)}, "finish_reason": "stop"}],
                "timings": timings, "usage": {"total_tokens": 123},
            }).encode())

        with patch("guanyi.ai.llamacpp.urllib.request.build_opener") as opener:
            opener.return_value.open.side_effect = [
                reply({"game": "sts2", "title": "Slay the Spire 2"}, {"prompt_ms": 1}),
                reply(valid_observation(), {"prompt_ms": 200.5, "predicted_ms": 500, "debug": "omit"}),
            ]
            record = self.service.recognize(self.image, game="auto", save=False, backend="local")
        self.assertTrue(record["ok"], record["error"])
        self.assertEqual(record["first_pass_timings"], {"prompt_ms": 200.5, "predicted_ms": 500})
        self.assertEqual(set(record["gallery_timings"]), {"icons_ms", "monsters_ms"})
        self.assertTrue(all(ms >= 0 for ms in record["gallery_timings"].values()))
        self.assertEqual(record["first_pass_usage"], {"total_tokens": 123})
        self.assertEqual(record["usage"], {"total_tokens": 123})

    def test_local_timings_are_optional_and_validate_numbers(self):
        from guanyi.ai.llamacpp import _server_timings

        self.assertEqual(_server_timings({}), {})
        for invalid in (None, -1, True, "0", float("inf"), float("nan"), {}):
            result = {"timings": {"prompt_ms": invalid, "predicted_ms": 0}}
            self.assertEqual(_server_timings(result), {"predicted_ms": 0})
        self.assertEqual(_server_timings({"timings": []}), {})

    def test_local_draft_counts_are_optional_and_must_agree(self):
        from guanyi.ai.llamacpp import _server_timings

        valid = {"predicted_per_second": 61.5, "draft_n": 520, "draft_n_accepted": 204}
        self.assertEqual(_server_timings({"timings": valid}), valid)
        for draft, accepted in [(1, None), (True, 1), (2, 0.5), (3, -1), (1, 2), (-1, 0)]:
            result = {"timings": {"prompt_ms": 10, "draft_n": draft, "draft_n_accepted": accepted,
                                  "predicted_per_second": float("inf")}}
            self.assertEqual(_server_timings(result), {"prompt_ms": 10})

    def test_draft_coverage_uses_the_server_output_count_when_available(self):
        from guanyi.ai.llamacpp import _server_timings

        counts = {"draft_n": 500, "draft_n_accepted": 130}
        valid = {**counts, "predicted_n": 320}
        self.assertEqual(_server_timings({"timings": valid}), valid)
        impossible = {**counts, "predicted_n": 129}
        self.assertEqual(_server_timings({"timings": impossible}), {"predicted_n": 129})
        for missing in (None, True, -1, 320.5, "320"):
            self.assertEqual(_server_timings({"timings": {**counts, "predicted_n": missing}}), counts)

    def test_local_review_switch_preserves_initial_request_and_separates_backends(self):
        local = FakeClient()
        service = VisionService(client=self.client, local_client=local)
        opts = dict(game="sts2", backend="local", save=False)
        guarded = service.recognize(self.image, local_review="guarded", **opts)
        adaptive = service.recognize(self.image, local_review="adaptive", **opts)
        full = service.recognize(self.image, local_review="full", **opts)
        self.assertTrue(guarded["ok"] and adaptive["ok"] and full["ok"])
        self.assertEqual(guarded["prompt_version"], "local-vl-v16")
        self.assertEqual((adaptive["prompt_version"], full["prompt_version"]), ("local-vl-v11", "local-vl-v10"))
        self.assertEqual(full["request_settings"]["local_review"], "full")
        self.assertEqual(local.messages, [local.messages[0]] * 3)
        self.assertEqual(guarded["usage"], adaptive["usage"])
        self.assertEqual(adaptive["usage"], full["usage"])
        with self.assertRaises(ValueError):
            service.recognize(self.image, local_review="off", **opts)
        with self.assertRaises(ValueError):
            service.recognize(self.image, local_review="adaptive", backend="cloud", save=False)
        with self.assertRaises(ValueError):
            service.recognize(self.image, local_review="guarded", backend="cloud", save=False)
        with self.assertRaises(ValueError):
            service.recognize(self.image, local_review="compact", backend="cloud", save=False)
        with self.assertRaises(ValueError):
            service.recognize(self.image, local_review="balanced", backend="cloud", save=False)
        self.assertEqual(self.client.messages, [])

    def test_local_layouts_follow_visible_candidates_and_requested_review(self):
        for names, mode, version, fmt in [
                ([], "balanced", 16, "observation"),
                (["甲"], "balanced", 20, "player_observation"),
                ([None], "balanced", 16, "observation"),
                (["甲"], "guarded", 16, "observation"),
                (["甲", None], "balanced", 16, "observation"),
                (["甲", "乙"], "balanced", 19, "inline_observation"),
                (["甲", "甲"], "balanced", 19, "inline_observation"),
                (["甲"], "compact", 18, "row_observation"),
                (["甲", "乙"], "compact", 18, "row_observation"),
                (["甲", None], "compact", 16, "observation"),
                (["甲", "乙", "甲"], "compact", 16, "observation"),
                ([], "compact", 16, "observation"),
                (["甲", "乙"], None, 19, "inline_observation"),
                (["甲", "乙"], "guarded", 16, "observation"),
                (["甲", "乙"], "anchored", 17, "compact_observation"),
                (["甲", "乙"], "adaptive", 11, "observation"),
                (["甲", "乙"], "full", 10, "observation")]:
            rows = [{"index": i, "candidate": {"name": name, "coverage": .2, "inliers": 16} if name else None}
                    for i, name in enumerate(names)]
            local = FakeClient()
            service = VisionService(client=self.client, local_client=local)
            with self.subTest(names=names, mode=mode), \
                    patch("guanyi.app.vision_service.match_monsters", return_value={"rows": rows, "templates": 11}), \
                    patch("guanyi.app.vision_service.intent_detail", return_value=[]), \
                    patch("guanyi.app.vision_service.read_enemy_intents", return_value={"checked": 0}):
                result = service.recognize(self.image, game="sts2", save=False, backend="local", local_review=mode)
                self.assertTrue(result["ok"], result["error"])
                self.assertEqual(result["prompt_version"], f"local-vl-v{version}")
                self.assertEqual(result["request_settings"].get("compact_rows", False), version == 18)
                self.assertEqual(result["request_settings"].get("inline_edges", False), version == 19)
                self.assertEqual(result["request_settings"].get("player_rows", False), version == 20)
                self.assertEqual(local.options[0]["response_format"]["json_schema"]["name"], fmt)
        self.assertEqual(self.client.messages, [])

    def test_balanced_and_guarded_send_identical_pixels_and_instructions(self):
        from guanyi.ai.llamacpp import LlamaCppVisionClient

        rows = [{"index": i, "candidate": {"name": "同名", "coverage": .2, "inliers": 16}}
                for i in range(2)]
        response = LlmResult(ok=True, text=json.dumps(valid_observation()), model="test", finish_reason="stop")
        service = VisionService(client=self.client, local_client=LlamaCppVisionClient())
        with patch("guanyi.app.vision_service.match_monsters", return_value={"rows": rows, "templates": 1}), \
                patch("guanyi.app.vision_service.intent_detail", return_value=[]), \
                patch("guanyi.app.vision_service.verify_enemy_rows", return_value=None) as check_rows, \
                patch("guanyi.app.vision_service.read_enemy_intents", return_value={"checked": 0}) as check_intents, \
                patch("guanyi.ai.llamacpp._local_chat", return_value=response) as send:
            for mode, points, version in [("guarded", 16, 16), ("balanced", 16, 19), ("balanced", 11, 20)]:
                rows[0]["candidate"]["inliers"] = points
                result = service.recognize(self.image, save=False, game="sts2", backend="local", local_review=mode)
                self.assertTrue(result["ok"], result.get("error"))
                self.assertEqual(result["prompt_version"], f"local-vl-v{version}")
            self.assertEqual(check_rows.call_count, 3)
            self.assertEqual(check_intents.call_count, 3)
            self.assertTrue(all(c.kwargs["check_escape"] for c in check_intents.call_args_list))
        requests = [dict(call.args[0]) for call in send.call_args_list]
        self.assertEqual(len({r.pop("grammar") for r in requests}), 3)
        self.assertEqual(requests, [requests[0]] * 3)
        self.assertFalse(self.client.messages)

    def test_balanced_cli_is_local_only_for_window_and_import(self):
        from contextlib import redirect_stderr
        from guanyi.cli import build_parser, main

        parser = build_parser()
        for args in (["vision", "--image", "frame.png"], ["windows", "--recognize"]):
            self.assertEqual(parser.parse_args([*args, "--local-review", "balanced"]).local_review, "balanced")
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main([*args, "--backend", "cloud", "--local-review", "balanced"])
            self.assertEqual(error.exception.code, 2)

    def test_local_vision_failure_never_falls_back_to_cloud(self):
        self.service.local_client = FakeClient(LlmResult(ok=False, error={"code":"network_error"}))
        record = self.service.recognize(self.image, backend="local", save=False)
        self.assertFalse(record["ok"])
        self.assertIn("mmproj", record["error"]["action"])
        self.assertEqual(self.client.messages, [])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="guanyi-vision-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.image = self.root / "private-run-9999.png"
        Image.new("RGB", (400, 240), "#456789").save(self.image)
        self.client = FakeClient()
        self.service = VisionService(client=self.client, out_dir=self.root / "records")

    def test_01_image_pixels_and_metadata(self):
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("secret", "this must not enter model input")
        Image.new("RGB", (3200, 1600), "red").save(self.image, pnginfo=metadata)
        frame = prepare_image(self.image)
        self.assertEqual(frame.size, (1920, 960))
        decoded = base64.b64decode(frame.data_uri.split(",", 1)[1])
        self.assertEqual(decoded, frame.png)
        with Image.open(io.BytesIO(decoded)) as normalized:
            self.assertEqual(normalized.info, {})

    def test_02_portrait_resize_and_exif(self):
        image = Image.new("RGB", (128, 256), "blue")
        exif = image.getexif()
        exif[274] = 6
        image.save(self.image.with_suffix(".jpg"), exif=exif)
        self.assertEqual(prepare_image(self.image.with_suffix(".jpg")).size, (256, 128))
        portrait = self.root / "portrait.png"
        Image.new("RGB", (100, 4000), "blue").save(portrait)
        self.assertEqual(prepare_image(portrait).size, (48, 1920))

    def test_same_frame_reviews_do_not_reopen_or_mutate_either_resolution(self):
        image = Image.new("RGB", (400, 240), "#456789")
        image.putpixel((200, 120), (1, 2, 3))
        image.save(self.image)
        for edge in (200, 400):
            frame = prepare_image(self.image, max_edge=edge, keep_source=True)
            with Image.open(io.BytesIO(frame.png)) as submitted:
                expected = submitted.tobytes()
            with patch("PIL.Image.open", side_effect=AssertionError("redecoded")):
                for getter in (frame.native_image, frame.submitted_image):
                    copy = getter()
                    copy.putpixel((0, 0), (0, 0, 0))
                    copy.close()
                self.assertEqual(frame.native_image().tobytes(), image.tobytes())
                self.assertEqual(frame.submitted_image().tobytes(), expected)

    def test_cached_and_uncached_crops_agree_on_orientation_and_transparency(self):
        image = Image.new("RGBA", (128, 256), (12, 35, 65, 128))
        image.putpixel((0, 0), (240, 0, 0, 255))
        exif = image.getexif()
        exif[274] = 6
        image.save(self.image, exif=exif)
        cached = prepare_image(self.image, max_edge=128, keep_source=True)
        with patch("guanyi.vision.images._MAX_CACHED_PIXELS", 100):
            uncached = prepare_image(self.image, max_edge=128, keep_source=True)
        self.assertIsNone(uncached._native)
        self.assertIsNone(uncached._preview)
        self.assertEqual(cached.png, uncached.png)
        self.assertEqual(cached.native_image().size, (256, 128))
        self.assertEqual(cached.native_image().getpixel((255, 0)), (240, 0, 0))
        self.assertEqual(cached.native_image().tobytes(), uncached.native_image().tobytes())
        self.assertEqual(cached.submitted_image().tobytes(), uncached.submitted_image().tobytes())
        preview_only = prepare_image(self.image, max_edge=128)
        self.assertEqual(preview_only.native_image().size, (128, 64))
        self.assertEqual(preview_only.png, cached.png)

    def test_03_invalid_input_does_not_call_model(self):
        self.image.write_text("not an image", encoding="utf-8")
        result = self.service.recognize(self.image)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "invalid_image")
        self.assertEqual(self.client.messages, [])
        self.assertFalse((self.root / "records").exists())

    def test_04_missing_tiny_and_oversized_images(self):
        with self.assertRaises(ImageInputError):
            prepare_image(self.root / "missing.png")
        Image.new("RGB", (32, 32), "black").save(self.image)
        with self.assertRaises(ImageInputError):
            prepare_image(self.image)
        with self.image.open("wb") as stream:
            stream.truncate(20 * 1024 * 1024 + 1)
        with self.assertRaises(ImageInputError):
            prepare_image(self.image)

    def test_05_unknown_values_remain_null(self):
        value = valid_observation()
        value["player"]["hp"] = None
        value["hand"] = None
        self.client.result.text = json.dumps(value)
        result = self.service.recognize(self.image, save=False)
        self.assertTrue(result["ok"])
        self.assertIsNone(result["observation"]["player"]["hp"])
        self.assertIsNone(result["observation"]["hand"])
        self.assertEqual(result["status"], "partial")
        self.assertIn("未识别", result["summary"])

    def test_06_type_range_and_health_checks(self):
        cases = [("player", "hp", True), ("player", "hp", -1), ("player", "hp", 90),
                 ("player", "energy", "3"), ("player", "max_hp", 0)]
        for key, field, item in cases:
            value = valid_observation()
            value[key][field] = item
            with self.subTest(field=field, item=item), self.assertRaises(ObservationError):
                parse_observation(json.dumps(value))

    def test_07_card_cost_and_upgraded(self):
        value = valid_observation()
        value["hand"][0]["cost"] = "X"
        self.assertEqual(parse_observation(json.dumps(value))["hand"][0]["cost"], "X")
        value["hand"][0]["upgraded"] = "true"
        with self.assertRaises(ObservationError):
            parse_observation(json.dumps(value))

    def test_08_fenced_json_supported_and_prose_rejected(self):
        text = json.dumps(valid_observation())
        self.assertEqual(parse_observation("```json\n" + text + "\n```"), valid_observation())
        for invalid in ("Here is the result: " + text, "[]", '{"scene":"combat","scene":"map"}', text[:-2]):
            with self.subTest(invalid=invalid[:30]), self.assertRaises(ObservationError):
                parse_observation(invalid)

    def test_09_pixel_only_context(self):
        result = self.service.recognize(self.image, save=False)
        self.assertTrue(result["ok"])
        messages = self.client.messages[0]
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertEqual(len(messages[1]["content"]), 2)
        self.assertTrue(messages[1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,"))
        context = json.dumps(messages)
        for token in (str(self.image), self.image.name, "run-9999", "decisions.jsonl"):
            self.assertNotIn(token, context)
        self.assertIn("deadline", self.client.options[0])

    def test_10_evidence_saved_without_payload_or_secrets(self):
        result = self.service.recognize(self.image)
        path = Path(result["saved_path"])
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertTrue(Path(saved["image_path"]).exists())
        self.assertEqual(saved["image"]["submitted_sha256"], prepare_image(saved["image_path"]).sha256)
        self.assertEqual(saved["observation"], valid_observation())
        self.assertNotIn("base64", path.read_text(encoding="utf-8"))
        self.assertNotIn("api_key", saved)
        self.assertNotIn("messages", saved)

    def test_11_no_save_has_no_files(self):
        self.assertTrue(self.service.recognize(self.image, save=False)["ok"])
        self.assertFalse((self.root / "records").exists())

    def test_12_invalid_response_not_adopted(self):
        self.client.result.text = '{"hp":80}'
        result = self.service.recognize(self.image)
        self.assertFalse(result["ok"])
        self.assertIsNone(result["observation"])
        self.assertEqual(result["error"]["code"], "invalid_observation")
        self.assertTrue(Path(result["saved_path"]).is_file())

    def test_13_truncated_response_rejected_even_if_parseable(self):
        self.client.result.finish_reason = "length"
        result = self.service.recognize(self.image, save=False)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "output_limit")

    def test_14_model_failure_does_not_log_response_body(self):
        self.client.result = LlmResult(ok=False, error={"code": "http_401", "detail": "sk-secret123456"})
        result = self.service.recognize(self.image)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "http_401")
        self.assertNotIn("secret123456", Path(result["saved_path"]).read_text(encoding="utf-8"))

    def test_15_timeout_returns_and_late_result_not_saved(self):
        def slow(*args, **kwargs):
            time.sleep(.12)
            return LlmResult(ok=True, text=json.dumps(valid_observation()))
        self.client.chat = slow
        result = self.service.recognize(self.image, timeout_s=.03)
        self.assertEqual(result["status"], "timeout")
        time.sleep(.15)
        saved = json.loads(Path(result["saved_path"]).read_text(encoding="utf-8"))
        self.assertEqual(saved["status"], "timeout")
        self.assertIsNone(saved["observation"])

    def test_16_unknown_scene_is_not_successful_combat(self):
        value = copy.deepcopy(OBSERVATION_EXAMPLE)
        value.update(scene="unknown", hand=None, enemies=None)
        self.client.result.text = json.dumps(value)
        result = self.service.recognize(self.image, save=False)
        self.assertEqual(result["status"], "unrecognized")
        self.assertIsNone(result["observation"]["player"]["hp"])

    def test_17_missing_extra_and_nonfinite_fields_rejected(self):
        for kind in ("missing", "extra", "nan"):
            value = valid_observation()
            if kind == "missing":
                del value["hand"]
            elif kind == "extra":
                value["execute"] = "click"
            else:
                value["player"]["hp"] = float("nan")
            with self.subTest(kind=kind), self.assertRaises(ObservationError):
                parse_observation(json.dumps(value))

    def test_18_empty_vs_unknown_regions(self):
        value = valid_observation()
        value.update(hand=[], enemies=[])
        parsed = parse_observation(json.dumps(value))
        self.assertEqual(parsed["hand"], [])
        self.assertEqual(parsed["enemies"], [])

    def test_19_storage_failure_prevents_request(self):
        blocking = self.root / "file"
        blocking.write_text("blocked", encoding="utf-8")
        service = VisionService(client=self.client, out_dir=blocking / "out")
        result = service.recognize(self.image)
        self.assertEqual(result["error"]["code"], "storage_error")
        self.assertEqual(self.client.messages, [])

    def test_20_same_image_gets_distinct_record_ids(self):
        one = self.service.recognize(self.image)
        two = self.service.recognize(self.image)
        self.assertNotEqual(one["saved_path"], two["saved_path"])
        self.assertEqual(one["image"]["submitted_sha256"], two["image"]["submitted_sha256"])

    def test_21_vision_cli_never_initializes_run_storage(self):
        from guanyi.cli import main
        with patch("guanyi.cli.SessionService") as storage, patch("sys.stdout", new=io.StringIO()):
            code = main(["vision", "--image", str(self.root / "missing.png"), "--no-save"])
        self.assertEqual(code, 2)
        storage.assert_not_called()

    def test_22_invalid_timeout_does_not_call_model(self):
        for timeout in (0, -1, 301, True, float("nan")):
            with self.subTest(timeout=timeout):
                result = self.service.recognize(self.image, timeout_s=timeout, save=False)
                self.assertFalse(result["ok"])
        self.assertEqual(self.client.messages, [])

    def test_23_blank_frames_rejected_without_model_call(self):
        for color in ("black", "white"):
            Image.new("RGB", (800, 500), color).save(self.image)
            result = self.service.recognize(self.image, save=False)
            self.assertEqual(result["error"]["code"], "invalid_image")
        self.assertEqual(self.client.messages, [])

    def test_24_missing_card_and_enemy_details_are_partial(self):
        value = valid_observation()
        value["hand"][0]["name"] = None
        value["enemies"][0]["intent"] = None
        self.client.result.text = json.dumps(value)
        result = self.service.recognize(self.image, save=False)
        self.assertEqual(result["status"], "partial")
        self.assertTrue(any("手牌" in item for item in result["warnings"]))
        self.assertTrue(any("敌人" in item for item in result["warnings"]))

    def test_25_empty_reasoning_only_response_explained(self):
        self.client.result = LlmResult(ok=False, finish_reason="length", error={"code": "empty_response"},
            attempts=1, usage={"completion_tokens": 2500, "completion_tokens_details": {"reasoning_tokens": 2500}})
        result = self.service.recognize(self.image, save=False)
        self.assertEqual(result["error"]["code"], "output_limit")
        self.assertEqual(result["error"]["details"]["reasoning_tokens"], 2500)
        self.assertIn("推理2500", result["error"]["message"])
        self.assertNotIn("密钥", result["error"]["message"])

    def test_26_sts2_static_baseline_references_are_images_without_state(self):
        result = self.service.recognize(self.image, game="sts2", save=False, cloud_gallery=False)
        self.assertTrue(result["ok"])
        content = self.client.messages[0][1]["content"]
        self.assertEqual(sum(c["type"] == "image_url" for c in content), 16)
        text = " ".join(c.get("text", "") for c in content)
        self.assertIn("外骨骼虫", text)
        self.assertNotIn("min_hp", text)
        self.assertEqual(len(result["references"]), 15)
        self.assertTrue({"势不可当", "薪火之源", "逃脱大师"} <= {r["name"] for r in result["references"]})
        self.assertEqual(result["identity_evidence"], "visual_reference_candidates_not_verified")
        self.assertIn("外形比对", result["summary"])

    def test_27_clumsy_rules_do_not_leak_to_generic(self):
        value = valid_observation()
        value["hand"] = [{"name": "笨拙", "cost": 1, "upgraded": None}]
        self.client.result.text = json.dumps(value)
        generic = self.service.recognize(self.image, save=False)
        adapted = self.service.recognize(self.image, game="sts2", save=False)
        self.assertEqual(generic["observation"]["hand"][0]["cost"], 1)
        card = adapted["observation"]["hand"][0]
        self.assertIsNone(card["cost"])
        self.assertFalse(card["playable"])
        self.assertEqual(card["keywords"], ["不能被打出", "虚无"])
        self.assertTrue(card["rules_source"].endswith("#CLUMSY"))
        self.assertIn("笨拙（诅咒", adapted["summary"])
        self.assertNotIn("费用1", adapted["summary"])
        self.assertEqual(adapted["normalizations"][0]["previous_cost"], 1)

    def test_28_profile_conventions_and_null_for_obscured_fields(self):
        from guanyi.vision.prompts import build_messages
        from guanyi.vision.profiles import apply_rules
        generic = build_messages(prepare_image(self.image))[0]["content"]
        sts2 = build_messages(prepare_image(self.image), game="sts2")[0]["content"]
        self.assertNotIn("intent_hits=1", generic)
        self.assertIn("intent_hits=1", sts2)
        self.assertIn("block=0", sts2)
        self.assertIn("被遮挡", sts2)
        value = valid_observation()
        value["player"]["block"] = None
        apply_rules(value, "sts2")
        self.assertIsNone(value["player"]["block"], "不能在缺少可见性证据时全局把null改0")

    def test_29_thinking_disabled_is_forwarded_to_http_payload(self):
        from guanyi.ai.llm_client import LlmClient
        client = LlmClient(api_key="test")
        payloads = []
        def post(url, payload, timeout):
            payloads.append(payload)
            return {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]}, 1
        client._post = post
        client.chat([], thinking={"type": "disabled"})
        client.chat([])
        self.assertEqual(payloads[0]["thinking"], {"type": "disabled"})
        self.assertNotIn("thinking", payloads[1], "旧问答/Agent调用设置不改变")
        self.service.recognize(self.image, save=False)
        self.assertEqual(self.client.options[0]["thinking"], {"type": "disabled"})
        self.assertEqual(self.client.options[0]["max_tokens"], 4096)

    def test_30_specific_failures_have_distinct_recovery(self):
        for code in ("missing_api_key", "http_401", "http_402", "http_429", "network_error", "http_400", "timeout"):
            self.client.result = LlmResult(ok=False, error={"code": code, "detail": "sk-private-secret"})
            result = self.service.recognize(self.image, save=False)
            self.assertEqual(result["error"]["code"], code)
            self.assertTrue(result["error"]["action"])
            self.assertNotIn("sk-private", json.dumps(result))

    def test_cloud_socket_permission_denial_stops_without_retry(self):
        from urllib.error import URLError
        from guanyi.ai.llm_client import LlmClient

        blocked = PermissionError("sensitive detail")
        blocked.winerror = 10013
        client = LlmClient(api_key="test", retries=2)
        self.service.client = client
        with patch.object(client, "_post", side_effect=URLError(blocked)) as post:
            record = self.service.recognize(self.image, save=False)
        post.assert_called_once()
        self.assertEqual(record["attempts"], 1)
        self.assertEqual(record["error"]["code"], "network_error")
        self.assertEqual(record["error"]["details"]["winerror"], 10013)
        self.assertIn("出站权限", record["error"]["action"])
        self.assertNotIn("sensitive detail", json.dumps(record))

    def test_cloud_transient_network_failure_still_retries(self):
        from urllib.error import URLError
        from guanyi.ai.llm_client import LlmClient

        client = LlmClient(api_key="test", retries=2)
        response = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
        with (
            patch.object(client, "_post", side_effect=[URLError(ConnectionResetError()), (response, 1)]),
            patch("guanyi.ai.llm_client.time.sleep") as sleep,
        ):
            result = client.chat([])
        self.assertTrue(result.ok)
        self.assertEqual(result.attempts, 2)
        sleep.assert_called_once_with(1.5)

    def test_31_missing_reference_diagnosed_before_model_call(self):
        with patch("guanyi.app.vision_service.load_references", side_effect=OSError("missing")):
            result = self.service.recognize(self.image, game="sts2", save=False, cloud_gallery=False)
        self.assertEqual(result["error"]["code"], "reference_error")
        self.assertEqual(self.client.messages, [])

    def test_cloud_block_warning_does_not_guess_zero_or_borrow_another_bar(self):
        from guanyi.vision.status_counters import block_warnings

        value = valid_observation()
        value["player"]["block"] = None
        self.client.result.text = json.dumps(value)
        gallery = {"gallery_size": 1, "rows": [dict(owner="player", index=0, matches=[], blue_rim=False)]}
        with patch("guanyi.app.vision_service.match_status_icons", return_value=gallery):
            result = self.service.recognize(self.image, game="sts2", backend="cloud", save=False)
        self.assertTrue(result["ok"], result["error"])
        self.assertEqual(len(self.client.messages), 1)
        self.assertEqual(result["status"], "partial")
        self.assertIsNone(result["observation"]["player"]["block"])
        self.assertIn("玩家格挡未读清", result["summary"])
        self.assertIn("玩家格挡未读清", result["warnings"][0])
        value["player"]["block"] = 0
        gallery["rows"].append(dict(owner="enemy", index=0, blue_rim=True))
        self.assertIn("敌人1", next(block_warnings(value, gallery)))
        gallery["rows"].append(dict(owner="enemy", index=1, blue_rim=True))
        self.assertEqual(list(block_warnings(value, gallery)), [])

    def test_cloud_intent_hint_only_adds_text_and_never_supplies_a_count(self):
        from PIL import ImageDraw

        image = Image.new("RGB", (400, 240), "#302818")
        draw = ImageDraw.Draw(image)
        draw.rectangle((75, 43, 102, 80), fill=(139, 94, 205))
        draw.text((62, 67), "7", fill="white", font_size=18)
        image.save(self.image)
        row = dict(index=0, candidate=None, intent_source_box=(0, 0, 200, 142))
        value = valid_observation()
        value["enemies"][0].update(intent="添加状态牌", intent_damage=None, intent_hits=None)
        self.client.result = LlmResult(ok=True, text=json.dumps(value), finish_reason="stop")
        with patch("guanyi.app.vision_service.match_monsters", return_value={"rows": [row], "templates": 1}):
            result = self.service.recognize(self.image, game="sts2", backend="cloud", save=False)
        self.assertTrue(result["ok"], result["error"])
        self.assertEqual(len(self.client.messages), 1)
        original = build_messages(prepare_image(self.image), game="sts2")
        system, user = self.client.messages[0]
        self.assertEqual(system, original[0])
        self.assertEqual(user["content"][:-1], original[1]["content"])
        hint = user["content"][-1]["text"]
        self.assertIn("添加状态牌×N", hint)
        self.assertNotIn("7", hint)
        self.assertTrue(result["request_settings"]["intent_hints"])
        self.assertIn("intent_hints_ms", result["gallery_timings"])
        self.assertEqual(result["attached_crops"], [])
        self.assertNotIn("intent_pass", result)
        self.assertEqual(result["observation"]["enemies"][0]["intent"], "添加状态牌")
        self.assertEqual(result["status"], "partial")
        warning = "敌人1：" + result["monster_gallery"]["rows"][0]["intent_warning"]
        self.assertIn("张数", warning)
        self.assertIn(warning, result["warnings"])
        self.assertIn(warning, result["summary"])

        # A reported count does not justify copying it to attack damage.
        row.pop("intent_warning")
        value["enemies"][0].update(intent="添加状态牌×7", intent_damage=7, intent_hits=1)
        self.client.result.text = json.dumps(value)
        with patch("guanyi.app.vision_service.match_monsters", return_value={"rows": [row], "templates": 1}):
            result = self.service.recognize(self.image, game="sts2", backend="cloud", save=False)
        self.assertEqual(len(self.client.messages), 2)
        self.assertIn("攻击数字", row["intent_warning"])
        self.assertEqual(result["observation"]["enemies"][0]["intent_damage"], 7)

    def test_cloud_shape_only_arrow_is_checked_locally_and_traceable(self):
        from PIL import ImageDraw

        image = Image.new("RGB", (400, 240), "#302818")
        draw = ImageDraw.Draw(image)
        draw.polygon([(90, 40), (108, 58), (98, 58), (98, 76), (82, 76), (82, 58), (72, 58)],
                     fill=(65, 175, 215))
        draw.rectangle((60, 113, 130, 141), fill="orange")  # Sprite below the icon row.
        image.save(self.image)
        row = dict(index=0, candidate={"name": "敌人"}, intent_source_box=(0, 0, 200, 142))
        value = valid_observation()
        value["enemies"][0].update(intent="蓝色向上箭头", intent_damage=None, intent_hits=None)
        self.client.result = LlmResult(ok=True, text=json.dumps(value), finish_reason="stop")
        with patch("guanyi.app.vision_service.match_monsters", return_value={"rows": [row], "templates": 1}):
            result = self.service.recognize(self.image, game="sts2", backend="cloud")
        self.assertTrue(result["ok"], result["error"])
        self.assertEqual(len(self.client.messages), 1)
        self.assertFalse(result["request_settings"]["intent_hints"])
        self.assertNotIn("intent_pass", result)
        self.assertEqual(result["observation"]["enemies"][0]["intent"], "增益")
        saved = json.loads(Path(result["saved_path"]).read_text(encoding="utf-8"))
        self.assertEqual(json.loads(saved["raw_response"])["enemies"][0]["intent"], "蓝色向上箭头")
        self.assertEqual([(x["field"], x["previous"]) for x in saved["normalizations"]],
                         [("enemies[0].intent", "蓝色向上箭头")])

    def test_32_nonattack_intent_has_no_unknown_hit_summary(self):
        from guanyi.vision.schema import summarize_observation
        value = valid_observation()
        value["enemies"][0].update(intent="增益", intent_damage=None, intent_hits=None)
        text = summarize_observation(value)
        self.assertIn("意图：增益", text)
        self.assertNotIn("次数未识别", text)

    def test_33_statuses_allow_visible_counters_and_unknown_names(self):
        value = valid_observation()
        value["player"]["statuses"] = [{"name": "力量", "amount": -2}]
        value["enemies"][0]["statuses"] = [{"name": None, "amount": 9}]
        parsed = parse_observation(json.dumps(value))
        self.assertEqual(parsed["player"]["statuses"][0]["amount"], -2)
        self.assertIsNone(parsed["enemies"][0]["statuses"][0]["name"])
        for amount in (True, "9", 1.5):
            value["enemies"][0]["statuses"][0]["amount"] = amount
            with self.assertRaises(ObservationError):
                parse_observation(json.dumps(value))

    def test_34_status_rules_do_not_invent_counters(self):
        from guanyi.vision.profiles import apply_rules
        from guanyi.vision.schema import summarize_observation
        value = valid_observation()
        value["player"]["statuses"] = []
        value["enemies"][0]["statuses"] = [{"name": "难以杀灭", "amount": 9}, {"name": "虚弱", "amount": None}]
        apply_rules(value, "sts2")
        status = value["enemies"][0]["statuses"][0]
        self.assertEqual(status["amount"], 9)
        self.assertEqual(status["rule_id"], "HARD_TO_KILL")
        self.assertIsNone(value["enemies"][0]["statuses"][1]["amount"])
        self.assertIn("数值9，伤害上限", summarize_observation(value))

    def test_35_optional_statuses_remain_backward_compatible(self):
        value = valid_observation()
        value["player"].pop("statuses", None)
        self.assertEqual(parse_observation(json.dumps(value)), value)

    def test_36_auto_title_enables_adapter_and_tracks_cost(self):
        detection = LlmResult(ok=True, text='{"game":"sts2","title":"Slay the Spire 2"}',
                              cost={"cost_total_yuan": .001})
        observation = valid_observation()
        observation["hand"] = [{"name": "笨拙", "cost": 1, "upgraded": None}]
        client = FakeClient()
        replies = [detection, LlmResult(ok=True, text=json.dumps(observation), cost={"cost_total_yuan": .002})]
        def chat(messages, **kwargs):
            client.messages.append(messages)
            return replies.pop(0)
        client.chat = chat
        result = VisionService(client=client).recognize(self.image, game="auto", save=False)
        self.assertTrue(result["ok"])
        self.assertEqual(result["game_profile"], "sts2")
        self.assertEqual(result["cost"]["cost_total_yuan"], .003)
        self.assertEqual(result["prompt_version"], "vision-v8-gallery")
        self.assertFalse(result["request_settings"]["intent_hints"])
        self.assertEqual(result["request_settings"]["same_frame_crops"], ["status"])
        self.assertEqual(result["attached_crops"], [])  # No matched icons on this solid frame.
        self.assertEqual(result["references"], [])
        self.assertEqual(len(client.messages), 2)  # title, then one extraction
        self.assertEqual(sum(p["type"] == "image_url" for p in client.messages[1][1]["content"]), 1)
        self.assertFalse(result["observation"]["hand"][0]["playable"])
        self.assertNotIn(self.image.name, json.dumps(client.messages[0]))

    def test_37_unconfirmed_title_does_not_enable_sts2(self):
        from guanyi.vision.game_detection import detect_game
        from guanyi.agent.runtime import wait_call
        for title in ("", "Slay the Spire", "Plants vs. Zombies", "card game"):
            self.client.result = LlmResult(ok=True, text=json.dumps({"game": "sts2", "title": title}))
            game, _, _ = detect_game(self.client, prepare_image(self.image), time.monotonic()+2, wait_call)
            self.assertEqual(game, "generic")

    def test_38_hover_text_belongs_only_to_associated_enemy(self):
        from guanyi.vision.schema import annotate_tooltip_sources
        value = valid_observation()
        value["enemies"][0]["statuses"] = [{"name": "难以杀灭", "amount": 9}]
        value["enemies"].append(copy.deepcopy(value["enemies"][0]))
        value["enemies"][1]["statuses"][0]["amount"] = 7
        value["tooltips"] = [{"owner": "enemy", "owner_index": 0, "title": "难以杀灭", "text": "伤害不超过9点"}]
        parsed = parse_observation(json.dumps(value));annotate_tooltip_sources(parsed)
        one, two = parsed["enemies"]
        self.assertEqual(one["statuses"][0]["description"], "伤害不超过9点")
        self.assertEqual(one["statuses"][0]["source"], "tooltip")
        self.assertNotIn("description", two["statuses"][0])
        self.assertEqual(two["statuses"][0]["amount"], 7)

    def test_39_hover_window_owner_validation_and_unknown_owner(self):
        value = valid_observation()
        value["tooltips"] = [{"owner": "enemy", "owner_index": 99, "title": "难以杀灭", "text": "9"}]
        with self.assertRaises(ObservationError):
            parse_observation(json.dumps(value))
        value["tooltips"][0].update(owner="unknown", owner_index=None)
        from guanyi.vision.schema import summarize_observation
        self.assertIn("所属对象未确认", summarize_observation(parse_observation(json.dumps(value))))

    def test_40_auto_auth_failure_stops_before_extraction(self):
        self.client.result = LlmResult(ok=False, error={"code": "http_401"})
        result = self.service.recognize(self.image, game="auto", save=False)
        self.assertFalse(result["ok"])
        self.assertEqual(len(self.client.messages), 1)
        self.assertEqual(result["error"]["code"], "http_401")


if __name__ == "__main__":
    unittest.main(verbosity=2)
