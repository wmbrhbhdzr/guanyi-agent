import json
import base64
import threading
import time
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from guanyi.ai.llm_client import LlmResult
from guanyi.app.vision_service import VisionService
from guanyi.vision.images import prepare_image
from guanyi.vision.profiles import ROOT
from guanyi.vision.sts2_icons import apply_icon_matches, match_status_icons
from guanyi.vision.status_counters import read_status_counters
from test_vision import FakeClient, valid_observation


class StatusGalleryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "frame.png"
        self.base = Image.new("RGB", (960, 540), "#302818")

    def draw_row(self, x, y, icons):
        draw = ImageDraw.Draw(self.base)
        draw.rectangle((x, y-1, x+64, y+1), fill=(241, 55, 62))
        draw.rectangle((x+35, y-4, x+45, y+4), fill=(144, 0, 0))
        draw.line((x+37, y+3, x+42, y-3), fill=(255, 246, 226), width=2)
        for slot, filename in enumerate(icons):
            if filename is None:
                continue
            with Image.open(ROOT/"knowledge/visual/sts2"/filename) as src:
                icon = src.convert("RGBA")
            icon = icon.crop(icon.getbbox())
            icon.thumbnail((18, 18))
            cx = x + (7 if x < 400 else 13) + 24*slot
            self.base.paste(icon, (cx-icon.width//2, y+16-icon.height//2), icon)

    def test_service_uses_gallery_on_translated_scaled_frame(self):
        self.draw_row(160, 295, ["power_pyre.webp", "power_strength.webp"])
        self.draw_row(580, 312, ["power_hard_to_kill.webp"])
        self.base.resize((1440,810), Image.Resampling.LANCZOS).save(self.path)
        value = valid_observation()
        value["player"]["statuses"] = [{"name":None, "amount":7}]
        value["enemies"][0]["statuses"] = [{"name":None, "amount":3}]
        local = FakeClient()
        first = LlmResult(ok=True, text=json.dumps(value), model="local", finish_reason="stop")
        second = LlmResult(ok=True, text='{"C":3,"B":null,"A":null}', model="local", finish_reason="stop")
        local.chat = unittest.mock.Mock(side_effect=[first, second])
        out = VisionService(local_client=local).recognize(self.path, backend="local", game="sts2", save=False)
        self.assertTrue(out["ok"], out["error"])
        player = out["observation"]["player"]["statuses"]
        self.assertEqual([s["rule_id"] for s in player], ["PYRE", "STRENGTH"])
        self.assertEqual([s["amount"] for s in player], [None, None])
        enemy = out["observation"]["enemies"][0]["statuses"][0]
        self.assertEqual((enemy["name"], enemy["amount"]), ("难以杀灭", 3))
        self.assertIn("第1个=薪火之源", local.chat.call_args_list[0].args[0][1]["content"][-1]["text"])
        self.assertEqual(out["counter_pass"]["read"], 1)
        self.assertEqual(local.chat.call_args_list[1].kwargs["response_format"]["json_schema"]["schema"]["required"],
                         ["A","B","C"])
        self.assertEqual(json.loads(out["raw_response"]), value)

    def test_hidden_unknown_and_unanchored_are_not_named(self):
        self.draw_row(135, 265, ["power_strength.webp"])
        ImageDraw.Draw(self.base).rectangle((130, 273, 152, 285), fill="#302818")
        # A clear sprite away from the health bar must not be adopted.
        self.draw_row(610, 280, ["power_weak.webp"])
        ImageDraw.Draw(self.base).rectangle((605, 270, 680, 285), fill="#302818")
        self.base.save(self.path)
        gallery = match_status_icons(prepare_image(self.path))
        self.assertEqual(len(gallery["rows"]), 1)
        self.assertFalse(gallery["rows"][0]["matches"])
        v = valid_observation()
        v["player"]["statuses"] = [{"name": "敏捷", "amount":None}]
        apply_icon_matches(v, gallery)
        self.assertIsNone(v["player"]["statuses"][0]["name"])

    def test_all_ten_gallery_templates_including_similar_debuffs(self):
        folder = ROOT / "knowledge/visual/sts2"
        powers = [r for r in json.loads((folder/"references.json").read_text(encoding="utf-8"))
                  if r.get("kind") == "power"]
        self.draw_row(95, 284, [r["file"] for r in powers])
        self.base.save(self.path)
        matches = match_status_icons(prepare_image(self.path))["rows"][0]["matches"]
        self.assertEqual([(h["slot"],h["id"]) for h in matches],
                         [(i,r["id"]) for i,r in enumerate(powers)])

    def test_equal_first_and_second_candidates_are_ambiguous(self):
        from guanyi.vision.sts2_icons import _templates
        variants = _templates()["力量"][1]
        identical = {"力量":("STRENGTH",variants), "近似图标":("OTHER",variants)}
        self.draw_row(150, 290, ["power_strength.webp"])
        self.base.save(self.path)
        with patch("guanyi.vision.sts2_icons._templates", return_value=identical):
            row = match_status_icons(prepare_image(self.path))["rows"][0]
        self.assertEqual(row["matches"], [])

    def test_tooltip_wins_and_enemy_owner_count_must_agree(self):
        self.draw_row(125, 270, ["power_juggernaut.webp"])
        self.draw_row(605, 282, ["power_strength.webp"])
        self.base.save(self.path)
        g = match_status_icons(prepare_image(self.path))
        v = valid_observation()
        tooltip = {"name":"已悬停核对", "amount":2, "source":"tooltip"}
        v["player"]["statuses"] = [tooltip.copy()]
        v["enemies"] += [{"statuses":None}]
        apply_icon_matches(v, g)
        self.assertEqual(v["player"]["statuses"], [tooltip])
        self.assertTrue(all(not e.get("statuses") for e in v["enemies"]))

    def test_generic_and_cloud_skip_local_matching(self):
        self.base.save(self.path)
        svc = VisionService(client=FakeClient(), local_client=FakeClient())
        with patch("guanyi.app.vision_service.match_status_icons", side_effect=AssertionError):
            for backend, game in (("local","generic"), ("cloud","sts2")):
                self.assertTrue(svc.recognize(self.path, backend=backend, game=game, save=False)["ok"])

    def test_power_misused_as_enemy_name_and_triplicated_unknowns(self):
        for x in (490, 665, 825):
            self.draw_row(x, 300, ["power_hard_to_kill.webp"])
        self.base.save(self.path)
        value = valid_observation()
        value["enemies"] = [{**value["enemies"][0], "name":"难以杀灭",
                             "statuses":[{"name":None, "amount":9} for _ in range(3)]}
                            for _ in range(3)]
        local = FakeClient()
        local.chat = unittest.mock.Mock(side_effect=[
            LlmResult(ok=True, text=json.dumps(value), model="local"),
            LlmResult(ok=True, text='{"C":9,"A":9,"B":9}', model="local")])
        out = VisionService(local_client=local).recognize(self.path, backend="local", game="sts2", save=False)
        self.assertTrue(out["ok"], out["error"])
        self.assertEqual(len(out["observation"]["enemies"]), 3)
        for enemy in out["observation"]["enemies"]:
            self.assertIsNone(enemy["name"])
            self.assertEqual([(s["name"],s["amount"]) for s in enemy["statuses"]], [("难以杀灭",9)])
        self.assertEqual(json.loads(out["raw_response"]), value)

    def test_repeated_unknown_with_visible_unlisted_sprite_is_preserved(self):
        self.draw_row(605, 290, ["power_hard_to_kill.webp"])
        cx, cy = 605+13+24, 290+16
        ImageDraw.Draw(self.base).line((cx-6, cy-6, cx+6, cy+6), fill="cyan", width=4)
        self.base.save(self.path)
        gallery = match_status_icons(prepare_image(self.path))
        v = valid_observation()
        v["enemies"][0]["statuses"] = [{"name":None, "amount":9} for _ in range(2)]
        apply_icon_matches(v, gallery)
        self.assertEqual(v["enemies"][0]["statuses"][1], {"name":None, "amount":9})
        self.assertNotIn("discarded_duplicate_slots", gallery["rows"][0])

    def test_empty_player_row_drops_zero_cost_card_leak_only_with_quiet_pixels(self):
        self.draw_row(160, 295, [])
        self.base.save(self.path)
        g = match_status_icons(prepare_image(self.path))
        for name,amount,source,quiet,removed in [
            ("愤怒+",0,None,[0,1],True), (None,0,None,[0,1],True),
            ("愤怒+",0,None,[],False), ("力量",0,None,[0,1],False),
            (None,2,None,[0,1],False), ("愤怒+",0,"tooltip",[0,1],False),
        ]:
            with self.subTest(name=name,amount=amount,source=source,quiet=quiet):
                v=valid_observation()
                v["hand"][0]["name"]="愤怒+"
                v["player"]["statuses"]=[{"name":name,"amount":amount,"source":source}]
                g["rows"][0]["quiet_slots"]=quiet
                apply_icon_matches(v,g)
                self.assertEqual(v["player"]["statuses"]==[],removed)

    def test_panel_row_labels_are_not_creature_names(self):
        from guanyi.vision.profiles import apply_rules
        v = valid_observation()
        v["enemies"] = [{**v["enemies"][0], "name":name} for name in ("E1", "E2", "外骨骼虫")]
        apply_rules(v, "sts2", check_enemy_names=True)
        self.assertEqual([e["name"] for e in v["enemies"]], [None, None, "外骨骼虫"])

    def test_native_crops_bind_player_and_enemy_slots_without_rereading_file(self):
        self.draw_row(165, 280, ["power_juggernaut.webp"])
        self.draw_row(610, 300, ["power_strength.webp"])
        self.base.resize((2560,1440)).save(self.path)
        frame = prepare_image(self.path, keep_source=True)
        gallery = match_status_icons(frame)
        obs = valid_observation()
        apply_icon_matches(obs, gallery)
        self.path.unlink()
        local = FakeClient(LlmResult(ok=True, text='{"B":-2,"A":6}', model="local"))
        report = read_status_counters(frame, obs, gallery, local, time.monotonic()+2, None, self.path.parent)
        self.assertEqual(report["oriented_source_size"], [2560,1440])
        self.assertEqual(obs["player"]["statuses"][0]["amount"], 6)
        self.assertEqual(obs["enemies"][0]["statuses"][0]["amount"], -2)
        batch = report["batches"][0]
        region = batch["regions"]["B"]
        self.assertEqual((region["owner"], region["owner_index"], region["slot"]), ("enemy",0,0))
        # Blood bar bounds and icon coordinates are in original, oriented pixels.
        self.assertLess(region["bar_box"][1], 800)
        self.assertGreater(region["bar_box"][3], 800)
        self.assertGreater(region["icon_box"][0], 1500)
        sent = local.messages[0][0]["content"][0]["image_url"]["url"].split(",")[1]
        self.assertEqual(base64.b64decode(sent), Path(batch["ocr_image_path"]).read_bytes())
        self.assertNotEqual(Path(batch["image_path"]).read_bytes(), base64.b64decode(sent))

    def test_counter_reply_with_wrong_keys_or_type_cannot_cross_assign(self):
        self.draw_row(160, 295, ["power_pyre.webp"])
        self.base.save(self.path)
        frame = prepare_image(self.path, keep_source=True)
        g = match_status_icons(frame)
        for response in ('{"A": 1, "B": 2}', '{"A": true}', '{"A": 1, "A": 2}', '{}'):
            obs = valid_observation()
            apply_icon_matches(obs, g)
            obs["player"]["statuses"][0]["amount"] = 3
            local = FakeClient(LlmResult(ok=True, text=response, model="local"))
            report = read_status_counters(frame, obs, g, local, time.monotonic()+2, None)
            self.assertEqual(report["batches"][0]["error"], "invalid_counters")
            self.assertIsNone(obs["player"]["statuses"][0]["amount"])

    def test_no_secondary_request_for_cancel_timeout_or_unmatched_rows(self):
        self.draw_row(160,295, ["power_pyre.webp"])
        self.base.save(self.path)
        frame = prepare_image(self.path, keep_source=True)
        g = match_status_icons(frame)
        client = FakeClient()
        obs = valid_observation()
        cancel = threading.Event()
        self.assertEqual(read_status_counters(frame,obs,g,client,time.monotonic()+2,cancel)["total"],0)
        apply_icon_matches(obs,g)
        self.assertEqual(read_status_counters(frame,obs,g,client,time.monotonic()-1,cancel)["batches"][0]["error"],"timeout")
        cancel.set()
        self.assertEqual(read_status_counters(frame,obs,g,client,time.monotonic()+2,cancel)["batches"][0]["error"],"cancelled")
        self.assertEqual(client.messages,[])

    def test_power_gallery_sync_and_fallback_with_shared_display_names(self):
        from guanyi.vision.profiles import apply_rules
        from scripts.sync_sts2_powers import sync

        # Missing cache falls back cleanly to bundled references.json (11 powers).
        self.base.save(self.path)
        fallback = match_status_icons(prepare_image(self.path), index_file=self.path.parent / "missing.json")
        self.assertEqual(fallback["revision"], "bundled")
        self.assertEqual(fallback["gallery_size"], 11)

        # Sync deduplicates identical sprites with an untranslated alias while keeping distinct sprites that share a display name.
        cache_dir = self.path.parent / "power-cache"
        assets = cache_dir / "assets"
        assets.mkdir(parents=True)
        (assets / "left_power.webp").write_bytes((ROOT / "knowledge/visual/sts2/power_strength.webp").read_bytes())
        (assets / "right_power.webp").write_bytes((ROOT / "knowledge/visual/sts2/power_pyre.webp").read_bytes())
        (assets / "shackles_power.webp").write_bytes((ROOT / "knowledge/visual/sts2/power_weak.webp").read_bytes())
        (assets / "potion_power.webp").write_bytes((ROOT / "knowledge/visual/sts2/power_weak.webp").read_bytes())
        # Low-contrast dark brown cauldron with bright semi-transparent green steam (alpha=180) must not match empty #302818 floor.
        cauldron = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        cd = ImageDraw.Draw(cauldron)
        cd.rectangle((14, 28, 50, 56), fill=(36, 28, 10, 255))
        cd.rectangle((18, 6, 46, 27), fill=(30, 185, 25, 180))
        cauldron.save(assets / "concoct_power.webp", format="WEBP", lossless=True)

        records = [
            {"id": "BACK_ATTACK_LEFT", "name": "后方攻击", "type": "Buff", "stack_type": "Single",
             "image_url": "/static/images/powers/left_power.webp"},
            {"id": "BACK_ATTACK_RIGHT", "name": "后方攻击", "type": "Buff", "stack_type": "Single",
             "image_url": "/static/images/powers/right_power.webp"},
            {"id": "DARK_SHACKLES", "name": "黑暗镣铐", "type": "Debuff", "stack_type": "Counter",
             "image_url": "/static/images/powers/shackles_power.webp"},
            {"id": "SHACKLING_POTION", "name": "Temporary Strength Down", "type": "Debuff", "stack_type": "Counter",
             "image_url": "/static/images/powers/potion_power.webp"},
            {"id": "CONCOCT", "name": "调制", "type": "Buff", "stack_type": "Counter",
             "image_url": "/static/images/powers/concoct_power.webp"},
            {"id": "NO_ICON", "name": "无图状态", "type": "Buff", "stack_type": "None", "image_url": None},
        ]
        with patch("scripts.sync_sts2_powers.fetch", side_effect=AssertionError):
            manifest = sync(records, "test-rev", cache_dir)
        statuses = {e["id"]: e["status"] for e in manifest["entries"]}
        self.assertEqual(
            statuses,
            {
                "BACK_ATTACK_LEFT": "ready",
                "BACK_ATTACK_RIGHT": "ready",
                "DARK_SHACKLES": "ready",
                "SHACKLING_POTION": "duplicate_alias",
                "CONCOCT": "ready",
                "NO_ICON": "no_image",
            },
        )

        # Draw both shared-name icons on player bar and empty enemy bar; empty floor slots must stay unmatched.
        self.draw_row(140, 290, ["power_strength.webp", "power_pyre.webp"])
        self.draw_row(580, 305, [])
        self.base.save(self.path)
        gallery = match_status_icons(prepare_image(self.path), index_file=cache_dir / "manifest.json")
        self.assertEqual(gallery["revision"], "test-rev")
        self.assertEqual(gallery["gallery_size"], 4)
        p_hits = gallery["rows"][0]["matches"]
        self.assertEqual([(h["slot"], h["id"], h["name"]) for h in p_hits],
                         [(0, "BACK_ATTACK_LEFT", "后方攻击"), (1, "BACK_ATTACK_RIGHT", "后方攻击")])
        self.assertEqual(gallery["rows"][1]["matches"], [])

        obs = valid_observation()
        obs["player"]["statuses"] = []
        apply_icon_matches(obs, gallery)
        with patch("guanyi.vision.profiles.ROOT", self.path.parent):
            # Point temporary ROOT's bundled files and cached power-gallery for rule enrichment check
            pass
        self.assertEqual([s["rule_id"] for s in obs["player"]["statuses"]], ["BACK_ATTACK_LEFT", "BACK_ATTACK_RIGHT"])

    def test_highlighted_countdown_icon_still_matches_escape_artist(self):
        import numpy as np

        self.draw_row(160, 295, [])
        self.draw_row(580, 312, [])
        with Image.open(ROOT / "knowledge/visual/sts2/power_escape_artist.webp") as src:
            rgba = src.convert("RGBA")
        rgba = rgba.crop(rgba.getbbox())
        rgba.thumbnail((18, 18))
        arr = np.asarray(rgba).copy()
        # Simulate STS2 active/countdown shader brightening opaque pixels by +42 RGB
        arr[:, :, :3] = np.clip(arr[:, :, :3].astype(np.int16) + 42, 0, 255).astype(np.uint8)
        glowing = Image.fromarray(arr, "RGBA")
        cx, cy = 580 + 13, 312 + 16
        self.base.paste(glowing, (cx - glowing.width // 2, cy - glowing.height // 2), glowing)
        self.base.save(self.path)
        gallery = match_status_icons(prepare_image(self.path))
        e_hits = [r["matches"] for r in gallery["rows"] if r["owner"] == "enemy"][0]
        self.assertEqual([(h["slot"], h["id"], h["name"]) for h in e_hits], [(0, "ESCAPE_ARTIST", "逃脱大师")])
