import json
import base64
import threading
import time
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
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

    def test_anchored_separates_level_bars_and_accepts_short_fill_but_not_floor(self):
        from guanyi.vision.sts2_icons import _health_bars
        self.draw_row(455, 301, [])
        self.draw_row(547, 301, [])
        self.draw_row(690, 333, [])
        d = ImageDraw.Draw(self.base)
        d.rectangle((701, 332, 724, 334), fill="#302818")
        d.rectangle((736, 332, 755, 334), fill="#302818")
        d.rectangle((792, 344, 831, 346), fill=(241, 55, 62))
        bars = _health_bars(np.asarray(self.base, dtype=np.int16), anchored=True)
        self.assertEqual([(x, y) for x, y, _ in bars], [(455, 301), (547, 301), (690, 333)])

    def test_nearly_empty_bars_require_a_cap_label_and_both_rails(self):
        from guanyi.vision.sts2_icons import _health_bars
        draw = ImageDraw.Draw(self.base)

        def draw_low(x, y, length, fill):
            mid = x + length//2
            draw.rectangle((x, y-2, x+length, y+3), fill=(16, 26, 16))
            draw.rectangle((x, y, x+fill-1, y+1), fill=(241, 55, 62))
            draw.rectangle((mid-10, y-5, mid+10, y+5), fill=(144, 0, 0))
            for dx in (-7, 0, 7):
                draw.line((mid+dx, y-3, mid+dx, y+3), fill=(255, 246, 226))

        draw_low(145, 330, 102, 3)
        self.draw_row(452, 330, [])
        draw_low(530, 330, 80, 2)
        draw_low(640, 330, 130, 4)
        # No label, no left/right rail, or no red cap. None may borrow
        # a neighbouring label or change a complete bar's boundaries.
        for y, bounds in ((207, (48, 72)), (241, (8, 45)), (274, (75, 118)), (370, (0, 4))):
            draw_low(604, y, 120, 4)
            draw.rectangle((604+bounds[0], y-6, 604+bounds[1], y+6), fill="#302818")
        pixels = np.asarray(self.base, dtype=np.int16)
        bars = _health_bars(pixels, anchored=True)
        self.assertEqual([(x, y) for x, y, _ in bars], [(145, 330), (452, 330), (530, 330), (640, 330)])
        self.assertEqual(bars[-1][2], 770)
        self.assertEqual(_health_bars(pixels), [bars[1]])

    def test_tight_bars_need_two_independent_labels_before_splitting(self):
        from guanyi.vision.sts2_icons import _health_bars
        for gap in (3, 5, 8, 9):
            with self.subTest(gap=gap):
                self.base = Image.new("RGB", (960, 540), "#302818")
                starts = [445 + i*(65+gap) for i in range(3)]
                for x in starts:
                    self.draw_row(x, 308, [])
                self.draw_row(145, 319, [])
                # An unlabelled crack in the player's own fill must not split it.
                ImageDraw.Draw(self.base).rectangle((161, 318, 160+gap, 320), fill="#302818")
                pix = np.asarray(self.base, dtype=np.int16)
                self.assertEqual([r[0] for r in _health_bars(pix, anchored=True)], [145, *starts])
                self.assertEqual([r[0] for r in _health_bars(pix)], [145, starts[0]])

    def test_red_cost_digit_cannot_add_a_health_bar_or_remove_a_shield(self):
        from guanyi.vision.sts2_icons import _exclude_hand_badges
        d = ImageDraw.Draw(self.base)
        for x in (344, 535):
            y = 420
            d.ellipse((x-11, y-11, x+11, y+11), fill=(220, 60, 56))
            d.rectangle((x-4, y-7, x+4, y+6), fill=(144, 0, 0))
            d.line((x, y-4, x, y+4), fill=(255, 246, 226), width=3)
        pixels = np.asarray(self.base, dtype=np.int16)
        bars = [(154, 370, 244), (337, 412, 351), (528, 412, 542), (650, 415, 665)]
        self.assertEqual(_exclude_hand_badges(pixels, bars, set()), [bars[0], bars[-1]])
        self.assertEqual(_exclude_hand_badges(pixels, bars, {(528, 412)}), [bars[0], *bars[2:]])

    def test_lower_neighbour_limits_icon_search_even_when_hp_labels_are_offset(self):
        from guanyi.vision import sts2_icons as icons
        self.draw_row(450, 297, ["power_strength.webp", None, None, None, "power_weak.webp"])
        self.draw_row(545, 326, ["power_frail.webp"])
        self.base.save(self.path)
        frame = prepare_image(self.path)
        with patch.object(icons, "CACHE", self.path.parent):
            rows = match_status_icons(frame, align_rows=True)["rows"]
        self.assertEqual([[h["id"] for h in r["matches"]] for r in rows], [["STRENGTH"], ["FRAIL"]])

    def test_dense_strip_realigns_one_row_without_moving_its_bar_or_shield(self):
        from guanyi.vision import sts2_icons as icons
        folder = ROOT / "knowledge/visual/sts2"
        powers = [r for r in json.loads((folder / "references.json").read_text(encoding="utf-8"))
                  if r.get("kind") == "power"][:5]
        image = Image.new("RGB", (1920, 1080), "#2f1e16")
        d = ImageDraw.Draw(image)
        d.rectangle((400, 638, 620, 642), fill=(241,55,62))
        d.rectangle((481, 631, 543, 649), fill=(144,0,0))
        d.text((484, 628), "55/80", font_size=21, fill=(255,246,226))
        for slot, power in enumerate(powers):
            with Image.open(folder / power["file"]) as source:
                icon = source.convert("RGBA")
            icon = icon.crop(icon.getbbox())
            icon.thumbnail((30, 30))
            image.paste(icon, (406 + 40*slot - icon.width//2, 666 - icon.height//2), icon)
        image.save(self.path)
        frame = prepare_image(self.path, keep_source=True)
        with patch.object(icons, "CACHE", self.path.parent):
            with patch.object(icons, "_realign_strip"):
                initial = match_status_icons(frame, align_rows=True)["rows"][0]
            current = match_status_icons(frame, align_rows=True)["rows"][0]
        self.assertEqual(initial["anchor"], current["anchor"])
        self.assertLess(len(initial["matches"]), len(powers))
        self.assertEqual(current["icon_scale"], 1.2)
        self.assertEqual(current["quiet_slots"], [])
        self.assertEqual([(h["id"],h["slot"]) for h in current["matches"]],
                         [(p["id"],i) for i,p in enumerate(powers)])

    def test_edge_strip_recovers_one_or_two_icons_without_shifting_bars(self):
        from guanyi.vision import sts2_icons as icons
        # Synthetic rows, both with the first mark straddling the left cap.
        # These are ordinary bundled icons; no private cache or game file.
        for x in (470, 650):
            self.draw_row(x, 300, [])
        for x, filename in [(472, "power_strength.webp"), (652, "power_strength.webp"),
                            (672, "power_frail.webp")]:
            with Image.open(ROOT / "knowledge/visual/sts2" / filename) as f:
                sprite = f.convert("RGBA")
            sprite = sprite.crop(sprite.getbbox())
            sprite.thumbnail((15, 15))
            self.base.paste(sprite, (x - sprite.width//2, 312 - sprite.height//2), sprite)
        self.base.save(self.path)
        frame = prepare_image(self.path)
        with patch.object(icons, "CACHE", self.path.parent):
            with patch.object(icons, "_edge_strip"):
                before = match_status_icons(frame, align_rows=True)["rows"]
            rows = match_status_icons(frame, align_rows=True)["rows"]
            legacy = match_status_icons(frame)["rows"]
        self.assertEqual([r["anchor"] for r in rows], [r["anchor"] for r in before])
        self.assertFalse(any(r["matches"] for r in before + legacy))
        self.assertEqual([[(h["id"], h["slot"]) for h in r["matches"]] for r in rows],
                         [[("STRENGTH", 0)], [("STRENGTH", 0), ("FRAIL", 1)]])
        for row in rows:
            self.assertEqual(row["icon_scale"], 1.2)
            self.assertEqual(row["quiet_slots"], [])
            self.assertTrue(row["realignment"]["edge"])
            self.assertLess(abs(row["matches"][0]["center"][0] - row["anchor"][0]), 6)

    def test_edge_strip_needs_ownership_and_an_unambiguous_whole_row(self):
        from guanyi.vision import sts2_icons as icons
        x, y = 600, 315
        draw = ImageDraw.Draw(self.base)
        for centre in (x + 2, x + 26):
            draw.ellipse((centre-8, y+7, centre+8, y+23), fill="white")
        pixels = np.asarray(self.base, np.int16)
        grids = {1: (pixels, pixels.astype(np.float32))}
        def attempt(results, *, previous=(), right=900, **changes):
            row = dict(owner="enemy", anchor=[x,y], span=[x,x+95], matches=[], quiet_slots=[], blue_rim=False)
            row.update(changes)
            with patch.object(icons, "_match", side_effect=results):
                icons._edge_strip(row, grids, self.base, {}, right, 1, previous)
            self.assertNotIn("realignment", row)
            self.assertEqual(row["matches"], [])
        first = dict(id="A", error=6, margin=15)
        for last in (None, first, dict(first, id="B", margin=4), dict(first, id="B", error=24)):
            attempt([first, last])
        attempt([first], right=x+32)
        attempt([], previous=[{"matches": [{"center": [x-9, y+16]}]}])
        attempt([], blue_rim=True)
        attempt([], owner="player")
        attempt([], quiet_slots=[0])

    def test_strip_rejects_duplicates_gaps_reordering_and_a_different_physical_icon(self):
        from guanyi.vision.sts2_icons import _consistent_strip
        def hit(name, slot, x):
            return dict(id=name, slot=slot, center=[x, 120], error=12, margin=15)
        a, b, c = (hit(name, i, 40+24*i) for i,name in enumerate("ABC"))
        self.assertTrue(_consistent_strip([a, c], [a, b, c], 1))
        self.assertTrue(_consistent_strip([a], [dict(a, center=[37, 120]), b], 1))
        self.assertFalse(_consistent_strip([a], [a, dict(b, error=21)], 1))
        self.assertFalse(_consistent_strip([a], [c, b], 1))
        self.assertFalse(_consistent_strip([b], [a, b], 1))
        for before, after in [([], [a, b]), ([b, a], [a, b, c]), ([hit("B", 1, 22)], [a, b, c]),
                              ([hit("D", 1, 64)], [a, b, c]), ([], [a, dict(b, slot=2), c]),
                              ([], [a, dict(b, id="A"), c]), ([], [a, b, dict(c, margin=1)]),
                              ([], [a, b, dict(c, error=32)])]:
            self.assertFalse(_consistent_strip(before, after, 1))

    def test_first_wide_counter_permits_a_tighter_strip_only_on_full_agreement(self):
        from guanyi.vision import sts2_icons as icons
        pixels = np.zeros((540, 960, 3), dtype=np.int16)
        x, y = 613, 316
        for slot in range(3):
            mid = x + slot*20
            pixels[y-6:y+7, mid-4:mid+5] = 220
        first = dict(slot=0, id="A", center=[x,y], error=10, margin=15, counter_overlap=True)
        for last, expected in [("C", ["A","B","C"]), ("B", ["A"]), (None, ["A"])]:
            def match(pixels, mid, cy, *args, **kwargs):
                label = {x:"A", x+20:"B", x+40:last}.get(mid)
                return dict(id=label, error=10, margin=15) if label else None

            row = dict(owner="enemy", anchor=[600,300], quiet_slots=[3], matches=[first])
            with self.subTest(last=last), patch.object(icons, "_match", side_effect=match):
                icons._realign_strip(row, {1:(pixels, pixels)}, Image.new("RGB",(960,540)), {}, 900, 1)
                self.assertEqual([hit["id"] for hit in row["matches"]], expected)

    def test_complete_prefix_can_recover_drift_on_the_final_icon(self):
        from guanyi.vision import sts2_icons as icons
        pixels = np.zeros((540, 960, 3), dtype=np.int16)
        x, y = 200, 318
        for slot in range(4):
            mid = x + slot*22
            pixels[y-6:y+7, mid-4:mid+5] = 220
        original = [dict(slot=i, id=name, center=[x+i*24,y], error=10, margin=16)
                    for i, name in enumerate("ABC")]
        for end, expected in [("D", "ABCD"), ("B", "ABC"), (None, "ABC")]:
            def match(pixels, mid, cy, *args, **kwargs):
                label = {x+22:"B", x+44:"C", x+66:end}.get(mid)
                return dict(id=label, error=9, margin=13) if label else None

            row = dict(owner="player", anchor=[193,302], quiet_slots=[4], matches=original)
            with self.subTest(end=end), patch.object(icons, "_match", side_effect=match):
                icons._realign_strip(row, {1:(pixels, pixels)}, Image.new("RGB",(960,540)), {}, 850, 1)
                self.assertEqual("".join(hit["id"] for hit in row["matches"]), expected)
                if end == "D":
                    self.assertEqual(row["realignment"]["pitch"], 22)

    def test_unknown_tail_preserves_only_a_named_aligned_prefix(self):
        from guanyi.vision.sts2_icons import clear_resolved_status_notes
        for raw, expected in [(["甲","乙",None], [2,3,1]), ([None,"乙",None], [None,None,1]),
                              (["甲","乙","甲"], [None,None,1])]:
            obs = valid_observation()
            obs["player"]["statuses"] = [dict(name=n, amount=k) for n,k in zip(raw, (2,3,1))]
            row = dict(owner="player", matches=[dict(id=n, name=n, slot=i) for i,n in enumerate("甲乙")])
            apply_icon_matches(obs, dict(rows=[row]))
            self.assertEqual([s["amount"] for s in obs["player"]["statuses"]], expected)
        obs = valid_observation()
        obs["player"]["statuses"] = [dict(name="甲", amount=1), dict(name=None, amount=2)]
        obs["uncertainties"] = [f"玩家血条下第2个图标名称未匹配，仅记录可见数值{k}" for k in (2,3)]
        gallery = dict(rows=[dict(owner="player", matches=[dict(id=n,name=n,slot=i) for i,n in enumerate("甲乙")])])
        apply_icon_matches(obs, gallery)
        clear_resolved_status_notes(obs, gallery)
        self.assertEqual(obs["uncertainties"], ["玩家血条下第2个图标名称未匹配，仅记录可见数值3"])

    def test_group_note_requires_matching_number_of_icons_and_visible_counts(self):
        from guanyi.vision.sts2_icons import clear_resolved_status_notes
        statuses = [dict(name="甲",amount=80),dict(name="乙",amount=4),dict(name="丙",amount=1)]
        hits = [dict(name=s["name"],slot=i,applied=True) for i,s in enumerate(statuses)]
        note = "敌人血条下三个状态图标的具体名称无法从画面确认，仅记录可见数值"
        obs = dict(enemies=[dict(statuses=statuses)], uncertainties=[note+"80、4、1", note+"80、4、2",
                  "敌人血条下两个状态图标名称未显示，无法确认", "敌人增益意图的具体效果未知"])
        clear_resolved_status_notes(obs, dict(rows=[dict(owner="enemy",matches=hits)]))
        self.assertEqual(len(obs["uncertainties"]), 3)
        self.assertNotIn(note+"80、4、1", obs["uncertainties"])

    def test_two_matched_icons_clear_only_descriptions_and_consistent_amounts(self):
        from guanyi.vision.sts2_icons import clear_resolved_status_notes
        statuses = [dict(name="甲", amount=9), dict(name="乙", amount=3)]
        hits = [dict(slot=i, name=s["name"], applied=True) for i, s in enumerate(statuses)]
        note = "敌人血条下两个状态图标的具体名称无法确定；"
        digits = note+"左侧图标旁可见数字9，右侧图标旁可见数字"
        shapes = note+"左侧为蓝色圆形图标，右侧为红色心形带裂纹图标。"
        other = note+"左侧图标层数可能被挡住"
        obs = dict(enemies=[dict(statuses=statuses)], uncertainties=[digits+"3", digits+"2", shapes, other])
        gallery = dict(rows=[dict(owner="enemy",matches=hits)])
        hits[1]["applied"] = False
        clear_resolved_status_notes(obs, gallery)
        self.assertEqual(len(obs["uncertainties"]), 4)
        hits[1]["applied"] = True
        clear_resolved_status_notes(obs, gallery)
        self.assertEqual(obs["uncertainties"], [digits+"2", other])

    def test_local_counter_crop_uses_per_row_pitch_but_shield_keeps_bar_scale(self):
        from guanyi.vision.status_counters import _panel
        row = dict(owner="player", index=0, anchor=[200,310], icon_scale=1.2)
        hit = dict(center=[229,326], slot=1, name="测试")
        shield = dict(center=[200,310], field="block", slot=None, name="格挡")
        targets = [(row,hit,{}), (row,shield,{}), (dict(row,icon_scale=1),hit,{}),
                   (dict(row,icon_scale=1),dict(hit,counter_overlap=True),{})]
        _, _, regions = _panel(self.base, self.base.size, targets)
        self.assertEqual(regions["A"]["counter_box"], (231,326,246,338))
        self.assertEqual(regions["B"]["counter_box"], (185,300,207,320))
        self.assertEqual(regions["C"]["counter_box"], (231,326,249,341))
        self.assertEqual(regions["D"]["counter_box"], (222,326,249,341))

    def test_cloud_and_local_share_level_bars_legacy_local_replay_opts_out(self):
        for x in (455, 547, 639):
            self.draw_row(x, 301, [])
        self.base.save(self.path)
        local, cloud = FakeClient(), FakeClient()
        service = VisionService(client=cloud, local_client=local)
        with patch("guanyi.vision.sts2_icons.CACHE", self.path.parent), \
                patch("guanyi.vision.sts2_monsters.CACHE", self.path.parent):
            for backend, opts, expected in (("local", {}, 3), ("local", {"local_review": "anchored"}, 3),
                                             ("local", {"local_review": "adaptive"}, 1), ("cloud", {}, 3)):
                result = service.recognize(self.path, backend=backend, game="sts2", save=False, **opts)
                self.assertTrue(result["ok"], result.get("error"))
                self.assertEqual(len(result["monster_gallery"]["rows"]), expected)
                self.assertEqual(result["request_settings"]["align_rows"], expected == 3)
                self.assertNotIn("enemy_row_pass", result)  # no sprite matches
                if expected == 3:
                    self.assertIn("识别 1，定位 3", result["summary"])
                    self.assertEqual(len(result["observation"]["enemies"]), 1)
        self.assertEqual(len(cloud.messages), 1)

    def draw_shield_fixture(self):
        draw = ImageDraw.Draw(self.base)
        for y in (300, 306):
            for x in (167, 229, 617, 679):
                draw.line((x, y, x+35, y), fill="#a8d5ef")
        draw.text((202, 294), "3/9", fill="#fff6e2", font_size=13)
        self.base.save(self.path)

    def test_shield_panel_keeps_the_same_pixels_in_both_first_reads(self):
        # No icon template is required to see a shield. A second pair of lines without
        # a central label is scenery, not another enemy. No extra cloud call is allowed.
        self.draw_shield_fixture()
        cloud, local = FakeClient(), FakeClient()
        service = VisionService(client=cloud, local_client=local)
        with patch("guanyi.vision.sts2_icons.CACHE", self.path.parent / "empty"):
            for backend in ("cloud", "local"):
                result = service.recognize(self.path, backend=backend, game="sts2", save=False)
                self.assertTrue(result["ok"], result["error"])
                self.assertIn("status", result["attached_crops"])
                self.assertEqual(result["monster_gallery"]["rows"], [])
                if backend == "cloud":
                    self.assertEqual(result["attached_crops"], ["status"])
                    self.assertFalse(any(k.endswith("_pass") for k in result))
        self.assertEqual(len(cloud.messages), 1)

        def images(client):
            return [p["image_url"]["url"] for p in client.messages[0][1]["content"] if p["type"] == "image_url"]

        self.assertEqual(len(images(cloud)), 2)
        self.assertEqual(images(cloud), [images(local)[0], images(local)[-1]])
        self.assertIn("ENERGY", json.dumps(cloud.messages[0]))

    def test_pale_surfaces_do_not_create_extra_bars_or_hide_the_status_owner(self):
        self.draw_row(570, 365, ["power_weak.webp"])
        draw = ImageDraw.Draw(self.base)
        # Bright centre and symmetric sides pass the colour and spacing tests.
        # Even one solid side rules out two distinct strokes around a bar.
        for y, solid in [(245, (0, 1)), (277, (0,)), (309, (1,))]:
            for side, x in enumerate((594, 656)):
                for dy in (0, 6):
                    draw.line((x, y+dy, x+35, y+dy), fill="#a8d5ef")
                if side in solid:
                    draw.rectangle((x, y, x+35, y+6), fill="#a8d5ef")
            draw.text((629, y-6), "3/9", fill="#fff6e2", font_size=13)
        self.base.save(self.path)
        for anchored in (False, True):
            gallery = match_status_icons(prepare_image(self.path), align_rows=True, anchored=anchored)
            self.assertEqual([(r["owner"], r["blue_rim"]) for r in gallery["rows"]], [("enemy", False)])
            obs = valid_observation()
            obs["enemies"][0]["statuses"] = [{"name": "虚弱", "amount": 1}]
            apply_icon_matches(obs, gallery)
            self.assertNotIn("enemy_alignment", gallery)
            status = obs["enemies"][0]["statuses"][0]
            self.assertEqual((status["rule_id"], status["amount"]), ("WEAK", 1))

    def test_blue_rim_requires_two_edges_and_label_and_binds_block_to_the_correct_owner(self):
        self.draw_shield_fixture()
        frame = prepare_image(self.path)
        gallery = match_status_icons(frame, index_file=self.path.parent/"missing", anchored=True)
        self.assertEqual([(r["owner"], r["blue_rim"]) for r in gallery["rows"]], [("player", True)])
        guarded = match_status_icons(frame, index_file=self.path.parent/"missing", align_rows=True)
        self.assertEqual([(r["owner"], r["blue_rim"]) for r in guarded["rows"]], [("player", True)])
        self.assertNotEqual(guarded["method"], gallery["method"])
        obs = valid_observation()
        before = list(obs["player"]["statuses"] or [])
        for text, expected in [('{"A":12}', 12), ('{"A":-3}', None), ('{"A":null}', None)]:
            client = FakeClient(LlmResult(ok=True, text=text))
            report = read_status_counters(frame, obs, gallery, client, time.monotonic()+5, None)
            self.assertEqual(obs["player"]["block"], expected)
            self.assertEqual(obs["player"]["statuses"] or [], before)
            self.assertEqual(report["batches"][0]["regions"]["A"]["field"], "block")
        gallery["rows"][0]["owner"] = "enemy"
        obs["enemies"] = []
        self.assertEqual(read_status_counters(frame, obs, gallery, client, time.monotonic()+5, None)["total"], 0)

    def test_copied_status_row_requires_empty_pixels_matching_neighbor_and_no_tooltip(self):
        gallery = {"method": "sts2-power-template-v3", "rows": [
            {"owner": "enemy", "index": 0, "matches": [], "quiet_slots": [0]},
            {"owner": "enemy", "index": 1, "matches": [{"name": "易伤", "slot": 0, "id": "VULNERABLE"}]}]}
        for status, cleared in [({"name": "易伤", "amount": 2}, True),
                                ({"name": "易伤", "amount": 2, "source": "tooltip"}, False),
                                ({"name": "力量", "amount": 2}, False)]:
            obs = {"scene": "combat", "enemies": [{"statuses": [status]}, {"statuses": []}]}
            apply_icon_matches(obs, gallery)
            self.assertEqual(not obs["enemies"][0]["statuses"], cleared)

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

    def test_subpixel_alignment_recovers_thin_strokes_but_not_a_tie(self):
        from guanyi.vision import sts2_icons as icons

        # A synthetic mark, not a shipped status or a screen-specific name. Each
        # one-unit movement here is a third of a pixel on the matching grid.
        icon = Image.new("RGBA", (114, 114))
        draw = ImageDraw.Draw(icon)
        for inset in (0, 16, 32):
            draw.ellipse((inset, inset, 113-inset, 113-inset), outline="#f1cd3e", width=8)
        variants = icons._build_variants(icon)
        templates = {"mark": ("M", variants), "other": icons._templates(self.path.parent/"empty")["力量"]}
        source = Image.new("RGB", (144, 144), "#302818")
        icon.thumbnail((51, 51), Image.Resampling.LANCZOS)
        source.paste(icon, (47, 47), icon)
        pixels = np.asarray(source.resize((48, 48), Image.Resampling.LANCZOS)).astype(np.int16)
        self.assertIsNone(icons._match(pixels, 24, 24, templates))
        hit = icons._match(pixels, 24, 24, templates, source=source)
        self.assertEqual(hit["id"], "M")
        self.assertGreater(hit["initial_error"], icons.MAX_ERROR)
        self.assertLessEqual(hit["error"], icons.MAX_ERROR)
        self.assertLessEqual(hit["error"], .75 * hit["initial_error"])
        self.assertGreaterEqual(hit["margin"], icons.MIN_MARGIN)
        templates["duplicate"] = ("D", variants)
        self.assertIsNone(icons._match(pixels, 24, 24, templates, source=source))

    def test_resampling_rejects_marginal_improvement_and_both_kinds_of_competitor(self):
        from guanyi.vision import sts2_icons as icons

        source = Image.new("RGB", (128, 128), "#302818")
        for before, after, rival_before, rival_after, gain, expected in [
            (24, 17, 29, 28, 65, (17, 11)),
            (24, 19, 29, 32, 65, None),  # Error reduction below 25%.
            (24, 17, 25, 40, 65, None),  # Original rival still too close.
            (24, 17, 29, 20, 65, None),  # Rival fits the new pixels too.
            (24, 17, 29, 12, 65, None),  # Never swap the winner.
            (24, 17, 29, 28, 10, None),  # Weak contrast on the new pixels.
        ]:
            scores = [(before, 60, "first", "A", "a"), (rival_before, 50, "second", "B", "b")]
            def score(tile, samples):
                return (after, gain) if samples == "a" else (rival_after, 50)
            with self.subTest(scores=scores, after=after, rival_after=rival_after, gain=gain), \
                    patch.object(icons, "_score_template", side_effect=score):
                self.assertEqual(icons._refine_alignment(source, (64, 64), 32, 32, scores), expected)

    def test_background_leader_requires_stronger_runner_up_and_all_rival_checks(self):
        from guanyi.vision import sts2_icons as icons
        source = Image.new("RGB", (128,128), "#302818")
        for bg_gain, contrast, after, third, other, expected in [
            (-6, 60, 10, 32, 25, (10, 11)),
            (0, 60, 10, 32, 25, None),   # First choice also fits the foreground.
            (-6, 20, 10, 32, 25, None),  # Runner lacks contrast.
            (-6, 60, 13, 32, 25, None),  # Error must fall by at least half.
            (-6, 60, 10, 24, 25, None),  # Two plausible identities tied.
            (-6, 60, 10, 32, 15, None),  # Third template fits the shifted pixels too.
        ]:
            scores = [(21, bg_gain, "floor", "X", "bg"), (24, contrast, "fg", "Y", "fg"),
                      (third, 50, "other", "Z", "other")]
            def score(tile, item):
                return {"fg": (after, 55), "bg": (23, -5), "other": (other, 60)}[item]
            with self.subTest(scores=scores, after=after, other=other), \
                    patch.object(icons, "_score_template", side_effect=score):
                self.assertEqual(icons._refine_alignment(source, (64,64), 32, 32, scores, candidate=1), expected)
                self.assertEqual(scores[0][2], "floor")

    def test_wide_red_counter_may_mask_lower_half_but_cannot_break_a_foreground_tie(self):
        from guanyi.vision import sts2_icons as icons
        source = Image.new("RGB", (128, 128), "#302818")
        y, x = np.mgrid[-4:4, -3:3].reshape(2, -1)
        ring = np.array([-7, 7])
        templates = {str(i): (str(i), [(y, x, np.full((len(y), 3), i), np.ones((len(y), 1)), ring, ring)])
                     for i in range(3)}
        for width, rival, accept in [(11, 28, True), (4, 28, False), (11, 14, False)]:
            pixels = np.zeros((64, 64, 3), dtype=np.int16)
            pixels[33:40, 28:28+width, 0] = 180

            def score(tile, samples):
                fg, _, colors, _ = samples[0]
                candidate = int(colors[0, 0, 0])
                if len(fg) == len(y):
                    return [(21, -5), (24, 60), (32, 55)][candidate]
                self.assertEqual(len(fg), 18)
                return [(22, -5), (10, 60), (rival, 55)][candidate]

            with self.subTest(width=width, rival=rival), patch.object(icons, "_score_template", side_effect=score):
                hit = icons._match(pixels, 32, 32, templates, source=source)
                if accept:
                    self.assertEqual(hit["id"], "1")
                    self.assertTrue(hit["counter_overlap"])
                else:
                    self.assertIsNone(hit)

    def test_resampling_skips_ties_weak_contrast_and_native_scale(self):
        from guanyi.vision import sts2_icons as icons

        source = Image.new("RGB", (128, 128), "#302818")
        with patch.object(source, "resize", side_effect=AssertionError("unneeded resampling")):
            for size, gain, second in [((128, 128), 60, 30), ((64, 64), 20, 30), ((64, 64), 60, 24)]:
                scores = [(24, gain, "first", "A", []), (second, 50, "second", "B", [])]
                self.assertIsNone(icons._refine_alignment(source, size, 32, 32, scores))

    def test_shifted_recognized_status_does_not_leave_a_count_on_a_different_icon(self):
        for name, source, expected in [("爪牙", None, None), (None, None, 2), ("爪牙", "tooltip", 2)]:
            obs = valid_observation()
            status = {"name":name, "amount":2, "source":source}
            obs["enemies"][0]["statuses"] = [status]
            row = {"index":0, "owner":"enemy", "matches":[{"slot":1, "name":"爪牙", "id":"MINION"}]}
            apply_icon_matches(obs, {"method":"sts2-power-template-v3", "rows":[row]})
            self.assertEqual(status["amount"], expected)
            self.assertIsNone(obs["enemies"][0]["statuses"][1]["amount"])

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

    def test_generic_and_explicit_cloud_baseline_skip_local_matching(self):
        self.base.save(self.path)
        svc = VisionService(client=FakeClient(), local_client=FakeClient())
        with patch("guanyi.app.vision_service.match_status_icons", side_effect=AssertionError):
            for backend in ("local", "cloud"):
                self.assertTrue(svc.recognize(self.path, backend=backend, game="generic", save=False)["ok"])
            result = svc.recognize(self.path, backend="cloud", game="sts2", cloud_gallery=False, save=False)
            self.assertTrue(result["ok"])
            self.assertNotIn("icon_gallery", result)

    def test_cloud_default_is_status_only_with_bundled_templates(self):
        self.draw_row(160, 295, ["power_pyre.webp"])
        self.base.resize((2560, 1440), Image.Resampling.LANCZOS).save(self.path)
        cloud = FakeClient()
        svc = VisionService(client=cloud, out_dir=self.path.parent / "records")
        # A clean installation has no external gallery cache. Match the bundled icons locally.
        with patch("guanyi.vision.sts2_icons.CACHE", self.path.parent / "empty"):
            result = svc.recognize(self.path, backend="cloud", game="sts2")
            baseline = svc.recognize(self.path, backend="cloud", game="sts2", cloud_gallery=True, save=False)
        self.assertTrue(result["ok"], result["error"])
        self.assertEqual(result["icon_gallery"]["revision"], "bundled")
        self.assertEqual(result["references"], [])
        self.assertEqual(result["request_settings"]["same_frame_crops"], ["status"])
        self.assertEqual(result["attached_crops"], ["status"])
        self.assertEqual(json.loads(Path(result["saved_path"]).read_text(encoding="utf-8"))["attached_crops"], ["status"])
        self.assertEqual(result["observation"]["player"]["statuses"][0]["name"], "薪火之源")
        self.assertIsNone(result["observation"]["player"]["statuses"][0]["amount"])
        self.assertFalse({"counter_pass", "upgrade_pass", "intent_pass"}.intersection(result))
        self.assertEqual(len(cloud.messages), 2)  # one call per frame, including the gallery-only control
        content = cloud.messages[0][1]["content"]
        images = [part["image_url"]["url"] for part in content if part["type"] == "image_url"]
        self.assertEqual(len(images), 2)
        self.assertIn("第1个=薪火之源", content[-1]["text"])
        self.assertIn("状态栏的放大图", content[-3]["text"])
        self.assertEqual(baseline["attached_crops"], [])
        self.assertEqual(cloud.messages[1][1]["content"], content[:-3] + content[-1:])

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

    @staticmethod
    def _digit_tile(text, colour=(255, 255, 255)):
        tile = np.zeros((30, 36, 3), dtype=np.uint8)
        cv2.putText(tile, text, (9, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)
        return Image.fromarray(tile)

    def _counter_fixture(self, amounts):
        # Native 1080p geometry, generic printed text, no gallery cache required.
        frame = Image.new("RGB", (1920, 1080))
        tile = self._digit_tile("2")
        row = {"owner": "player", "index": 0, "anchor": [320, 480], "matches": []}
        for i in range(len(amounts)):
            x = 340 + 48*i
            frame.paste(tile, (x+4, 510))
            row["matches"].append({"slot": i, "applied": True, "center": [x, 510], "name": "测试"})
        frame.save(self.path)
        obs = {"player": {"statuses": [{"amount": a} for a in amounts]}}
        return prepare_image(self.path, keep_source=True), obs, {"rows": [row]}

    def test_clear_digit_only_confirms_initial_value_and_keeps_audit_crops(self):
        frame, obs, gallery = self._counter_fixture([2])
        client = FakeClient(LlmResult(ok=True, text='{"A":5}'))
        report = read_status_counters(frame, obs, gallery, client, time.monotonic()+5, None,
                                      self.path.parent, verify_digits=True)
        self.assertEqual((report["read"], report["pixel_verified"], report["batches"]), (1, 1, []))
        self.assertEqual(client.messages, [])
        check = report["pixel_checks"][0]
        self.assertTrue(Path(check["ocr_image_path"]).is_file())
        self.assertEqual(check["regions"]["A"]["amount"], 2)
        self.assertEqual(obs["player"]["statuses"][0]["amount"], 2)
        read_status_counters(frame, obs, gallery, client, time.monotonic()+5, None, verify_digits=False)
        self.assertEqual(obs["player"]["statuses"][0]["amount"], 5)

    def test_uncertain_digit_preserves_whole_batch_and_row_labels(self):
        frame, obs, gallery = self._counter_fixture([2]*9)
        obs["player"]["statuses"][-1]["amount"] = 1
        client = FakeClient(LlmResult(ok=True, text='{"A":null}'))
        report = read_status_counters(frame, obs, gallery, client, time.monotonic()+5, None, verify_digits=True)
        self.assertEqual((report["read"], report["total"], report["pixel_verified"]), (8, 9, 8))
        self.assertEqual(len(client.messages), 1)
        self.assertEqual(report["batches"][0]["regions"]["A"]["slot"], 8)
        self.assertIsNone(obs["player"]["statuses"][-1]["amount"])
        frame, obs, gallery = self._counter_fixture([2, None])
        client = FakeClient(LlmResult(ok=True, text='{"A":2,"B":-1}'))
        report = read_status_counters(frame, obs, gallery, client, time.monotonic()+5, None, verify_digits=True)
        self.assertEqual(list(report["batches"][0]["regions"]), ["A", "B"])
        self.assertEqual([s["amount"] for s in obs["player"]["statuses"]], [2, -1])

    def test_digit_guard_rejects_ambiguous_or_unsupported_values(self):
        from guanyi.vision.status_counters import _confirms_digit
        for text, colour, amount in [("", 255, 1), ("2", 0, 2), ("-2", 255, 2), ("22", 255, 2),
                                     ("2", 255, -2), ("2", 255, 0), ("2", 255, 12), ("2", 255, True)]:
            with self.subTest(text=text, colour=colour, amount=amount):
                tile = self._digit_tile(text, (255, colour, colour))
                region = {"counter_box": (0, 0, *tile.size), "first_pass_amount": amount}
                self.assertFalse(_confirms_digit(tile, region))

    def test_clipped_tens_digit_requires_both_shapes_and_initial_reading(self):
        from guanyi.vision.status_counters import _confirms_cropped_pair, _digit_templates
        region = dict(field="amount", counter_box=[60, 40, 112, 83], first_pass_amount=10)
        pixels = np.zeros((120, 160), np.uint8)
        for x, n in [(54, 1), (65, 0)]:
            pixels[39:55, x:x+8] = (cv2.resize(_digit_templates()[0, n], (8, 16)) > .36) * 255
        source = Image.fromarray(pixels).convert("RGB")
        self.assertTrue(_confirms_cropped_pair(source, region, 0))
        self.assertIn("verification_box", region)
        for value in (1, 10, None, -1):
            self.assertFalse(_confirms_cropped_pair(source, region, value))
        for change in [dict(first_pass_amount=20), dict(first_pass_amount=0),
                       dict(first_pass_amount=-10), dict(field="block")]:
            self.assertFalse(_confirms_cropped_pair(source, dict(region, **change), 0))
        pixels[:, :63] = 0
        self.assertFalse(_confirms_cropped_pair(Image.fromarray(pixels).convert("RGB"), region, 0))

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

    def test_coarse_tile_scores_equal_full_frame_at_both_edges(self):
        import numpy as np
        from guanyi.vision import sts2_icons as icons

        rng = np.random.default_rng(17)
        pixels = rng.integers(0, 256, (43, 67, 3)).astype(np.float32)
        # Non-uniform lengths must not mix adjacent templates or change summation order.
        def variant(n):
            ys, xs = rng.integers(-10, 10, (2, n))
            rgb = rng.uniform(0, 255, (n, 3)).astype(np.float32)
            alpha = rng.uniform(.65, 1, (n, 1)).astype(np.float32)
            return ys, xs, rgb, alpha, ys, xs

        variants = [variant(n) for n in (21, 45, 16, 139, 60, 33, 17)]
        templates = {str(i): (str(i), [v]) for i, v in enumerate(variants)}
        _, layout, colors, transparency, owners = icons._coarse_index(templates)
        indices, _, slots, shape = layout
        self.assertEqual(indices.size, sum(len(v[0]) for v in variants))
        np.testing.assert_array_equal(owners, range(len(variants)))
        self.assertEqual(shape, (len(variants), 139))
        weights = np.zeros(shape, dtype=np.float32)
        rgb = np.zeros((*shape, 3), dtype=np.float32)
        alpha = np.zeros((*shape, 1), dtype=np.float32)
        for i, (y, x, fg, af, *_) in enumerate(variants):
            weights[i, :len(y)] = 1.0 / (3 * len(y))
            rgb[i, :len(y)], alpha[i, :len(y)] = fg, af
        np.testing.assert_array_equal(slots, np.flatnonzero(weights))
        for cx, cy in ((16, 16), (50, 26)):
            bg = np.median(pixels[cy + icons._OUTER_Y, cx + icons._OUTER_X], axis=0)
            refs = [alpha * np.minimum(255, rgb + boost) + (1 - alpha) * bg for boost in (0, 36)]
            packed = [color + transparency * bg for color in colors]
            for actual, ref in zip(packed, refs, strict=True):
                np.testing.assert_array_equal(actual, ref[weights > 0])
            tiled = icons._coarse_errors(pixels, cx, cy, layout, packed)
            # Reference implementation: gather all alignments in frame coordinates.
            ys, xs = np.zeros((2, *weights.shape), dtype=np.int32)
            for i, (y, x, *_) in enumerate(variants):
                ys[i, :len(y)], xs[i, :len(x)] = y, x
            samples = pixels[cy + icons._COARSE_DY[:, None, None] + ys,
                             cx + icons._COARSE_DX[:, None, None] + xs]
            errors = [(np.abs(samples - ref).sum(axis=3) * weights).sum(axis=2) for ref in refs]
            np.testing.assert_array_equal(tiled, np.min(errors, axis=(0, 1)))

    def test_fine_tile_scores_equal_frame_search_including_shifted_background(self):
        from guanyi.vision import sts2_icons as icons

        rng = np.random.default_rng(47)
        pixels = rng.integers(0, 256, (43, 67, 3)).astype(np.float32)
        # Odd/even ring lengths and extreme offsets exercise the median and tile edges.
        variants = []
        for n in (37, 62, 83):
            y, x = rng.integers(-10, 10, (2, n))
            rgb = rng.integers(0, 256, (n, 3)).astype(np.float32)
            alpha = rng.uniform(.65, 1., (n, 1)).astype(np.float32)
            by, bx = rng.integers(-12, 12, (2, n))
            by[:2], bx[:2] = [-12, 11], [11, -12]
            variants.append((y, x, rgb, alpha, by, bx))
        samples = icons._fine_index(variants)
        dy, dx = np.mgrid[-3:4, -4:5].reshape(2, -1)
        for cx, cy in ((16, 16), (50, 26)):
            best = gain = float("inf")
            for y, x, rgb, alpha, by, bx in variants:
                bg = np.median(pixels[cy + by, cx + bx], axis=0)
                fg = pixels[cy + dy[:, None] + y, cx + dx[:, None] + x]
                for boost in (0, 22, 42):
                    color = alpha * np.minimum(255., rgb + boost)
                    ref = color + (1. - alpha) * bg
                    errors = np.abs(fg - ref).mean(axis=(1, 2))
                    i = errors.argmin()
                    if float(errors[i]) < best + 2.:
                        moved = np.median(pixels[cy + dy[i] + by, cx + dx[i] + bx], axis=0)
                        aligned = color + (1. - alpha) * moved
                        error = float(np.abs(fg[i] - aligned).mean())
                        if error < best:
                            best, gain = error, float(np.abs(aligned - moved).mean()) - error
            tile = pixels[cy-16:cy+17, cx-16:cx+17].reshape(-1, 3)
            self.assertEqual(icons._score_template(tile, samples), (best, gain))
            # A reference with no alpha or ring still uses the same 63 shifts.
            y, x, rgb = variants[0][:3]
            opaque = icons._fine_index([(y, x, rgb)])
            areas = pixels[cy + dy[:, None] + y, cx + dx[:, None] + x]
            error = float(np.abs(areas - rgb).mean(axis=(1, 2)).min())
            self.assertEqual(icons._score_template(tile, opaque), (error, float("inf")))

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
