import json
import base64
import io
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw

from guanyi.ai.llm_client import LlmResult
from guanyi.vision import sts2_monsters as monsters
from guanyi.vision.images import prepare_image
from guanyi.vision.sts2_monsters import (BUNDLED, apply_monster_names, match_monsters, monster_hint,
                                          intent_detail, intent_hint, read_enemy_intents, supports_compact_rows,
                                          supports_inline_edges)
from scripts.sync_sts2_monsters import sync
from test_vision import FakeClient


class MonsterGalleryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.image = Image.new("RGB", (960, 540), "#302818")
        self.bars = {"rows":[{"owner":"enemy", "index":0, "anchor":[590,320]}]}

    def match(self):
        path = self.root/"frame.png"
        self.image.save(path)
        return match_monsters(prepare_image(path), self.bars, self.root/"missing.json")

    def test_clear_missing_name_note_only_for_complete_strong_matches(self):
        note = "敌人名称未显示，无法确定。"
        caution = "敌人名称未显示，无法确定。右侧目标可能被挡住"
        obs = dict(scene="combat", enemies=[dict(name="甲"), dict(name="乙")],
                   uncertainties=[note, caution, "敌人意图不明"])
        rows = [dict(index=i, applied=True, candidate=dict(name=name, coverage=.1, inliers=20))
                for i, name in enumerate(("甲", "乙"))]
        for change in (dict(conflict=True), dict(applied=False), dict(candidate=dict(name="乙"))):
            monsters.clear_resolved_icon_notes(obs, dict(rows=[rows[0], dict(rows[1], **change)]))
            self.assertIn(note, obs["uncertainties"])
        monsters.clear_resolved_icon_notes(obs, dict(rows=rows))
        self.assertEqual(obs["uncertainties"], [caution, "敌人意图不明"])

    def test_distinguishes_each_bundled_sprite(self):
        entries = json.loads((BUNDLED/"references.json").read_text(encoding="utf-8"))
        for entry in (r for r in entries if r.get("kind") != "power"):
            with self.subTest(id=entry["id"]):
                self.image.paste("#302818", (0,0,960,540))
                with Image.open(BUNDLED/entry["file"]) as src:
                    icon = src.convert("RGBA")
                icon = icon.crop(icon.getbbox())
                icon.thumbnail((120,110))
                self.image.paste(icon, (635-icon.width//2,315-icon.height), icon)
                result = self.match()
                self.assertEqual(result["rows"][0]["candidate"]["id"], entry["id"])
                self.assertIn(entry["name"], monster_hint(result))

    def test_empty_or_occluded_body_produces_no_candidate(self):
        self.assertIsNone(self.match()["rows"][0]["candidate"])
        with Image.open(BUNDLED/"exoskeleton.webp") as src:
            icon = src.convert("RGBA")
        icon.thumbnail((120,110))
        self.image.paste(icon,(580,207),icon)
        ImageDraw.Draw(self.image).rectangle((560,155,710,307), fill="#29251d")
        self.assertIsNone(self.match()["rows"][0]["candidate"])

    def test_single_miss_recovers_only_an_uncontested_name_without_changing_model_input(self):
        self.image.save(self.root / "single.png")
        frame = prepare_image(self.root / "single.png")
        index = self.root / "manifest.json"
        index.write_text("{}", encoding="utf-8")
        bar = dict(owner="enemy", index=0, anchor=[600, 330], span=[600, 750])
        hit = dict(id="A", name="甲", coverage=.22, inliers=18,
                   center=[450, 160], top_center=[450, 90])

        def match(image, bars, result, *_):
            entry = dict(bars[0], candidate=None)
            if image.size != self.image.size:
                self.assertEqual(image.size, (640, 360))
                self.assertEqual(entry["anchor"], [400, 220])
                self.assertEqual(entry["span"], [400, 500])
                entry.update(candidate=hit, runner_up_inliers=0)
            result["rows"].append(entry)

        with patch.object(monsters, "_load", return_value=("test", [[]])), \
             patch.object(monsters, "_match_bodies", side_effect=match), \
             patch.object(monsters, "_distinct_sprite", return_value=True):
            result = match_monsters(frame, dict(aligned_rows=True, rows=[bar]), index)
        row = result["rows"][0]
        self.assertEqual((row["anchor"], row["span"]), (bar["anchor"], bar["span"]))
        self.assertIsNone(row["candidate"])
        self.assertEqual(monster_hint(result, keep_slots=True), "")
        self.assertFalse(supports_compact_rows(result))
        self.assertEqual(row["post_candidate"], dict(id="A", name="甲", coverage=.22,
                         inliers=18, identity_only=True, matched_size=[640, 360]))
        obs = dict(scene="combat", enemies=[dict(name=None, hp=16)])
        apply_monster_names(obs, result)
        self.assertEqual(obs["enemies"], [dict(name="甲", hp=16)])
        self.assertTrue(row["applied"])

    def test_single_retry_does_not_resolve_a_tie_or_accept_weak_evidence(self):
        bar = dict(index=0, anchor=[600, 330], span=[600, 750], candidate=None)
        hit = dict(id="A", name="甲", coverage=.22, inliers=18, center=[450, 160])
        with patch.object(monsters, "_match_bodies") as match:
            for fields in (dict(candidate=hit), dict(post_candidate=hit), dict(runner_up_inliers=9)):
                monsters._retry_single_identity(self.image, dict(bar, **fields), [], None, 1)
            match.assert_not_called()
        for changes, runner, distinct in [({}, 8, True), ({}, 0, False), (dict(inliers=9), 0, True),
                                           (dict(coverage=.03), 0, True), (dict(center=[510, 150]), 0, True)]:
            def match(image, bars, result, *_):
                result["rows"].append(dict(candidate=dict(hit, **changes), runner_up_inliers=runner))

            with self.subTest(changes=changes, runner=runner, distinct=distinct), \
                 patch.object(monsters, "_match_bodies", side_effect=match), \
                 patch.object(monsters, "_distinct_sprite", return_value=distinct):
                row = dict(bar)
                monsters._retry_single_identity(self.image, row, [], None, 1)
                self.assertNotIn("post_candidate", row)

    def test_outline_requires_the_center_and_a_pose_that_fits_the_slot(self):
        # Perfect descriptor pairs at distinct positions, independent of gallery art.
        pts = np.float32([(x, y) for x in (10, 35, 65, 90) for y in (10, 50, 90)])
        desc = np.eye(len(pts), 128, dtype=np.float32)
        neighbors = monsters._neighbors(desc, desc)

        def fit(coords, width):
            template = ("shape", "mark", (100, 100), coords, desc)
            return monsters._candidate(template, coords + np.float32([580, 212]), neighbors,
                                       [580, 320], 540, outline_width=width)

        self.assertEqual(fit(pts, 120)["inliers"], 12)
        self.assertIsNone(fit(pts, 90))
        left = pts * np.float32([.5, 1])
        self.assertIsNotNone(fit(left, None))  # Still counts against a rival.
        self.assertIsNone(fit(left, 120))

    def test_batched_neighbors_match_individual_queries_and_do_not_pool_votes(self):
        rng = np.random.default_rng(424)
        observed = rng.random((32, 128), dtype=np.float32)
        # Unequal variants, tied distances, duplicates, and a point near the cutoff.
        observed[:2] = 0
        observed[1, 0] = 1.76
        samples = [observed[[0, 1, 2, 3, 4, 5, 6]], observed[3:15], observed[[3, 3, 4, 5]]]
        samples[0][0, 0] = .76
        batch = monsters._neighbors(np.concatenate(samples), observed)
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        start = 0
        for variant in samples:
            expected = matcher.knnMatch(variant, observed, k=2)
            for i, (first, second) in enumerate(expected, start):
                self.assertEqual(batch[0][i], first.distance)
                self.assertEqual(batch[1][i], first.trainIdx)
                self.assertEqual(batch[2][i], first.distance < .76 * second.distance)
            start += len(variant)
        points = np.float32([(x, y) for x in (10, 35, 65, 90) for y in (10, 50, 90)])
        positions = np.zeros((32, 2), np.float32)
        positions[3:15] = points + np.float32([580, 212])
        middle = ("shape", "mark", (100, 100), points, samples[1])
        hit = monsters._candidate(middle, positions, batch, (580, 320), 540, offset=len(samples[0]))
        self.assertEqual(hit["inliers"], 12)
        last = ("part", "piece", (100, 100), points[:4], samples[2])
        self.assertIsNone(monsters._candidate(last, positions, batch, (580, 320), 540,
                                              offset=len(samples[0]) + len(samples[1])))

    def test_refinement_preserves_rival_votes_and_only_suggests_a_name(self):
        entries = json.loads((BUNDLED / "references.json").read_text(encoding="utf-8"))
        first, rival = [e for e in entries if e.get("kind") != "power"][:2]
        a, b = first["id"], rival["id"]
        row = {"anchor": [590, 320], "roi": [545, 30, 734, 320]}
        hits = [{"id": a, "inliers": 12}, {"id": b, "inliers": 11}]

        def refine(support):
            return monsters._refine_identity(self.root / "missing.json", 0, support, hits,
                                             None, np.eye(8, 128, dtype=np.float32), row, 540)

        with patch.object(monsters, "_outline_features", side_effect=AssertionError("not shortlisted")):
            self.assertIsNone(refine({a: 90, b: 100}))  # No clear lead.
            self.assertIsNone(refine({a: 100, b: 50}))  # A different leader.

        short = {a: 60, b: 150, "other": 120}
        winner = {"id": a, "name": first["name"], "inliers": 18, "coverage": .4,
                  "center": [630, 230], "top_center": [630, 140]}
        with patch.object(monsters, "_candidate", side_effect=[dict(winner, inliers=14), None,
                                                              winner, {"id": b, "inliers": 15},
                                                              winner, None]) as match:
            self.assertIsNone(refine(short))  # Original runner still too close.
            self.assertIsNone(refine(short))  # Stronger runner on the new pixels.
            hit, runner = refine(short)
        self.assertEqual(runner, 11)
        self.assertEqual([call.args[0][0] for call in match.call_args_list], [a, b] * 3)
        self.assertTrue(hit["identity_only"])
        self.assertNotIn("top_center", hit)
        self.assertNotIn("center", hit)
        rows = [{"index": 0, "candidate": hit}, {"index": 1, "candidate": dict(winner, name="other")}]
        self.assertIn(first["name"], monster_hint({"rows": rows}))
        self.assertFalse(supports_inline_edges({"rows": rows}))
        self.assertFalse(supports_compact_rows({"rows": rows}))

    def test_independent_parts_must_agree_on_one_bar_with_strong_mutual_matches(self):
        # Synthetic geometry only. Two separately translated halves of a 100 px sprite.
        points = np.float32([(x, y) for x in (10, 20, 30, 70, 80, 90) for y in (10, 30, 50, 70)])
        features = np.eye(len(points), 128, dtype=np.float32)
        template = ("sprite", "外形", (100, 100), points, features)
        row = {"roi": [440, 30, 700, 320], "anchor": [480, 320], "span": [480, 640]}

        def match(shift, bar=row, descriptors=features):
            seen = points + np.float32([500, 205])
            seen[12:] += shift
            return monsters._articulated_identity(template, seen, descriptors, bar, 540,
                                                   monsters._neighbors(features, descriptors))

        found = match([0, 15])
        self.assertEqual(sorted(found["part_inliers"]), [12, 12])
        self.assertTrue(found["identity_only"])
        self.assertNotIn("center", found)
        self.assertNotIn("top_center", found)
        self.assertIsNone(match([0, 0]))  # A single patch cannot vote twice.
        self.assertIsNone(match([35, 0]))  # Projected centres disagree.
        self.assertIsNone(match([0, 15], dict(row, span=[480, 580])))  # Points on another bar.
        self.assertIsNone(match([0, 15], descriptors=features * .6))  # Only relatively close.
        duplicates = features.copy()
        duplicates[12:] = duplicates[:12]
        self.assertIsNone(match([0, 15], descriptors=duplicates))

    def test_partial_name_rejected_for_shared_art_or_incomplete_gallery(self):
        index = self.root / "index.json"
        index.write_text(json.dumps({"revision": "test", "entries": [{"id": "A"}, {"id": "B"}]}))
        stamp = index.stat().st_mtime_ns
        pairs = np.eye(18, 128, dtype=np.float32)
        first = [("A", "甲", (64, 64), None, pairs)]
        near = [("B", "乙", (64, 64), None, pairs.copy())]
        other = [("B", "乙", (64, 64), None, np.roll(pairs, 40, axis=1))]
        for group, expected in [([first, near], False), ([first], False), ([first, other], True)]:
            with patch.object(monsters, "_load", return_value=("test", group)):
                monsters._distinct_sprite.cache_clear()
                self.assertEqual(monsters._distinct_sprite(index, stamp, "A"), expected)
                self.assertFalse(monsters._distinct_sprite(index, stamp+1, "A"))
                self.assertFalse(monsters._distinct_sprite(index, 0, "A"))
        monsters._distinct_sprite.cache_clear()

    def test_outline_pose_needs_independent_points_and_both_color_and_edges(self):
        # Synthetic geometry, not an enemy-specific template. Even a perfect
        # point fit is not enough if a patch is occluded or belongs to a neighbour.
        sprite = Image.new("RGBA", (120, 120))
        draw = ImageDraw.Draw(sprite)
        draw.ellipse((5, 5, 114, 114), fill=(4, 6, 12, 255))
        draw.rectangle((35, 26, 84, 53), fill=(240, 225, 130, 255))
        draw.polygon([(24, 68), (78, 72), (66, 99)], fill=(233, 43, 19, 255))
        points = np.float32([(21, 43), (94, 31), (33, 85), (93, 82)])
        desc = np.eye(4, 128, dtype=np.float32)
        row = {"roi": [500, 42, 765, 340], "span": [540, 700]}
        seen = points + np.float32([555, 200])
        template = (np.asarray(sprite), points, desc)
        self.image.paste(sprite, (555, 200), sprite)

        def fit(pixels, observed=seen, region=row):
            return monsters._rim_fit(template, observed, desc, region, pixels)

        hit = fit(self.image)
        self.assertTrue(hit["identity_only"])
        self.assertGreater(hit["surface"]["color"], .99)
        self.assertNotIn("top_center", hit)
        self.assertIsNone(fit(self.image, region=dict(row, span=[580, 700])))
        self.assertIsNone(fit(self.image, region=dict(row, roi=[500, 42, 765, 291])))
        double = seen.copy()
        double[-1] = double[0]
        self.assertIsNone(fit(self.image, double))
        for box, fill in [((555, 200, 674, 260), "#302818"), ((590, 226, 639, 253), "#090909"),
                          ((555, 200, 674, 319), "#090909")]:
            altered = self.image.copy()
            ImageDraw.Draw(altered).rectangle(box, fill=fill)
            self.assertIsNone(fit(altered))
        with patch.object(monsters, "_surface_match", return_value=(.99, .95, .45)):
            self.assertIsNone(fit(self.image))

    def test_rim_shortlist_rejects_ambiguous_missing_and_reversed_evidence(self):
        refs = json.loads((BUNDLED / "references.json").read_text(encoding="utf-8"))
        a, b = [e for e in refs if e.get("kind") != "power"][:2]
        folder = self.root / "assets"
        folder.mkdir()
        for entry in (a, b):
            (folder / entry["file"]).write_bytes((BUNDLED / entry["file"]).read_bytes())
        file = self.root / "manifest.json"
        file.write_text(json.dumps({"revision": "sample", "entries": [a, b]}))
        stamp = file.stat().st_mtime_ns
        ids = {a["id"]: 60, b["id"]: 150}
        row = {"roi": [480, 40, 780, 320], "span": [550, 700]}
        gray = np.asarray(self.image.convert("L"))
        sparse = [[(i, i, (40, 80), None, np.eye(10))] for i in ids]
        hit = {"identity_only": True, "surface": {"color": .95, "edges": .95, "outline": .9}}

        def attempt(fits, support=ids, distinct=True, version=stamp):
            with patch.object(monsters, "_rim_fit", side_effect=fits), \
                    patch.object(monsters, "_distinct_sprite", return_value=distinct):
                return monsters._rim_identity(file, version, sparse, support, None, None, row, self.image, gray)

        self.assertEqual(attempt([hit, None])["id"], a["id"])
        self.assertEqual(attempt([None, hit], support={})["id"], b["id"])
        self.assertIsNone(attempt([hit, hit]))
        self.assertIsNone(attempt([None, hit]))
        self.assertIsNone(attempt([hit, None], distinct=False))
        self.assertIsNone(attempt([], version=0))
        self.assertIsNone(attempt([], version=stamp + 1))
        (folder / b["file"]).write_bytes(b"bad checksum")
        self.assertIsNone(attempt([]))

    def test_late_identity_is_post_only_and_warns_about_its_actual_source(self):
        from guanyi.app.vision_service import VisionService
        from test_vision import valid_observation

        path = self.root / "frame.png"
        self.image.save(path)
        reply = valid_observation()
        reply["enemies"][0]["name"] = None
        for evidence, description in [({"surface": {"color": .96, "edges": .9, "outline": .91}}, "轮廓和配色"),
                                      ({"matched_size": [640, 360]}, "同帧缩图")]:
            model = FakeClient(LlmResult(ok=True, text=json.dumps(reply), finish_reason="stop"))
            hit = {"name": "合成外形甲", "identity_only": True, **evidence}
            row = {"index": 0, "candidate": None, "post_candidate": hit}
            with patch("guanyi.app.vision_service.match_monsters", return_value={"rows": [row], "templates": 2}):
                result = VisionService(client=model).recognize(path, game="sts2", backend="cloud", save=False)
            self.assertTrue(result["ok"], result["error"])
            self.assertEqual(len(model.messages), 1)
            self.assertNotIn(hit["name"], json.dumps(model.messages, ensure_ascii=False))
            self.assertEqual(json.loads(result["raw_response"]), reply)
            self.assertEqual(result["observation"]["enemies"][0]["name"], hit["name"])
            self.assertIn(description, result["summary"])
            self.assertNotIn("两处外形匹配", result["summary"])
            self.assertEqual(result["status"], "partial")

    def test_post_candidate_never_primes_a_model_or_overwrites_visible_text(self):
        hit = {"name": "仅局部匹配", "identity_only": True, "part_inliers": [12, 13]}
        first = {"index": 0, "candidate": {"name": "甲"}}
        second = {"index": 1, "candidate": None, "post_candidate": hit}
        before = {"rows": [first, {"index": 1, "candidate": None}]}
        matches = {"rows": [first, second]}
        for keep in (False, True):
            self.assertEqual(monster_hint(matches, keep_slots=keep), monster_hint(before, keep_slots=keep))
        self.assertFalse(supports_compact_rows(matches))
        self.assertFalse(supports_inline_edges(matches))
        for name, tips, index, expected in [(None, [], 1, hit["name"]), ("悬停本名", [], 1, "悬停本名"),
                                             (None, [{"title": "悬停"}], 1, None), (None, [], 2, None)]:
            row = dict(second, index=index)
            enemy = {"name": name, "intent": "攻击", "intent_damage": 8, "intent_hits": 2}
            obs = {"scene": "combat", "enemies": [{"name": "甲"}, enemy], "tooltips": tips}
            apply_monster_names(obs, {"rows": [first.copy(), row]})
            self.assertEqual(enemy, {"name": expected, "intent": "攻击", "intent_damage": 8, "intent_hits": 2})
            self.assertEqual(bool(row.get("applied")), expected == hit["name"])
            self.assertEqual(bool(row.get("conflict")), name == "悬停本名")

    def test_post_candidate_is_auditable_without_sending_it_or_rewriting_raw_answer(self):
        from guanyi.app.vision_service import VisionService
        from test_vision import valid_observation

        path = self.root / "test.png"
        self.image.save(path)
        reply = valid_observation()
        reply["enemies"][0]["name"] = None
        model = FakeClient(LlmResult(ok=True, text=json.dumps(reply), finish_reason="stop"))
        hit = {"name": "局部外形名", "identity_only": True, "part_inliers": [12, 13]}
        row = {"index": 0, "candidate": None, "post_candidate": hit}
        with patch("guanyi.app.vision_service.match_monsters", return_value={"rows": [row], "templates": 2}):
            rec = VisionService(client=model).recognize(path, game="sts2", backend="cloud", save=False)
        self.assertTrue(rec["ok"], rec["error"])
        self.assertEqual(len(model.messages), 1)
        self.assertNotIn(hit["name"], json.dumps(model.messages, ensure_ascii=False))
        self.assertEqual(json.loads(rec["raw_response"]), reply)
        self.assertEqual(rec["observation"]["enemies"][0]["name"], hit["name"])
        self.assertEqual(rec["monster_gallery"]["rows"][0]["post_candidate"], hit)
        self.assertEqual(rec["status"], "partial")
        self.assertTrue(any("敌人1" in w and hit["name"] in w for w in rec["warnings"]))

    def test_missing_outline_rival_cannot_promote_a_candidate(self):
        entries = json.loads((BUNDLED / "references.json").read_text(encoding="utf-8"))
        first, rival = [e for e in entries if e.get("kind") != "power"][:2]
        directory = self.root / "assets"
        directory.mkdir()
        for e in (first, rival):
            (directory / e["file"]).write_bytes((BUNDLED / e["file"]).read_bytes())
        index = self.root / "manifest.json"
        index.write_text(json.dumps({"entries": [first, rival], "revision": "test"}), encoding="utf-8")
        stamp = index.stat().st_mtime_ns
        self.assertEqual(len(monsters._load(index, stamp)[1]), 2)
        (directory / rival["file"]).write_bytes(b"corrupt")
        with patch.object(monsters, "_candidate", side_effect=AssertionError("incomplete shortlist")):
            self.assertIsNone(monsters._refine_identity(index, stamp, {first["id"]: 10, rival["id"]: 40},
                                                       [], None, None, {}, 540))

    def test_conflict_and_ambiguous_slots_preserve_observed_name(self):
        result = {"rows":[{"candidate":{"id":"EXOSKELETON","name":"外骨骼虫"}}]}
        enemy = {"name":"可见敌名","hp":24}
        obs = {"scene":"combat","enemies":[enemy]}
        apply_monster_names(obs, result)
        self.assertTrue(result["rows"][0]["conflict"])
        self.assertEqual(enemy, {"name":"可见敌名","hp":24})
        enemy["name"] = None
        obs["enemies"].append({"name":None})
        apply_monster_names(obs, result)
        self.assertEqual(result["alignment"], "ambiguous")
        self.assertIsNone(enemy["name"])

    def test_small_sprite_patch_can_hint_name_but_keeps_multiline_rows(self):
        rows = [{"index": 0, "candidate": {"name": "甲", "coverage": .2, "inliers": 20}},
                {"index": 1, "candidate": {"name": "乙", "coverage": .007, "inliers": 12}}]
        matches = {"rows": rows}
        self.assertFalse(supports_compact_rows(matches))
        self.assertIn("敌人2：乙", monster_hint(matches, keep_slots=True))
        rows[1]["candidate"]["coverage"] = .025
        self.assertTrue(supports_compact_rows(matches))
        rows[1]["candidate"]["inliers"] = 11
        self.assertFalse(supports_compact_rows(matches))
        rows[1]["candidate"]["inliers"] = 12
        del rows[1]["candidate"]["coverage"]
        self.assertFalse(supports_compact_rows(matches))

    def test_missing_identity_preserves_slot_not_hidden_attributes(self):
        rows = [{"index": 0, "candidate": None},
                {"index": 1, "candidate": {"name": "外骨骼虫", "hp": 1234}}]
        hint = monster_hint({"rows": rows}, keep_slots=True)
        self.assertIn("敌人1：名称未知，填null\n敌人2：外骨骼虫", hint)
        self.assertNotIn("1234", hint)
        self.assertNotIn("敌人1", monster_hint({"rows": rows}))
        self.assertFalse(monster_hint({"rows": rows[:1]}, keep_slots=True))

    def test_inline_edges_allow_repeats_but_require_two_strong_candidates(self):
        hit = {"name": "同名", "coverage": .025, "inliers": 12}
        rows = [{"candidate": hit}, {"candidate": hit.copy()}]
        self.assertTrue(supports_inline_edges({"rows": rows}))
        self.assertFalse(supports_compact_rows({"rows": rows}))
        self.assertFalse(supports_inline_edges({"rows": rows[:1]}))
        for weak in (None, {}, dict(hit, name=""), dict(hit, coverage=.024), dict(hit, inliers=11)):
            self.assertFalse(supports_inline_edges({"rows": [*rows, {"candidate": weak}]}))

    def test_card_intent_uses_only_its_own_count_in_the_existing_batch(self):
        from guanyi.ai.vision_grammar import vision_output_format
        draw = ImageDraw.Draw(self.image)
        draw.rounded_rectangle((75, 43, 102, 80), radius=4, fill=(139, 94, 205))
        draw.text((62, 67), "2", fill="white", font_size=18)
        draw.line((278, 40, 310, 70), fill="red", width=7)
        draw.text((269, 67), "8", fill="white", font_size=18)
        path = self.root / "cards.png"
        self.image.save(path)
        rows = [dict(index=i, intent_source_box=(i*200, 0, i*200+200, 142)) for i in range(2)]
        for icons, text, expected in [(["status_card"], "2", "添加状态牌×2"),
                                      (["status_card"], "2×3", "添加状态牌"),
                                      (["status_card"], None, "添加状态牌"),
                                      (["attack"], "2", None), (["attack", "status_card"], "8", None),
                                      ([], None, None)]:
            with self.subTest(icons=icons, raw=text):
                enemies = [dict(intent="攻击", intent_damage=9, intent_hits=1) for _ in rows]
                payload = {"E1": {"icons": icons, "raw_text": text},
                           "E2": {"icons": ["attack", "buff"], "raw_text": "8"}}
                client = FakeClient(LlmResult(ok=True, text=json.dumps(payload)))
                r = read_enemy_intents(prepare_image(path), {"scene":"combat", "enemies":enemies},
                                       {"rows":rows}, client, time.monotonic()+5, None, check_escape=True)
                self.assertEqual(len(client.messages), 1)
                self.assertIn("grammar", vision_output_format(client.options[0]["response_format"]))
                self.assertIn("重点看E1：", client.messages[0][0]["content"][-1]["text"])
                self.assertTrue(r["items"]["E1"]["card_count_candidate"])
                self.assertNotIn("card_count_candidate", r["items"]["E2"])
                self.assertEqual(r["items"]["E1"]["resolved"], [expected, None, None])
                self.assertEqual(r["items"]["E2"]["resolved"], ["攻击+增益", 8, 1])
        enemy = dict(intent="攻击", intent_damage=9, intent_hits=1)
        r = read_enemy_intents(prepare_image(path), {"scene":"combat", "enemies":[enemy]},
                               {"rows":rows[:1]}, client, time.monotonic()-1, None, check_escape=True)
        self.assertEqual(r["error"], "timeout")
        self.assertEqual(r["items"]["E1"]["resolved"], [None]*3)

    def test_intent_hints_group_shapes_without_copying_values_or_closing_gaps(self):
        draw = ImageDraw.Draw(self.image)
        for x, digits in [(0, "17"), (200, ""), (400, "8"), (600, "5")]:
            draw.rounded_rectangle((x+75, 43, x+102, 80), radius=4, fill=(139, 94, 205))
            draw.text((x+53, 67), digits, fill="white", font_size=18)
        # A second, red symbol makes ownership of the last white number uncertain.
        draw.line((728, 41, 751, 70), fill="red", width=7)
        path = self.root / "cards.png"
        self.image.save(path)
        frame = prepare_image(path, keep_source=True)
        rows = [{"index": 0}] + [dict(index=i+1, intent_source_box=(i*200, 0, i*200+200, 142))
                                 for i in range(4)]
        self.assertEqual(intent_hint(frame, {"rows": rows, "alignment": "ambiguous"}), "")
        hint = intent_hint(frame, {"rows": rows})
        self.assertIn("敌人2、4：", hint)
        self.assertEqual(hint.count("添加状态牌×N"), 1)
        self.assertNotIn("17", hint)
        self.assertEqual([r.get("intent_hint") for r in rows], [None, "card_count", None, "card_count", None])

    def test_mixed_card_hint_needs_its_own_lower_left_glyph_not_the_attack_number(self):
        for x, y, expected in [(93, 74, True), (35, 74, False), (93, 23, False), (132, 74, False)]:
            with self.subTest(x=x, y=y):
                crop = Image.new("RGB", (210, 142), "#221c14")
                draw = ImageDraw.Draw(crop)
                draw.line((48, 46, 71, 70), fill="red", width=6)
                draw.rounded_rectangle((100, 46, 129, 84), radius=4, fill=(139, 94, 205))
                draw.text((x, y), "2", fill="white", font_size=16)
                red, white, _, _ = monsters._analyze_intent_crop(crop, check_arrows=True)
                self.assertTrue(red)
                self.assertFalse(monsters._possible_card_count(crop, red, white))
                self.assertEqual(monsters._possible_card_count(crop, red, white, allow_mixed=True), expected)

    def test_intent_hint_needs_a_loop_not_just_red_or_a_partial_arc(self):
        draw = ImageDraw.Draw(self.image)
        for x in (0, 200, 400):
            draw.ellipse((x+70, 42, x+95, 68), outline="red", width=7)
            draw.rectangle((x+84, 56, x+106, 65), fill="red")
        draw.text((255, 65), "9", fill="white", font_size=20)
        draw.rectangle((468, 41, 498, 53), fill="black")
        draw.rectangle((670, 42, 705, 74), fill="red")
        path = self.root / "red-shapes.png"
        self.image.save(path)
        frame = prepare_image(path)
        rows = [dict(index=i, intent_source_box=(i*200, 0, i*200+200, 142)) for i in range(4)]
        self.assertEqual(intent_hint(frame, {"rows": rows[1:]}), "")
        self.assertIn("敌人1：若是无白字", intent_hint(frame, {"rows": rows}))
        self.assertEqual([r.get("intent_hint") for r in rows], ["loop", None, None, None])

    def test_side_clipped_symbol_extends_only_within_its_enemy_column(self):
        path = self.root/"clipped.png"
        # A centred sprite yields the nominal box (581, 146, 684, 219).
        for x, extra, bounds in [(581, False, (560, 684)), (683, False, (581, 700)),
                                 (581, True, (581, 684)), (609, False, (581, 684))]:
            with self.subTest(x=x, extra=extra):
                image = self.image.copy()
                draw = ImageDraw.Draw(image)
                draw.rectangle((x-7, 162, x+7, 178), fill="cyan")
                if extra:
                    draw.rectangle((636, 162, 649, 178), fill="red")
                # The body enters the bottom of the crop.
                draw.rectangle((622, 204, 690, 268), fill="cyan")
                image.save(path)
                frame = prepare_image(path)
                row = dict(index=0, candidate={"top_center": [630, 200]}, roi=[560, 100, 700, 350])
                matches = dict(rows=[row], aligned_rows=True)
                intent_detail(frame, matches)
                left, top, right, bottom = row["intent_source_box"]
                self.assertEqual((left, right), bounds)
                self.assertEqual((top, bottom), (146, 219))
                self.assertEqual(monsters._ensure_intent_boxes(frame, matches)[0]["intent_source_box"],
                                 (left, top, right, bottom))

    def test_near_edge_intent_needs_adjacent_bright_digits_to_expand_left(self):
        path = self.root/"near-edge.png"
        for shade, start in [(255, 560), (175, 581), (0, 581)]:
            with self.subTest(shade=shade):
                image = self.image.copy()
                draw = ImageDraw.Draw(image)
                draw.rectangle((589, 162, 602, 178), fill="cyan")
                draw.rectangle((568, 174, 573, 185), fill=(shade, shade, shade))
                image.save(path)
                row = dict(index=0, candidate={"top_center": [630, 200]}, roi=[560, 100, 700, 350])
                intent_detail(prepare_image(path), dict(rows=[row], aligned_rows=True))
                self.assertEqual(row["intent_source_box"], (start, 146, 684, 219))

    def test_intent_strip_uses_native_pixels_and_keeps_unmatched_enemy_index_gap(self):
        path = self.root/"large.png"
        image = self.image.resize((2560,1440))
        ImageDraw.Draw(image).rectangle((1780,430,1830,480), fill="cyan")
        image.save(path)
        frame = prepare_image(path, keep_source=True)
        self.assertEqual(frame.size, (1920,1080))
        rows = [{"index":0,"candidate":None},
                {"index":1,"candidate":{"top_center":[1350,400]}, "roi":[1220,160,1510,730]}]
        parts = intent_detail(frame, {"rows":rows})
        self.assertNotIn("intent_source_box",rows[0])
        l,t,r,b = rows[1]["intent_source_box"]
        self.assertTrue(l < 1780 < 1830 < r and t < 430 < 480 < b)
        with Image.open(io.BytesIO(base64.b64decode(parts[1]["image_url"]["url"].split(",")[1]))) as panel:
            self.assertIn((0,255,255),panel.getdata())
        self.assertEqual(intent_detail(frame, {"rows":rows[:1]}), [])

    def test_sync_excludes_duplicate_bytes_and_placeholder(self):
        folder = self.root/"assets"
        folder.mkdir()
        names = ("first", "second", "monster_placeholder")
        for name in names:
            (folder/(name+".webp")).write_bytes((BUNDLED/"exoskeleton.webp").read_bytes())
        rows = [{"id":n,"name":n,"image_url":"/static/images/monsters/"+n+".webp"} for n in names]
        rows.append({"id":"missing","name":"missing","image_url":None})
        with patch("scripts.sync_sts2_monsters.fetch", side_effect=AssertionError):
            manifest = sync(rows,"test-snapshot",self.root)
        self.assertEqual([r["status"] for r in manifest["entries"]],
                         ["ambiguous_image"]*3 + ["no_image"])

    def _check_icon(self, kind, initial, *, adaptive=True, **row_options):
        # Synthetic geometry only. A real second call would overwrite the intent with 防守.
        icon = Image.new("RGB", (200, 142))
        draw = ImageDraw.Draw(icon)
        if kind in ("up", "compound"):
            draw.polygon([(90, 40), (108, 58), (98, 58), (98, 76), (82, 76), (82, 58), (72, 58)],
                         fill=(65, 175, 215))
            if kind == "compound":
                draw.rectangle((120, 45, 134, 72), fill="orange")
        elif kind in ("loop", "digits", "arc"):
            draw.ellipse((70, 42, 95, 68), outline="red", width=7)
            draw.rectangle((84, 56, 106, 65), fill="red")
            if kind == "digits":
                draw.text((55, 65), "6", fill="white", font_size=20)
            if kind == "arc":
                draw.rectangle((68, 41, 98, 53), fill="black")
        self.image.paste(icon, (0, 0))
        path = self.root / "intent.png"
        self.image.save(path)
        frame = prepare_image(path, keep_source=True)
        obs = {"scene": "combat", "enemies": [{"intent": initial, "intent_damage": None, "intent_hits": None}]}
        row = {"index": 0, "intent_source_box": (0, 0, 200, 142), "applied": True, **row_options}
        client = FakeClient(LlmResult(ok=True, text='{"E1":{"icons":["defend"],"raw_text":null}}'))
        report = read_enemy_intents(frame, obs, {"rows": [row]}, client, time.monotonic()+5, None,
                                    self.root, verify_icon=adaptive)
        self.assertTrue(Path(report["image_path"]).is_file())
        return report, len(client.messages), obs["enemies"][0]["intent"]

    def test_adaptive_review_only_confirms_clear_single_icon(self):
        for kind, intent in [("up", "增益"), ("loop", "逃跑")]:
            with self.subTest(kind=kind):
                report, calls, resolved = self._check_icon(kind, intent)
                self.assertEqual((calls, resolved, report.get("pixel_verified")), (0, intent, 1))
                self.assertNotIn("usage", report)
                self.assertEqual(report["items"]["E1"]["resolved"], [intent, None, None])
                self.assertEqual(self._check_icon(kind, intent, adaptive=False)[1:], (1, "防守"))

    def test_uncertain_compound_or_conflicting_icon_still_calls_model(self):
        for kind, initial, options in [
            ("blank", "增益", {}), ("compound", "增益", {}), ("up", "攻击", {}), ("up", None, {}),
            ("up", "增益", {"applied": False}), ("loop", "逃跑", {"conflict": True}),
            ("loop", "逃跑", {"intent_locator": "vivid_fallback"}), ("arc", "逃跑", {}),
            ("loop", "攻击", {}), ("digits", "逃跑", {}),
        ]:
            with self.subTest(kind=kind, initial=initial, options=options):
                self.assertEqual(self._check_icon(kind, initial, **options)[1:], (1, "防守"))

    def _escape_conflict(self, verdict, *, guarded=True, initial="逃跑", timeout=False):
        # Identical red shapes; only the second row has separate white text.
        draw = ImageDraw.Draw(self.image)
        for x in (0, 200):
            draw.line([(x+80, 35), (x+89, 49), (x+95, 47), (x+113, 74)], fill="red", width=7)
        draw.text((270, 62), "12", fill="white", font_size=19)
        path = self.root / "conflict.png"
        self.image.save(path)
        enemies = [dict(intent=t, intent_damage=None, intent_hits=None) for t in ("逃跑", initial)]
        rows = [dict(index=i, intent_source_box=(i*200, 0, i*200+200, 142)) for i in range(2)]
        answer = {"E1": {"icons": ["escape"], "raw_text": None}, "E2": verdict}
        client = FakeClient(LlmResult(ok=True, text=json.dumps(answer)))
        report = read_enemy_intents(prepare_image(path), {"scene": "combat", "enemies": enemies},
                                    {"rows": rows}, client, time.monotonic() + (-1 if timeout else 5),
                                    None, verify_icon=True, check_escape=guarded)
        self.assertEqual(enemies[0]["intent"], "逃跑")
        self.assertNotIn("escape_conflict", report["items"]["E1"])
        self.assertEqual(len(client.messages), 0 if timeout else 1)
        if not timeout:
            hint = client.messages[0][0]["content"][-1]["text"]
            self.assertEqual("特别核对 E2" in hint, guarded and initial == "逃跑")
            self.assertNotIn("特别核对 E1", hint)
        row = report["items"]["E2"]
        self.assertEqual(row["resolved"], [enemies[1][k] for k in ("intent", "intent_damage", "intent_hits")])
        return row

    def test_arrow_check_uses_relative_colour_only_for_a_corresponding_description(self):
        for colour, matches in [((69, 144, 173), True), ((40, 170, 110), False), ((30, 90, 200), False)]:
            with self.subTest(colour=colour):
                image = Image.new("RGB", (200, 142))
                ImageDraw.Draw(image).polygon([(90, 40), (108, 58), (98, 58), (98, 76),
                                               (82, 76), (82, 58), (72, 58)], fill=colour)
                self.assertEqual(monsters._single_icon_shape(image, "up_arrow", above_sprite=True), matches)
                self.assertFalse(monsters._single_icon_shape(image, "up_arrow"))  # Local skip threshold unchanged.
                self.assertFalse(monsters._single_icon_shape(image, "down_arrow", above_sprite=True))
                self.assertFalse(monsters._single_icon_shape(image.crop((0, 40, 200, 142)), "up_arrow", above_sprite=True))

    def test_first_pass_requires_an_isolated_matching_arrow_without_numbers(self):
        draw = ImageDraw.Draw(self.image)
        for x in (0, 200, 400, 600):
            draw.polygon([(x+85, 42), (x+107, 42), (x+107, 63), (x+115, 63),
                          (x+115, 69), (x+96, 85), (x+77, 69), (x+77, 63), (x+85, 63)],
                         outline="red", width=2)
        draw.rectangle((221, 45, 245, 70), fill="orange")
        draw.text((455, 70), "8", fill="white", font_size=18)
        draw.rectangle((672, 40, 725, 88), fill="red")  # Right colour, wrong shape.
        path = self.root / "arrow.png"
        self.image.save(path)
        frame = prepare_image(path, keep_source=True)
        rows = [dict(index=i, applied=True, intent_source_box=(i*200, 0, i*200+200, 142)) for i in range(4)]
        matches = {"rows": rows}
        intent_hint(frame, matches)
        self.assertEqual([r.get("intent_hint") for r in rows], ["down_arrow"] * 3 + [None])
        rows[-1]["intent_hint"] = "down_arrow"  # A false candidate alone cannot change a field.
        enemies = [dict(intent="红色向下箭头", intent_damage=None, intent_hits=None) for _ in rows]
        obs = {"scene": "combat", "enemies": enemies}
        changes = monsters.check_first_pass_intents(frame, obs, matches)
        self.assertEqual([x["field"] for x in changes], ["enemies[0].intent"])
        self.assertEqual([e["intent"] for e in enemies], ["减益"] + ["红色向下箭头"] * 3)

    def test_buff_attack_conflict_needs_independent_arrow_note_and_clean_overhead_pixels(self):
        note = "敌人头顶蓝色向上箭头意图的具体效果未显示"
        for extra, text, notes, count, correct in (
                ("", "攻击", [note], 1, True), ("", "攻击", [], 1, False),
                ("", "攻击+增益", [note], 1, False), ("", "攻击", [note], 2, False),
                ("sword", "攻击", [note], 1, False), ("number", "攻击", [note], 1, False),
                ("square", "攻击", [note], 1, False), ("weak", "攻击", [note], 1, False)):
            with self.subTest(extra=extra, text=text, notes=notes, hits=count):
                image = Image.new("RGB", (200, 142), (21, 37, 11))
                draw = ImageDraw.Draw(image)
                draw.rectangle((142, 0, 148, 6), fill="green")
                draw.rectangle((4, 102, 152, 139), fill="plum")
                if extra == "square":
                    draw.rectangle((72, 40, 108, 76), fill=(72, 154, 196))
                else:
                    draw.polygon([(90, 40), (108, 58), (98, 58), (98, 76), (82, 76),
                                  (82, 58), (72, 58)], fill=(72, 154, 196))
                if extra == "sword":
                    draw.line((22, 32, 50, 65), fill="red", width=5)
                if extra == "number":
                    draw.text((34, 60), "7", fill="white", font_size=18)
                row = dict(index=0, applied=True, intent_source_box=(0, 0, 200, 142),
                           candidate=dict(name="测试", coverage=.25, inliers=1 if extra=="weak" else 32))
                enemy = dict(intent=text, intent_damage=7, intent_hits=count,
                             statuses=[dict(name="力量", amount=7)])
                obs = dict(scene="combat", enemies=[enemy], uncertainties=notes)
                frame = SimpleNamespace(native_image=image.copy)
                edits = monsters.check_first_pass_intents(frame, obs, {"rows":[row]})
                self.assertEqual(len(edits), 3 if correct else 0)
                self.assertEqual((enemy["intent"],enemy["intent_damage"],enemy["intent_hits"]),
                                 ("增益",None,None) if correct else (text,7,count))
                self.assertEqual(enemy["statuses"][0]["amount"], 7)

    def test_first_pass_preserves_existing_labels_numbers_and_uncertain_locations(self):
        row = dict(index=0, applied=True, intent_source_box=(0, 0, 200, 142), intent_hint="down_arrow")
        for text, extra, location, tips in [
            ("红色向下箭头，减益", {}, {}, []), ("攻击+红色向下箭头", {}, {}, []), (None, {}, {}, []),
            ("红色向下箭头", {"intent_hits": 1}, {}, []), ("红色向下箭头", {"intent_damage": 0}, {}, []),
            ("红色向下箭头", {}, {"applied": False}, []), ("红色向下箭头", {}, {"conflict": True}, []),
            ("红色向下箭头", {}, {"intent_locator": "vivid_fallback"}, []),
            ("红色向下箭头", {}, {"candidate": {"identity_only": True}}, []),
            ("红色向下箭头", {}, {"index": 1}, []), ("红色向下箭头", {}, {}, [{"title": "攻势"}]),
        ]:
            with self.subTest(text=text, extra=extra, location=location, tips=tips):
                enemy = dict(intent=text, **extra)
                obs = {"scene": "combat", "enemies": [enemy], "tooltips": tips}
                # No frame needed: reject ambiguous evidence before decoding pixels.
                self.assertEqual(monsters.check_first_pass_intents(None, obs, {"rows": [{**row, **location}]}), [])
                self.assertEqual(enemy, dict(intent=text, **extra))

    def test_first_pass_shape_conflicts_only_warn_on_the_correct_row(self):
        for hint, text, warn in [("loop", "添加状态牌", True), ("loop", "逃跑", False),
                                 ("card_count", "卡牌减益", True), ("card_count", "添加状态牌×2", False),
                                 ("down_arrow", "逃跑", True), ("down_arrow", "减益", False)]:
            with self.subTest(hint=hint, text=text):
                rows = [dict(index=0), dict(index=1, intent_source_box=(0, 0, 200, 142), intent_hint=hint)]
                enemies = [dict(intent="攻击"), dict(intent=text)]
                obs = {"scene": "combat", "enemies": enemies}
                for matches in ({"rows": rows, "alignment": "ambiguous"}, {"rows": rows[:1]}, {"rows": rows}):
                    self.assertEqual(monsters.check_first_pass_intents(None, obs, matches), [])
                    self.assertNotIn("intent_warning", rows[0])
                    self.assertEqual("intent_warning" in rows[1], warn and matches == {"rows": rows})
                    self.assertEqual(enemies[1], dict(intent=text))

    def test_red_down_arrow_ignores_white_sprite_but_not_an_adjacent_numbered_sword(self):
        draw = ImageDraw.Draw(self.image)
        for x in (0, 200):
            draw.polygon([(x+85, 42), (x+107, 42), (x+107, 63), (x+115, 63),
                          (x+115, 69), (x+96, 85), (x+77, 69), (x+77, 63), (x+85, 63)],
                         outline="red", width=2)
        draw.line((59, 76, 69, 82, 68, 95), fill="white", width=6)
        draw.line((235, 47, 265, 77), fill="red", width=6)
        draw.text((226, 70), "8", fill="white", font_size=18)
        path = self.root / "down.png"
        self.image.save(path)
        rows = [dict(index=i, intent_source_box=(i*200, 0, i*200+200, 142)) for i in range(2)]
        hint = intent_hint(prepare_image(path), {"rows": rows})
        self.assertIn("敌人1：若是红色直向下箭头", hint)
        self.assertNotIn("敌人2", hint)  # Compound attack: the sword owns its own number.
        for verdict, expected in [("debuff", "减益"), ("attack", None), ("escape", None)]:
            enemies = [dict(intent="逃跑", intent_damage=None, intent_hits=None) for _ in rows]
            answer = {"E1":{"icons":[verdict], "raw_text":"1"},
                      "E2":{"icons":["attack", "debuff"], "raw_text":"8"}}
            client = FakeClient(LlmResult(ok=True, text=json.dumps(answer)))
            r = read_enemy_intents(prepare_image(path), {"scene":"combat", "enemies":enemies},
                                   {"rows":rows}, client, time.monotonic()+5, None, check_escape=True)
            self.assertTrue(r["items"]["E1"]["down_arrow_candidate"])
            self.assertEqual(r["items"]["E1"]["white_digit_pixels"], 0)
            self.assertEqual(r["items"]["E1"]["resolved"], [expected, None, None])
            self.assertEqual(r["items"]["E2"]["resolved"], ["攻击+减益", 8, 1])
            self.assertIn("核对E2：红剑", client.messages[0][0]["content"][-1]["text"])
            self.assertEqual(len(client.messages), 1)

    def test_anchored_digitless_red_shape_is_not_evidence_of_escape(self):
        draw = ImageDraw.Draw(self.image)
        draw.rectangle((69, 50, 98, 78), fill="red")
        path = self.root / "red.png"
        self.image.save(path)
        for icons, expected in [(["attack"], None), (["debuff"], "减益"), (["escape"], "逃跑")]:
            enemy = dict(intent="攻击", intent_damage=3, intent_hits=2)
            answer = {"E1": {"icons": icons, "raw_text": None}}
            client = FakeClient(LlmResult(ok=True, text=json.dumps(answer)))
            rows = [{"index": 0, "intent_source_box": (0, 0, 190, 142)}]
            read_enemy_intents(prepare_image(path), {"scene": "combat", "enemies": [enemy]},
                               {"rows": rows, "anchored": True}, client, time.monotonic()+4, None,
                               verify_icon=True, check_escape=True)
            self.assertEqual(enemy, dict(intent=expected, intent_damage=None, intent_hits=None))

    def test_white_text_conflict_focuses_only_the_disputed_row_and_reads_actual_digits(self):
        for icons, text, expected in [(["attack"], "12", ["攻击", 12, 1]),
                                      (["attack", "card_debuff"], "2×6", ["攻击+卡牌减益", 2, 6])]:
            row = self._escape_conflict({"icons": icons, "raw_text": text})
            self.assertTrue(row["escape_conflict"])
            self.assertEqual(row["first_pass"], ["逃跑", None, None])
            self.assertEqual(row["resolved"], expected)

    def test_conflicting_escape_is_unknown_without_a_valid_reread(self):
        escape = {"icons": ["escape"], "raw_text": None}
        self.assertEqual(self._escape_conflict(escape, guarded=False)["resolved"][0], "逃跑")
        self.assertEqual(self._escape_conflict(escape, timeout=True)["resolved"], [None]*3)
        self.assertEqual(self._escape_conflict(escape, initial="攻击")["resolved"], [None]*3)
        for verdict in [escape, {"icons": ["attack"], "raw_text": None},
                        {"icons": ["attack"], "raw_text": "5×0"}, {"icons": [], "raw_text": "12"}]:
            with self.subTest(verdict=verdict):
                row = self._escape_conflict(verdict)
                self.assertEqual(row["pixel_guard"], "unresolved_escape_with_digits")
                self.assertEqual(row["resolved"], [None]*3)

    def test_conflict_review_cancellation_discards_even_a_valid_late_read(self):
        draw = ImageDraw.Draw(self.image)
        draw.line([(80, 35), (90, 52), (112, 74)], fill="red", width=7)
        draw.text((70, 62), "12", fill="white", font_size=19)
        path = self.root / "cancel.png"
        self.image.save(path)
        enemy = dict(intent="逃跑", intent_damage=None, intent_hits=None)
        cancel = threading.Event()

        def late_response(*args, **kwargs):
            cancel.set()
            return LlmResult(ok=True, text='{"E1":{"icons":["attack"],"raw_text":"12"}}')

        client = FakeClient()
        client.chat = late_response
        result = read_enemy_intents(prepare_image(path), {"scene": "combat", "enemies": [enemy]},
                                    {"rows": [{"index": 0, "intent_source_box": (0, 0, 200, 142)}]},
                                    client, time.monotonic()+5, cancel, check_escape=True)
        self.assertTrue(result["items"]["E1"]["escape_conflict"])
        self.assertEqual((result["error"], result["updated"], enemy["intent"]), ("cancelled", 0, "逃跑"))

    def test_read_enemy_intents_resolves_null_buff_and_standardizes_attack(self):
        import time
        from types import SimpleNamespace
        from guanyi.vision.sts2_monsters import read_enemy_intents

        path = self.root / "intents.png"
        self.image.resize((1920, 1080)).save(path)
        frame = prepare_image(path, keep_source=True)
        obs = {
            "scene": "combat",
            "enemies": [
                {"name": "外骨骼虫", "intent": None, "intent_damage": None, "intent_hits": None},
                {"name": "外骨骼虫", "intent": "attack", "intent_damage": 10, "intent_hits": 1},
                {"name": "外骨骼虫", "intent": "攻击", "intent_damage": 3, "intent_hits": 3},
            ],
        }
        matches = {
            "rows": [
                {"index": 0, "intent_source_box": (1080, 430, 1240, 570)},
                {"index": 1, "intent_source_box": (1320, 495, 1480, 640)},
                {"index": 2, "intent_source_box": (1560, 430, 1720, 575)},
            ]
        }

        class FakeClient:
            def chat(self, *args, **kwargs):
                payload = {
                    "E1": {"kind": "buff", "raw_text": None, "damage": None, "hits": None, "label": None},
                    "E2": {"kind": "attack", "raw_text": "10", "damage": 10, "hits": 1, "label": None},
                    "E3": {"kind": "attack", "raw_text": "3×3", "damage": 9, "hits": 3, "label": None},
                }
                return SimpleNamespace(
                    ok=True,
                    finish_reason="stop",
                    text=json.dumps(payload, ensure_ascii=False),
                    usage={"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                    latency_ms=15.0,
                    model="qwen3.5-4b",
                    error=None,
                )

        report = read_enemy_intents(frame, obs, matches, FakeClient(), time.monotonic() + 10, None)
        self.assertEqual(report["checked"], 3)
        self.assertEqual(report["updated"], 2)
        self.assertEqual(
            [(e["intent"], e["intent_damage"], e["intent_hits"]) for e in obs["enemies"]],
            [("增益", None, None), ("攻击", 10, 1), ("攻击", 3, 3)],
        )

    def test_read_enemy_intents_combines_side_by_side_compound_icons(self):
        import time
        from types import SimpleNamespace
        from guanyi.vision.sts2_monsters import read_enemy_intents

        path = self.root / "compound_intents.png"
        self.image.resize((1920, 1080)).save(path)
        frame = prepare_image(path, keep_source=True)
        obs = {
            "scene": "combat",
            "enemies": [
                {"name": "偷窃草蜢", "intent": "攻击", "intent_damage": 17, "intent_hits": 1},
                {"name": "示例敌人", "intent": None, "intent_damage": None, "intent_hits": None},
            ],
        }
        matches = {
            "rows": [
                {"index": 0, "intent_source_box": (1100, 420, 1360, 570)},
                {"index": 1, "intent_source_box": (1420, 420, 1680, 570)},
            ]
        }

        class FakeClient:
            def chat(self, *args, **kwargs):
                payload = {
                    "E1": {"icons": ["attack", "card_debuff"], "raw_text": "17"},
                    "E2": {"icons": ["defend", "buff"], "raw_text": None},
                }
                return SimpleNamespace(
                    ok=True,
                    finish_reason="stop",
                    text=json.dumps(payload, ensure_ascii=False),
                    usage={"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32},
                    latency_ms=14.0,
                    model="qwen3.5-4b",
                    error=None,
                )

        report = read_enemy_intents(frame, obs, matches, FakeClient(), time.monotonic() + 10, None)
        self.assertEqual(report["checked"], 2)
        self.assertEqual(report["updated"], 2)
        self.assertEqual(
            [(e["intent"], e["intent_damage"], e["intent_hits"]) for e in obs["enemies"]],
            [("攻击+卡牌减益", 17, 1), ("防守+增益", None, None)],
        )

    def test_unknown_compound_intent_keeps_label_and_multihit_text(self):
        import time
        from unittest.mock import Mock
        from guanyi.ai.llm_client import LlmResult
        from guanyi.ai.vision_grammar import vision_output_format
        from guanyi.vision.sts2_monsters import read_enemy_intents

        path = self.root / "unknown.png"
        self.image.save(path)
        frame = prepare_image(path, keep_source=True)
        obs = {"scene": "combat", "enemies": [{}]}
        matches = {"rows": [{"index": 0, "intent_source_box": (500, 100, 680, 220)}]}
        verdict = {"icons": ["attack", "buff", "defend", "other"], "raw_text": "3×3", "label": "沙漏"}
        client = Mock()
        client.chat.return_value = LlmResult(ok=True, text=json.dumps({"E1": verdict}), finish_reason="stop")
        read_enemy_intents(frame, obs, matches, client, time.monotonic() + 10, None)
        enemy = obs["enemies"][0]
        self.assertEqual((enemy["intent"], enemy["intent_damage"], enemy["intent_hits"]),
                         ("攻击+增益+防守+沙漏", 3, 3))
        fmt = client.chat.call_args.kwargs["response_format"]
        known, unknown = fmt["json_schema"]["schema"]["properties"]["E1"]["anyOf"]
        self.assertEqual(known["required"], ["icons", "raw_text"])
        self.assertEqual(unknown["required"], ["icons", "raw_text", "label"])
        self.assertEqual(len(unknown["properties"]["icons"]["anyOf"]), 4)
        self.assertIn("grammar", vision_output_format(fmt))

    def test_unmatched_enemy_fallback_locates_overhead_intent_without_matching_blank_frame(self):
        blank_path = self.root / "blank_unmatched.png"
        self.image.resize((1920, 1080)).save(blank_path)
        blank_frame = prepare_image(blank_path, keep_source=True)
        blank_rows = [{"index": 0, "anchor": [1290, 760], "roi": [1190, 150, 1570, 760], "candidate": None}]
        self.assertEqual(intent_detail(blank_frame, {"rows": blank_rows}), [])
        self.assertNotIn("intent_source_box", blank_rows[0])

        vivid_img = self.image.resize((2560, 1440))
        draw = ImageDraw.Draw(vivid_img)
        # Draw dark-outlined red curly loop (懦弱 animation mid-frame) above unmatched flying enemy
        draw.ellipse((1884, 474, 1946, 528), fill=(25, 20, 18))
        draw.arc((1890, 480, 1940, 522), start=20, end=330, fill=(235, 65, 70), width=9)
        vivid_path = self.root / "vivid_unmatched.png"
        vivid_img.save(vivid_path)
        vivid_frame = prepare_image(vivid_path, keep_source=True)
        rows = [{"index": 0, "anchor": [1297, 740], "roi": [1196, 150, 1577, 740], "candidate": None}]
        parts = intent_detail(vivid_frame, {"rows": rows})
        self.assertEqual(len(parts), 2)
        self.assertEqual(rows[0].get("intent_locator"), "vivid_fallback")
        l, t, r, b = rows[0]["intent_source_box"]
        self.assertTrue(l < 1890 and r > 1940 and t < 480 and b > 522)

    def test_progressive_escape_animation_red_loop_without_white_digits_never_becomes_attack(self):
        import time
        from types import SimpleNamespace
        from guanyi.vision.sts2_monsters import read_enemy_intents
        from guanyi.vision.profiles import apply_intent_tooltips

        canvas = self.image.resize((1920, 1080))
        draw = ImageDraw.Draw(canvas)
        # E1: Mid-animation red '6'-shaped loop WITHOUT white digits (懦弱 partial frame)
        draw.ellipse((1134, 464, 1186, 516), fill=(20, 16, 16))
        draw.ellipse((1140, 470, 1180, 510), outline=(236, 66, 70), width=8)
        # E2: Real red sword WITH dark-outlined crisp white damage digits
        draw.polygon([(1385, 510), (1395, 502), (1430, 538), (1420, 546)], fill=(236, 66, 70))
        draw.rectangle((1364, 534, 1396, 562), fill=(18, 14, 14))
        draw.rectangle((1369, 539, 1376, 557), fill=(245, 242, 232))
        draw.rectangle((1382, 539, 1390, 557), fill=(245, 242, 232))
        # E3: 0% animation reset blank gap where pass 1 hallucinated 攻击 6
        path = self.root / "escape_vs_attack.png"
        canvas.save(path)
        frame = prepare_image(path, keep_source=True)
        obs = {
            "scene": "combat",
            "enemies": [
                {"name": "飞虫", "intent": "攻击", "intent_damage": 6, "intent_hits": 1},
                {"name": "外骨骼虫", "intent": "攻击", "intent_damage": 10, "intent_hits": 1},
                {"name": "飞虫", "intent": "攻击", "intent_damage": 6, "intent_hits": 1},
            ],
            "tooltips": [],
        }
        matches = {
            "rows": [
                {"index": 0, "intent_source_box": (1090, 430, 1240, 560)},
                {"index": 1, "intent_source_box": (1330, 470, 1480, 600)},
                {"index": 2, "intent_source_box": (1560, 430, 1710, 560)},
            ]
        }

        class TrickedClient:
            def chat(self, *args, **kwargs):
                # Even if VLM mistakes E1's red '6'-loop for attack damage 6, pixel guard converts it to 逃跑!
                payload = {
                    "E1": {"icons": ["attack"], "raw_text": "6", "damage": 6, "hits": 1, "label": None},
                    "E2": {"icons": ["attack"], "raw_text": "10", "damage": 10, "hits": 1, "label": None},
                    "E3": {"icons": [], "raw_text": None, "damage": None, "hits": None, "label": None},
                }
                return SimpleNamespace(
                    ok=True,
                    finish_reason="stop",
                    text=json.dumps(payload, ensure_ascii=False),
                    usage={"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32},
                    latency_ms=12.0,
                    model="qwen3.5-4b",
                    error=None,
                )

        report = read_enemy_intents(frame, obs, matches, TrickedClient(), time.monotonic() + 10, None)
        self.assertEqual(report["items"]["E1"]["pixel_guard"], "red_icon_without_digits->escape")
        self.assertEqual(report["items"]["E3"]["pixel_guard"], "cleared_unbacked_attack")
        self.assertEqual(
            [(e["intent"], e["intent_damage"], e["intent_hits"]) for e in obs["enemies"]],
            [("逃跑", None, None), ("攻击", 10, 1), (None, None, None)],
        )

        # If player hovered E3 during the 0% animation gap, visible 懦弱 tooltip restores 逃跑
        single_obs = {
            "scene": "combat",
            "enemies": [{"name": "偷窃草蜢", "intent": None, "intent_damage": None, "intent_hits": None}],
            "tooltips": [{"owner": "enemy", "owner_index": 0, "title": "懦弱", "text": "这个敌人将会逃跑。"}],
        }
        changes = apply_intent_tooltips(single_obs)
        self.assertEqual(len(changes), 1)
        self.assertEqual(
            (single_obs["enemies"][0]["intent"], single_obs["enemies"][0]["intent_damage"], single_obs["enemies"][0]["intent_hits"]),
            ("逃跑", None, None),
        )

    def test_wide_hp_bar_matches_centered_sprite_and_rejects_digitless_attack_hallucination(self):
        import time
        from types import SimpleNamespace
        from guanyi.vision.sts2_icons import match_status_icons
        from guanyi.vision.sts2_monsters import read_enemy_intents
        from guanyi.vision.profiles import apply_rules

        # Draw a wide enemy HP bar (x=556..832 on 960x540 -> width 276 = 0.51*height) with centered sprite & blue buff arrow
        draw = ImageDraw.Draw(self.image)
        draw.rectangle((176, 371, 270, 373), fill=(241, 55, 62))
        draw.rectangle((215, 368, 228, 376), fill=(144, 0, 0))
        draw.line((217, 374, 225, 370), fill=(255, 246, 226), width=2)

        draw.rectangle((556, 371, 832, 373), fill=(241, 55, 62))
        draw.rectangle((685, 368, 703, 376), fill=(144, 0, 0))
        draw.line((688, 374, 700, 370), fill=(255, 246, 226), width=2)

        with Image.open(BUNDLED / "exoskeleton.webp") as src:
            sprite = src.convert("RGBA")
        sprite = sprite.crop(sprite.getbbox())
        sprite.thumbnail((150, 130))
        # Paste centered at x=705 (705 - 556 = 149 = 0.276*height, beyond old 0.18*height limit!)
        self.image.paste(sprite, (705 - sprite.width // 2, 365 - sprite.height), sprite)
        # Overhead cyan-blue upward buff arrow at x=694, y=155
        draw.polygon([(694, 145), (706, 158), (699, 158), (699, 168), (689, 168), (689, 158), (682, 158)],
                     fill=(88, 178, 224))

        wide_path = self.root / "wide_bar.png"
        self.image.save(wide_path)
        frame = prepare_image(wide_path, keep_source=True)
        gallery = match_status_icons(frame, index_file=self.root / "missing.json")
        enemy_bars = [r for r in gallery["rows"] if r["owner"] == "enemy"]
        self.assertEqual(len(enemy_bars), 1)
        self.assertGreaterEqual(enemy_bars[0]["span"][1] - enemy_bars[0]["span"][0], 260)

        matched = match_monsters(frame, gallery, self.root / "missing.json")
        self.assertEqual(matched["rows"][0]["candidate"]["id"], "EXOSKELETON")

        # Literal string "null" from VLM must normalize to None and accept SIFT candidate
        obs = {
            "scene": "combat",
            "turn": 1,
            "player": {"hp": 68, "max_hp": 80, "energy": 3, "max_energy": 3, "block": 0, "statuses": []},
            "hand": [],
            "enemies": [{"name": "null", "hp": 119, "max_hp": 119, "block": 0,
                         "intent": "攻击", "intent_damage": 1, "intent_hits": 1, "statuses": []}],
            "uncertainties": [],
            "tooltips": [],
        }
        changes = apply_rules(obs, "sts2", check_enemy_names=True)
        self.assertTrue(any(c["field"] == "enemies[0].name" for c in changes))
        apply_monster_names(obs, matched)
        self.assertEqual(obs["enemies"][0]["name"], "外骨骼虫")
        self.assertTrue(matched["rows"][0].get("applied"))

        # Even on an unmatched wide bar, fallback intent box must reach the centered blue arrow (x~694)
        unmatched_rows = [{"index": 0, "anchor": enemy_bars[0]["anchor"], "span": enemy_bars[0]["span"],
                           "roi": matched["rows"][0]["roi"], "candidate": None}]
        intent_detail(frame, {"rows": unmatched_rows})
        l, t, r, b = unmatched_rows[0]["intent_source_box"]
        self.assertTrue(l < 682 and r > 706 and t < 145 and b > 168)

        # Digitless/redless non-blank crop must reject hallucinated attack "17"
        class HallucinatingClient:
            def chat(self, *args, **kwargs):
                payload = {"E1": {"icons": ["attack"], "raw_text": "17", "damage": None, "hits": None, "label": None}}
                return SimpleNamespace(ok=True, finish_reason="stop", text=json.dumps(payload),
                                       usage={}, latency_ms=5.0, model="qwen3.5-4b", error=None)

        rep = read_enemy_intents(frame, obs, {"rows": unmatched_rows}, HallucinatingClient(), time.monotonic() + 10, None)
        self.assertEqual(rep["items"]["E1"]["pixel_guard"], "rejected_digitless_attack")
        self.assertEqual((obs["enemies"][0]["intent"], obs["enemies"][0]["intent_damage"], obs["enemies"][0]["intent_hits"]),
                         (None, None, None))
