"""Ordered synthetic window events, independent of any game, client or Tk event loop."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from guanyi.app.battle_memory import BattleMemory
from guanyi.app.analysis_service import AnalysisService
from guanyi.app.observation_service import ObservationService
from guanyi.app.task_service import TaskService
from guanyi.core.errors import StorageError, ValidationError
from test_vision import valid_observation


WINDOW = dict(hwnd=20, pid=30, process="sts2.exe")
KNOWN = ("甲", 80, 700)
HIDDEN = (None, 80, 700)


def reading(seq, *enemies, turn=1, scene="combat", window=WINDOW, scale=1):
    obs = valid_observation()
    obs.update(turn=turn, scene=scene)
    template = obs["enemies"][0]
    obs["enemies"] = [dict(template, name=name, max_hp=maximum, hp=None, statuses=[])
                      for name, maximum, _ in enemies]
    rows = [dict(index=i, anchor=[x*scale, 360*scale], span=[x*scale, (x+110)*scale], candidate=None)
            for i, (_, _, x) in enumerate(enemies)]
    return dict(ok=True, status="recognized", game_profile="sts2", capture=window, summary="识别成功",
                capture_hash="pixels-%d" % seq, request_id="request-%d" % seq,
                image={"submitted_size": [1000*scale, 560*scale]}, monster_gallery=dict(rows=rows),
                observation=obs, raw_response=json.dumps(obs, ensure_ascii=False))


class BattleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.now = 0
        self.memory = BattleMemory(enabled=True, clock=lambda: self.now)
        self.observations = ObservationService(self.root/"reviews", memory=self.memory)
        self.jobs = TaskService(self.root/"jobs", memory=self.memory)
        self.seq = 0

    def begin(self, window=WINDOW, run_id=None, game="auto", kind="window_recognition"):
        job = self.jobs.start(kind, dict(window=window, run_id=run_id, game=game))
        self.jobs.running(job["task_id"])
        return job["task_id"]

    def finish(self, job, result):
        original = copy.deepcopy(result)
        self.jobs.finish(job, result)
        meta = self.jobs.adopted(job)
        self.assertEqual(result, original)
        if meta:
            self.assertEqual(self.jobs.snapshot(job)["output"]["battle_memory"], meta)
            self.assertIsNone(self.jobs.adopted(job))
            result = dict(result, battle_memory=meta)
        return result

    def frame(self, *enemies, run_id=None, game="auto", **kwargs):
        self.seq += 1
        job = self.begin(kwargs.get("window", WINDOW), run_id, game)
        return self.finish(job, reading(self.seq, *enemies, **kwargs))

    def confirm(self, result):
        task = self.observations.create(result)
        return self.observations.save(task["task_id"], 0, True)

    def candidate(self, result, i=0):
        return result["battle_memory"]["rows"][i]["candidate"]

    def test_first_frame_and_unconfirmed_frames_never_name_anyone(self):
        for row in [HIDDEN, KNOWN, HIDDEN, HIDDEN]:
            frame = self.frame(row)
            self.assertIsNone(self.candidate(frame))
        self.assertEqual(frame["battle_memory"]["frame_seq"], 4)

    def test_clear_hidden_reappear_never_mutates_input_or_imports_dynamic_values(self):
        source = self.confirm(self.frame(KNOWN))
        job = self.begin()
        raw = reading(20, HIDDEN, scale=2, turn=2)
        obs = raw["observation"]
        obs.update(hand=None, player=dict(obs["player"], hp=None, block=None, energy=None))
        obs["enemies"][0].update(block=None, intent=None, intent_hits=None, intent_damage=None, statuses=None)
        obs["uncertainties"] = ["埋地"]
        frame = self.finish(job, raw)
        task = self.observations.create(frame)
        row = task["battle_memory"]["rows"][0]
        self.assertEqual(row["candidate"], "甲")
        self.assertEqual(row["source_task_id"], source["task_id"])
        self.assertEqual(row["source_revision"], source["revision"])
        self.assertEqual(row["verified_frame_seq"], 1)
        self.assertEqual(task["original"], task["payload"])
        self.assertEqual(task["payload"], obs)
        chosen = self.observations.adopt_candidate(task["task_id"], 0, 0)
        expected = copy.deepcopy(obs)
        expected["enemies"][0]["name"] = "甲"
        self.assertEqual(chosen["payload"], expected)
        self.assertEqual(chosen["raw_observation"], obs)
        self.assertEqual(chosen["edits"][-1]["action"], "adopt_candidate")
        with self.assertRaises(ValidationError):
            self.observations.adopt_candidate(task["task_id"], 1, 0)
        self.observations.save(task["task_id"], 1, True)
        again = self.frame(HIDDEN, turn=2)
        self.assertEqual(again["battle_memory"]["rows"][0]["source_task_id"], source["task_id"])
        returned = self.frame(KNOWN, turn=3)
        self.assertIsNone(self.candidate(returned))
        self.assertEqual(returned["battle_memory"]["rows"][0]["track_id"], row["track_id"])

    def test_same_name_reordering_and_unique_survivor(self):
        left, right = ("甲", 60, 500), ("甲", 70, 820)
        tracks = self.confirm(self.frame(left, KNOWN, right))["battle_memory"]["rows"]
        next_frame = self.frame((None, 70, 820), HIDDEN, (None, 60, 500))
        matched = next_frame["battle_memory"]["rows"]
        self.assertEqual([r["track_id"] for r in matched], [r["track_id"] for r in reversed(tracks)])
        self.assertEqual([r["source_enemy_index"] for r in matched], [2, 1, 0])
        survivor = self.frame((None, 70, 820))
        self.assertEqual(survivor["battle_memory"]["rows"][0]["track_id"], tracks[2]["track_id"])
        self.assertEqual(self.candidate(survivor), "甲")
        self.assertEqual(len(survivor["observation"]["enemies"]), 1)

    def test_reject_ambiguous_mappings_in_both_directions(self):
        for old, new in [
            ([KNOWN, ("乙", 80, 708)], [HIDDEN]),
            ([KNOWN, ("甲", 80, 510)], [HIDDEN]),
            ([KNOWN], [HIDDEN, (None, 80, 708)]),
        ]:
            self.confirm(self.frame(*old))
            self.assertFalse(any(r["candidate"] for r in self.frame(*new)["battle_memory"]["rows"]))

    def test_summon_or_replacement_is_not_a_slot(self):
        for other in [(None, 70, 700), (None, None, 700), (None, 80, 530), ("乙", 80, 700)]:
            self.confirm(self.frame(KNOWN))
            frame = self.frame(other)
            self.assertIsNone(self.candidate(frame))
            self.assertIsNone(self.candidate(self.frame(HIDDEN)))
        self.confirm(self.frame(KNOWN))
        added = self.frame(HIDDEN, (None, 90, 520))
        self.assertTrue(all(r["candidate"] is None for r in added["battle_memory"]["rows"]))

    def test_stunned_group_in_place_continues_battle_without_reusing_any_enemy(self):
        def source():
            self.memory.reset()
            raw = reading(1, KNOWN, turn=2)
            raw["icon_gallery"] = dict(rows=[dict(owner="player", anchor=[180, 370], span=[180, 280])])
            return self.confirm(self.finish(self.begin(), raw))["battle_memory"]

        def group():
            raw = reading(2, ("乙", 19, 605), ("乙", 17, 760), turn=3)
            raw["icon_gallery"] = dict(rows=[dict(owner="player", anchor=[181, 369], span=[181, 281])])
            for i, row in enumerate(raw["monster_gallery"]["rows"]):
                row.update(applied=True, intent_hint="stun", intent_source_box=[600+i*150, 170, 740+i*150, 260])
                raw["observation"]["enemies"][i].update(intent="眩晕", intent_damage=None, intent_hits=None)
            return raw

        old = source()
        raw = group()
        new = self.finish(self.begin(), raw)["battle_memory"]
        self.assertEqual(new["battle_id"], old["battle_id"])
        self.assertEqual(new["frame_seq"], 2)
        self.assertEqual(len({row["track_id"] for row in new["rows"] + old["rows"]}), 3)
        self.assertTrue(all(r["candidate"] is None and "source_revision" not in r for r in new["rows"]))
        self.assertTrue(all("眩晕" in r["reason"] for r in new["rows"]))
        for change in ("paused", "gap", "turn", "player", "bar", "intent", "number", "pixels"):
            with self.subTest(change=change):
                old = source()
                raw = group()
                if change == "paused":
                    self.memory.pause()
                elif change == "gap":
                    self.now += 121
                elif change == "turn":
                    raw["observation"]["turn"] = 1
                elif change == "player":
                    raw["observation"]["player"]["max_hp"] += 2
                elif change == "bar":
                    raw["icon_gallery"]["rows"][0]["anchor"][1] -= 75
                elif change == "intent":
                    raw["observation"]["enemies"][1]["intent"] = "增益"
                elif change == "number":
                    raw["observation"]["enemies"][1]["intent_damage"] = 1
                else:
                    raw["monster_gallery"]["rows"][0].pop("intent_hint")
                frame = self.finish(self.begin(), raw)
                self.assertNotEqual(frame["battle_memory"]["battle_id"], old["battle_id"])
                self.assertIsNone(self.candidate(frame))

    def test_conflict_breaks_inheritance_and_player_can_correct_new_identity(self):
        self.confirm(self.frame(KNOWN))
        raw = reading(40, ("乙", 80, 700))
        raw["monster_gallery"]["rows"][0]["candidate"] = {"name": "甲"}
        frame = self.finish(self.begin(), raw)
        self.assertIsNone(self.candidate(frame))
        self.assertIn("冲突", frame["battle_memory"]["rows"][0]["reason"])
        self.assertEqual(frame["observation"]["enemies"][0]["name"], "乙")
        self.confirm(frame)
        self.assertEqual(self.candidate(self.frame(HIDDEN)), "乙")

    def test_missing_or_ambiguous_geometry_and_incompatible_bar_width(self):
        for bad in (dict(rows=[]), dict(alignment="ambiguous"), {}, dict(rows=[dict(index=5)])):
            self.confirm(self.frame(KNOWN))
            raw = reading(100, HIDDEN)
            raw["monster_gallery"] = bad
            self.assertIsNone(self.candidate(self.finish(self.begin(), raw)))
        self.confirm(self.frame(KNOWN))
        raw = reading(100, HIDDEN)
        raw["monster_gallery"]["rows"][0]["span"][1] = 740
        self.assertIsNone(self.candidate(self.finish(self.begin(), raw)))

    def test_no_name_from_status_turn_or_hp_alone(self):
        raw = reading(1, (None, 87, 700), turn=3)
        raw["observation"]["enemies"][0].update(statuses=[{"name":"埋地","amount":1}], hp=37)
        self.assertIsNone(self.candidate(self.finish(self.begin(), raw)))

    def bar_frame(self, name="甲", *, turn=3, gap=False, x=700, player_x=180, maximum=80):
        self.seq += 1
        raw = reading(self.seq, (name, maximum, x), turn=turn)
        raw["icon_gallery"] = dict(rows=[dict(owner="player", anchor=[player_x, 360],
                                              span=[player_x, player_x+105])])
        if gap:
            raw["monster_gallery"] = dict(rows=[], alignment="ambiguous")
        elif name:
            raw["monster_gallery"]["rows"][0].update(applied=True, candidate={"name": name})
        return self.finish(self.begin(), raw)

    def test_repeated_missing_bars_suspend_the_track_until_strict_reacquisition(self):
        source = self.confirm(self.bar_frame())
        old = source["battle_memory"]
        for _ in range(3):
            gap = self.bar_frame(None, turn=4, gap=True)
            self.assertEqual(gap["battle_memory"]["battle_id"], old["battle_id"])
            self.assertIsNone(gap["battle_memory"]["rows"][0]["track_id"])
            self.assertIsNone(self.candidate(gap))
            self.assertIsNone(self.memory.hand_evidence(result=gap))
            self.assertNotIn("battle_memory", self.observations.create(gap))
        restored = self.bar_frame(None, turn=4)
        row = restored["battle_memory"]["rows"][0]
        self.assertEqual(row["track_id"], old["rows"][0]["track_id"])
        self.assertEqual(row["candidate"], "甲")
        self.assertEqual(row["source_task_id"], source["task_id"])
        self.assertIsNone(restored["observation"]["enemies"][0]["name"])

    def test_shape_history_is_display_only_and_requires_two_consistent_frames(self):
        self.bar_frame()
        once = self.bar_frame(None)
        self.assertNotIn("甲", once["battle_memory"]["rows"][0]["reason"])
        self.bar_frame()
        self.bar_frame()
        for gap in (True, False):
            raw = self.bar_frame(None, gap=gap)
            self.assertIn("甲", raw["battle_memory"]["rows"][0]["reason"])
            self.assertIsNone(self.candidate(raw))
            self.assertIsNone(raw["observation"]["enemies"][0]["name"])
        self.assertNotIn("甲", self.bar_frame(None)["battle_memory"]["rows"][0]["reason"])

    def test_gap_does_not_refresh_evidence_or_allow_movement_and_replacement(self):
        for changes in (dict(x=718), dict(player_x=220), dict(maximum=85), dict(turn=3),
                        dict(turn=5), dict(name="乙"), dict(name="甲", maximum=None), dict(expired=True)):
            with self.subTest(changes=changes):
                self.memory.reset()
                self.now = 0
                first = self.confirm(self.bar_frame())["battle_memory"]
                self.now = 99
                self.bar_frame(None, turn=4, gap=True)
                self.now = 121 if changes.get("expired") else 100
                args = dict(name=None, turn=4)
                args.update((k,v) for k,v in changes.items() if k != "expired")
                frame = self.bar_frame(**args)
                self.assertNotEqual(frame["battle_memory"]["battle_id"], first["battle_id"])
                self.assertIsNone(self.candidate(frame))

    def test_exit_and_uncertain_scene_cannot_resume(self):
        for scene in ("map", "reward", "menu", "unknown"):
            first = self.confirm(self.frame(KNOWN))
            self.assertNotIn("battle_memory", self.frame(scene=scene))
            frame = self.frame(HIDDEN)
            self.assertNotEqual(first["battle_memory"]["battle_id"], frame["battle_memory"]["battle_id"])
            self.assertIsNone(self.candidate(frame))

    def test_pause_minimized_unchanged_preview_fail_and_old_returns(self):
        first = self.confirm(self.frame(KNOWN))
        for output in [dict(ok=True,status="unchanged"), reading(1, KNOWN),
                       dict(ok=False, error={"code":"window_minimized"}), dict(ok=False, status="timeout")]:
            self.assertNotIn("battle_memory", self.finish(self.begin(), output))
        self.finish(self.begin(kind="window_preview"), dict(ok=True, status="captured"))
        a, b = self.begin(), self.begin()
        self.assertNotIn("battle_memory", self.finish(a, reading(40, scene="map")))
        self.jobs.finish(b, reading(50, scene="map"))
        self.jobs.cancel(b)
        self.assertIsNone(self.jobs.adopted(b))
        self.memory.pause()
        current = self.frame(HIDDEN)
        self.assertEqual(self.candidate(current), "甲")
        self.assertEqual(current["battle_memory"]["frame_seq"], 2)
        self.assertEqual(current["battle_memory"]["battle_id"], first["battle_memory"]["battle_id"])
        self.now = 121
        self.assertIsNone(self.candidate(self.frame(HIDDEN)))

    def test_reset_while_request_in_flight_and_late_confirmation(self):
        old = self.frame(KNOWN)
        job = self.begin()
        self.memory.reset()
        self.assertNotIn("battle_memory", self.finish(job, reading(2, KNOWN)))
        self.assertNotIn("battle_memory", self.confirm(old))
        self.assertIsNone(self.candidate(self.frame(HIDDEN)))
        old = self.observations.create(self.frame(KNOWN))
        self.frame(HIDDEN)
        self.observations.save(old["task_id"], 0, True)
        self.assertIsNone(self.candidate(self.frame(HIDDEN)))

    def test_run_window_process_game_and_turn_boundaries(self):
        for changes in [dict(window=dict(WINDOW, hwnd=99)), dict(window=dict(WINDOW, pid=99)),
                        dict(window=dict(WINDOW, process="other")), dict(run_id="run-another"),
                        dict(game="generic"), dict(turn=1), dict(turn=7), dict(turn=None)]:
            self.confirm(self.frame(KNOWN, turn=2))
            self.assertIsNone(self.candidate(self.frame(HIDDEN, **changes)))

    def test_disabled_images_history_do_not_activate_or_seed_memory(self):
        self.memory.reset(enabled=False)
        self.assertNotIn("battle_memory", self.frame(KNOWN))
        self.memory.reset(enabled=True)
        old = self.confirm(self.frame(KNOWN))
        image = self.frame(HIDDEN)
        del image["capture"]
        self.assertNotIn("battle_memory", self.confirm(image))
        restored = ObservationService(self.root/"reviews", memory=BattleMemory(enabled=True))
        restored.load(old["task_id"])
        self.assertIsNone(restored.memory.battle_id)
        self.assertEqual(self.candidate(self.frame(HIDDEN)), "甲")

    def test_skipping_candidate_does_not_enter_analysis_or_renew_evidence(self):
        self.confirm(self.frame(KNOWN))
        self.now = 75
        task = self.confirm(self.frame(HIDDEN))
        confirmed = self.observations.confirmed_input(task["task_id"])
        self.assertNotIn("battle_memory", confirmed)
        self.assertIsNone(confirmed["payload"]["enemies"][0]["name"])
        self.now = 121
        self.assertIsNone(self.candidate(self.frame(HIDDEN)))

    def test_adoption_cannot_self_validate_or_survive_source_reopen(self):
        for explicit in (True, False):
            first = self.confirm(self.frame(KNOWN))
            task = self.observations.create(self.frame(HIDDEN))
            if explicit:
                self.observations.adopt_candidate(task["task_id"], 0, 0)
            else:
                self.observations.set_value(task["task_id"], 0, ["enemies", 0, "name"], "甲")
            approved = self.observations.save(task["task_id"], 1, True)
            pending = self.observations.create(self.frame(HIDDEN))
            self.observations.adopt_candidate(pending["task_id"], 0, 0)
            self.observations.transition(first["task_id"], first["revision"], "review")
            with self.assertRaises(ValidationError):
                self.observations.save(pending["task_id"], 1, True)
            self.assertEqual(self.observations.snapshot(approved["task_id"]), approved)
            self.assertIsNone(self.candidate(self.frame(HIDDEN)))

    def test_corrected_name_new_revision_and_discard(self):
        self.confirm(self.frame(KNOWN))
        obs = self.observations
        task = obs.create(self.frame(HIDDEN))["task_id"]
        obs.adopt_candidate(task, 0, 0)
        obs.set_value(task, 1, ["enemies", 0, "name"], "乙")
        obs.save(task, 2, True)
        obs.transition(task, 3, "review")
        obs.set_value(task, 4, ["enemies", 0, "name"], "丙")
        obs.save(task, 5, True)
        self.assertEqual(obs.confirmed_input(task)["revision"], 6)
        row = self.frame(HIDDEN)["battle_memory"]["rows"][0]
        self.assertEqual((row["candidate"], row["source_revision"]), ("丙", 6))
        obs.transition(task, 6, "review")
        obs.transition(task, 7, "discarded")
        self.assertIsNone(self.candidate(self.frame(HIDDEN)))

    def test_no_confirmation_on_failed_write_or_draft(self):
        obs = self.observations
        task = obs.create(self.frame(KNOWN))
        obs.save(task["task_id"], 0)
        with patch("guanyi.app.observation_service.os.replace", side_effect=OSError()):
            with self.assertRaises(StorageError):
                obs.save(task["task_id"], 1, True)
        self.assertIsNone(self.candidate(self.frame(HIDDEN)))

    def test_late_confirmation_between_capture_and_return_is_not_used(self):
        obs = self.observations
        first = obs.create(self.frame(KNOWN))
        job = self.begin()
        obs.save(first["task_id"], 0, True)
        later = self.finish(job, reading(40, HIDDEN))
        self.assertIsNone(self.candidate(later))

    def test_frozen_source_age_and_turn_even_after_adoption(self):
        self.confirm(self.frame(KNOWN))
        for turn in (1, 1, 2, 3):
            task = self.observations.create(self.frame(HIDDEN, turn=turn))
            self.observations.adopt_candidate(task["task_id"], 0, 0)
            self.observations.save(task["task_id"], 1, True)
            self.assertEqual(task["battle_memory"]["rows"][0]["verified_frame_seq"], 1)
        self.assertIsNone(self.candidate(self.frame(HIDDEN, turn=4)))
        self.confirm(self.frame(KNOWN))
        self.now = 115
        task = self.observations.create(self.frame(HIDDEN))
        self.now = 125
        with self.assertRaises(ValidationError):
            self.observations.adopt_candidate(task["task_id"], 0, 0)

    def test_contradictory_shape_without_current_name(self):
        self.confirm(self.frame(KNOWN))
        raw = reading(40, HIDDEN)
        raw["monster_gallery"]["rows"][0]["post_candidate"] = {"name": "乙"}
        self.assertIsNone(self.candidate(self.finish(self.begin(), raw)))

    def test_confirmed_player_choice_survives_restart_without_reactivating(self):
        self.confirm(self.frame(KNOWN))
        obs = self.observations
        task = obs.create(self.frame(HIDDEN))["task_id"]
        obs.adopt_candidate(task, 0, 0)
        obs.save(task, 1, True)
        restored = ObservationService(obs.out_dir, memory=BattleMemory(enabled=True))
        restored.load(task)
        restored.transition(task, 2, "review")
        restored.set_value(task, 3, ["player", "hp"], 63)
        reviewed = restored.save(task, 4, True)
        self.assertEqual(reviewed["payload"]["enemies"][0]["name"], "甲")
        self.assertIsNone(restored.memory.battle_id)

    def test_pending_choice_after_structural_edit_is_still_revocable(self):
        source = self.confirm(self.frame(KNOWN, ("乙", 70, 530)))
        obs = self.observations
        task = obs.create(self.frame(HIDDEN, (None, 70, 530)))["task_id"]
        obs.adopt_candidate(task, 0, 1)
        obs.remove_item(task, 1, "enemies", 0)
        obs.transition(source["task_id"], 1, "review")
        with self.assertRaises(ValidationError):
            obs.save(task, 2, True)
        obs.set_value(task, 2, ["enemies", 0, "name"], None)
        obs.save(task, 3, True)
        self.assertIsNone(self.memory.battle_id)

    def test_damaged_audit_cannot_attach_to_different_row_after_restart(self):
        self.confirm(self.frame(KNOWN))
        task = self.observations.create(self.frame(HIDDEN))
        path = self.observations.out_dir / (task["task_id"] + ".json")
        task["battle_memory"]["rows"][0]["enemy_index"] = 1
        path.write_text(json.dumps(task), encoding="utf-8")
        with self.assertRaises(StorageError):
            ObservationService(path.parent).load(task["task_id"])

    def test_local_analysis_uses_only_reviewed_names_and_revisions(self):
        from test_analysis import Client, Retriever

        self.confirm(self.frame(("独立确认甲", 80, 700)))
        obs = self.observations
        client = Client()
        analysis = AnalysisService(obs, local_client=client, retriever=Retriever(), out_dir=self.root/"analysis")
        for chosen in (False, True):
            task = obs.create(self.frame(HIDDEN))["task_id"]
            if chosen:
                obs.adopt_candidate(task, 0, 0)
            with self.assertRaises(ValidationError):
                analysis.start(task, backend="local")
            saved = obs.save(task, int(chosen), True)
            job = analysis.start(task, backend="local")
            self.assertEqual(job["observation_revision"], saved["revision"])
            result = analysis.run(job["analysis_id"])
            self.assertEqual(result["image_status"], "confirmed_text_only")
            text = json.dumps(client.messages[-1], ensure_ascii=False)
            self.assertEqual("独立确认甲" in text, chosen)
            self.assertNotIn("source_task_id", text)
            self.assertNotIn("battle_memory", text)
            self.assertNotIn("track_id", text)
        self.assertEqual(len(client.messages), 2)

    def test_cloud_and_local_vision_messages_are_the_same_with_or_without_memory(self):
        from guanyi.app.vision_service import VisionService
        from guanyi.app.window_vision_service import WindowVisionService
        from test_window_capture import FakeBackend
        from test_vision import FakeClient

        def run(provider, enabled):
            self.memory.reset(enabled=enabled)
            client, pixels = FakeClient(), FakeBackend()
            vision = VisionService(client=client, local_client=client, out_dir=self.root/"vision")
            windows = WindowVisionService(vision, pixels, self.root/"captures")
            for n, enemy in enumerate([KNOWN, HIDDEN], 1):
                client.result.text = reading(n, enemy)["raw_response"]
                pixels.picture.putpixel((10, 10), (n, 40, 100))
                geometry = dict(rows=[dict(owner="enemy", index=0, anchor=[280, 164],
                                            span=[280, 324], matches=[])], gallery_size=0)
                job = self.begin(window=pixels.window.to_dict())
                with patch("guanyi.app.vision_service.match_status_icons", return_value=geometry):
                    result = windows.run_once(pixels.window, backend=provider)
                self.assertTrue(result["ok"], result.get("error"))
                frame = self.finish(job, result)
                if n == 1:
                    self.confirm(frame)
                else:
                    self.assertIsNone(frame["observation"]["enemies"][0]["name"])
                    if enabled:
                        self.assertEqual(self.candidate(frame), "甲")
                    else:
                        self.assertNotIn("battle_memory", frame)
                    for file in (Path(result["saved_path"]), Path(result["capture_path"]).with_name("capture.json")):
                        self.assertNotIn("battle_memory", json.loads(file.read_text(encoding="utf-8")))
            return client.messages

        for provider in ("local", "cloud"):
            independent = run(provider, False)
            self.assertEqual(len(independent), 2)
            self.assertEqual(run(provider, True), independent)

    def test_removing_or_replacing_enemies_detaches_geometry(self):
        self.confirm(self.frame(KNOWN, ("乙", 70, 530)))
        task = self.observations.create(self.frame(HIDDEN, (None, 70, 530)))
        changed = self.observations.remove_item(task["task_id"], 0, "enemies", 0)
        self.assertTrue(changed["battle_memory"]["detached"])
        with self.assertRaises(ValidationError):
            self.observations.adopt_candidate(task["task_id"], 1, 0)
        self.observations.save(task["task_id"], 1, True)
        self.assertIsNone(self.candidate(self.frame(HIDDEN)))
