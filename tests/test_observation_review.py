"""Independent review API, immutable origins and view-independent revisions."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from guanyi.app.observation_service import ObservationService
from guanyi.core.errors import ValidationError, StorageError
from test_vision import valid_observation


def recognition():
    return {"ok": True, "observation": valid_observation(), "game_profile": "sts2", "request_id": "vision-test",
            "image_path": "data/source.png", "saved_path": "data/result.json", "warnings": ["名称待核对"]}


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="guanyi-review-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.service = ObservationService(self.root)

    def test_01_normalize_without_old_form_defaults(self):
        result = recognition(); result["observation"]["player"]["hp"] = None
        task = self.service.create(result, "run-0001")
        self.assertIsNone(task["payload"]["player"]["hp"])
        self.assertEqual(task["source"]["request_id"], "vision-test")
        self.assertEqual(task["run_id"], "run-0001")
        self.assertEqual(task["state"], "review")

    def test_02_edits_do_not_mutate_original_or_result(self):
        result = recognition(); before = copy.deepcopy(result)
        task = self.service.create(result)
        changed = self.service.set_value(task["task_id"], 0, ["player", "hp"], 50)
        self.assertEqual(changed["payload"]["player"]["hp"], 50)
        self.assertEqual(changed["original"]["player"]["hp"], 68)
        self.assertEqual(changed["raw_observation"]["player"]["hp"], 68)
        self.assertEqual(result, before)
        self.assertEqual(changed["edits"][0]["before"], 68)

    def test_03_multiple_enemies_duplicate_cards_and_x_cost_preserved(self):
        result = recognition(); value = result["observation"]
        value["hand"] *= 2; value["hand"][1] = {"name": "X牌", "cost": "X", "upgraded": None}
        value["enemies"].append(copy.deepcopy(value["enemies"][0]))
        task = self.service.create(result)
        self.assertEqual(len(task["payload"]["enemies"]), 2)
        self.assertEqual(task["payload"]["hand"][1]["cost"], "X")

    def test_04_invalid_numeric_edit_rejected_without_mutation(self):
        task = self.service.create(recognition())
        for value in (-1, True, "80", 999):
            with self.assertRaises(ValidationError):
                self.service.set_value(task["task_id"], 0, ["player", "hp"], value)
        self.assertEqual(self.service.snapshot(task["task_id"]), task)

    def test_05_manual_unknown_values_stay_unknown(self):
        task = self.service.create()
        self.assertIsNone(task["payload"]["player"]["hp"])
        self.assertIsNone(task["payload"]["hand"])
        self.assertIsNone(task["payload"]["enemies"])
        self.assertEqual(task["source"]["kind"], "manual")

    def test_06_save_and_reload_separates_original_and_edited(self):
        task = self.service.create(recognition())
        task = self.service.set_value(task["task_id"], 0, ["player", "hp"], 50)
        self.service.save(task["task_id"], task["revision"], note="已核对血量")
        reopened = ObservationService(self.root).load(task["task_id"])
        self.assertEqual(reopened["payload"]["player"]["hp"], 50)
        self.assertEqual(reopened["original"]["player"]["hp"], 68)
        self.assertEqual(reopened["review_note"], "已核对血量")

    def test_07_confirmation_required_for_analysis_port(self):
        task = self.service.create(recognition())
        with self.assertRaises(ValidationError): self.service.confirmed_input(task["task_id"])
        task = self.service.save(task["task_id"], 0, confirm=True)
        value = self.service.confirmed_input(task["task_id"])
        self.assertEqual(value["task_id"], task["task_id"])
        value["payload"]["player"]["hp"] = 1
        self.assertEqual(self.service.snapshot(task["task_id"])["payload"]["player"]["hp"], 68)

    def test_08_unknowns_can_be_confirmed_without_fabrication(self):
        task = self.service.create()
        task = self.service.save(task["task_id"], 0, confirm=True)
        self.assertEqual(task["state"], "confirmed")
        self.assertTrue(task["check"]["unknown_fields"])
        self.assertIsNone(task["payload"]["player"]["energy"])

    def test_09_two_tasks_do_not_share_edits(self):
        one = self.service.create(recognition(), "run-0001")
        two = self.service.create(recognition(), "run-0002")
        self.service.set_value(one["task_id"], 0, ["player", "hp"], 30)
        self.assertEqual(self.service.snapshot(two["task_id"])["payload"]["player"]["hp"], 68)
        self.assertEqual(self.service.snapshot(two["task_id"])["run_id"], "run-0002")

    def test_10_stale_revision_from_second_view_rejected(self):
        task = self.service.create(recognition())
        self.service.set_value(task["task_id"], 0, ["player", "hp"], 40)
        with self.assertRaises(ValidationError):
            self.service.set_value(task["task_id"], 0, ["player", "hp"], 50)

    def test_11_discard_cannot_enter_analysis(self):
        task = self.service.create(recognition())
        task = self.service.transition(task["task_id"], 0, "discarded")
        with self.assertRaises(ValidationError): self.service.confirmed_input(task["task_id"])
        with self.assertRaises(ValidationError): self.service.set_value(task["task_id"], 1, ["turn"], 3)

    def test_12_reopen_invalidates_confirmation(self):
        task = self.service.create(recognition()); task = self.service.save(task["task_id"], 0, confirm=True)
        task = self.service.transition(task["task_id"], task["revision"], "review")
        with self.assertRaises(ValidationError): self.service.confirmed_input(task["task_id"])

    def test_confirmed_energy_can_exceed_the_denominator_without_rewriting_the_source(self):
        task = self.service.create(recognition())
        key = task["task_id"]
        first = self.service.save(key, task["revision"], confirm=True)
        reopened = self.service.transition(key, first["revision"], "review")
        player = first["payload"]["player"]
        actual = player["max_energy"] + 2
        changed = self.service.set_value(key, reopened["revision"], ["player", "energy"], actual)
        final = self.service.save(key, changed["revision"], confirm=True)
        fresh = ObservationService(self.root)
        saved = fresh.load(key)
        for field in ("source", "original", "raw_observation"):
            self.assertEqual(saved[field], first[field])
        confirmed = fresh.confirmed_input(key)
        self.assertEqual(confirmed["revision"], final["revision"])
        self.assertGreater(confirmed["revision"], first["revision"])
        self.assertEqual(confirmed["payload"]["player"], dict(player, energy=actual))
        self.assertEqual(confirmed["edits"][-1]["before"], player["energy"])

    def test_13_remove_enemy_detaches_hover_indices(self):
        result = recognition(); result["observation"]["tooltips"] = [{"owner": "enemy", "owner_index": 0, "title": "状态", "text": "9"}]
        task = self.service.create(result)
        task = self.service.remove_item(task["task_id"], 0, "enemies", 0)
        self.assertEqual(task["payload"]["tooltips"][0]["owner"], "unknown")
        self.assertIsNone(task["payload"]["tooltips"][0]["owner_index"])

    def test_14_path_traversal_and_source_edit_refused(self):
        with self.assertRaises(ValidationError): self.service.load("../../.env")
        task = self.service.create(recognition())
        with self.assertRaises(ValidationError): self.service.set_value(task["task_id"], 0, ["source", "image_path"], "other")
        with self.assertRaises(ValidationError): self.service.set_value(task["task_id"], 0, ["hand", -1, "name"], "x")

    def test_15_storage_failure_does_not_confirm(self):
        task = self.service.create(recognition())
        with patch("guanyi.app.observation_service.os.replace", side_effect=OSError("disk")):
            with self.assertRaises(StorageError): self.service.save(task["task_id"], 0, confirm=True)
        self.assertEqual(self.service.snapshot(task["task_id"])["state"], "review")

    def test_16_game_extensions_keep_rule_sources_outside_editable_payload(self):
        result = recognition()
        result["observation"]["hand"][0].update(cost=None, card_type="诅咒", playable=False,
                                               keywords=["虚无"], rules_source="public-rule")
        task = self.service.create(result)
        self.assertFalse(task["payload"]["hand"][0]["playable"])
        self.assertNotIn("rules_source", task["payload"]["hand"][0])
        self.assertEqual(task["reference_annotations"][0]["source"], "public-rule")

    def test_17_add_from_unknown_array_preserves_duplicate_positions(self):
        task = self.service.create()
        task = self.service.add_item(task["task_id"], 0, "hand")
        task = self.service.add_item(task["task_id"], task["revision"], "hand")
        self.assertEqual(len(task["payload"]["hand"]), 2)
        self.assertIsNone(task["payload"]["hand"][0]["cost"])

    def test_18_unknown_adapter_and_failed_result_refused(self):
        with self.assertRaises(ValidationError): self.service.create(game="pvz")
        with self.assertRaises(ValidationError): self.service.create({"ok": False})

    def test_19_renaming_card_invalidates_cached_rules(self):
        result = recognition(); result["observation"]["hand"][0].update(playable=False, card_type="诅咒", keywords=["虚无"])
        task = self.service.create(result)
        task = self.service.set_value(task["task_id"], 0, ["hand", 0, "name"], "新卡牌")
        self.assertNotIn("playable", task["payload"]["hand"][0])
        self.assertIsNone(task["payload"]["hand"][0]["cost"])

    def test_20_edit_history_copies_mutable_values(self):
        task = self.service.create(recognition())
        value = ["模糊"]
        task = self.service.set_value(task["task_id"], 0, ["uncertainties"], value)
        value.append("外部修改")
        self.assertEqual(self.service.snapshot(task["task_id"])["edits"][0]["after"], ["模糊"])

    def test_21_corrupt_saved_payload_is_not_loaded(self):
        task = self.service.create(recognition())
        path = self.root/(task["task_id"]+".json")
        value = json.loads(path.read_text(encoding="utf-8")); value["revision"] = True
        path.write_text(json.dumps(value), encoding="utf-8")
        with self.assertRaises(StorageError): ObservationService(self.root).load(task["task_id"])

    def test_22_nonboolean_confirmation_refused(self):
        task = self.service.create(recognition())
        with self.assertRaises(ValidationError): self.service.save(task["task_id"], 0, confirm="false")
        with self.assertRaises(ValidationError): self.service.save(task["task_id"], False)

    def test_23_second_view_load_does_not_roll_back_unsaved_edits(self):
        task = self.service.create(recognition())
        self.service.set_value(task["task_id"], 0, ["player", "hp"], 40)
        self.assertEqual(self.service.load(task["task_id"])["payload"]["player"]["hp"], 40)
