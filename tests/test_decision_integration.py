import copy
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from guanyi.app.observation_service import ObservationService
from guanyi.app.analysis_service import AnalysisService
from guanyi.app.decision_record_service import DecisionRecordService
from guanyi.app.service import SessionService
from guanyi.app.logging_setup import reset_loggers
from guanyi.data.store import JsonlStore
from guanyi.core.models import DecisionPoint
from guanyi.core.errors import ValidationError, DuplicateError, StorageError
from test_observation_review import recognition
from test_analysis import Client, Retriever


class IntegratedRecordingTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix="guanyi-decision-");self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.obs=ObservationService(self.root/"obs")
        self.sessions=SessionService(JsonlStore(self.root/"runs"));self.addCleanup(reset_loggers)
        self.sessions.start_run("run-test");self.sessions.start_run("run-other")
        self.analyses=AnalysisService(self.obs,Client(),Retriever(),self.root/"analysis")
        self.records=DecisionRecordService(self.obs,self.analyses,self.sessions)
        r=recognition();r["image_path"]=None
        t=self.obs.create(r,"run-test");self.task=self.obs.save(t["task_id"],0,True)
        self.job=self.analyses.run(self.analyses.start(self.task["task_id"])["analysis_id"])
        self.action={"action_type":"play_card","card_index":0,"target_index":0}

    def save(self,**values):
        args=dict(observation_id=self.task["task_id"],revision=self.task["revision"],run_id="run-test",turn=2,
                  action=self.action,analysis_id=self.job["analysis_id"])
        args.update(values);return self.records.save(**args)

    def test_01_complete_record_roundtrip_with_provenance(self):
        response=self.save(result={"hp_delta":-3,"enemy_hp_delta":-6})
        p=self.sessions.get_decisions("run-test")[0]
        self.assertTrue(p.is_consistent);self.assertEqual(p.result["target_index"],0)
        self.assertEqual(p.integration["observation"]["revision"],self.task["revision"])
        self.assertEqual(p.integration["analysis"]["analysis_id"],self.job["analysis_id"])
        self.assertEqual(DecisionPoint.from_dict(p.to_dict()).integration,p.integration)

    def test_02_same_retry_no_duplicate(self):
        first=self.save();second=self.save()
        self.assertFalse(first["reused"]);self.assertTrue(second["reused"])
        self.assertEqual(len(self.sessions.get_decisions("run-test")),1)

    def test_03_changed_retry_rejected(self):
        self.save()
        with self.assertRaises(DuplicateError):self.save(result={"note":"changed"})

    def test_04_wrong_run_binding_rejected(self):
        with self.assertRaises(ValidationError):self.save(run_id="run-other")

    def test_05_no_analysis_does_not_invent_baseline(self):
        self.save(analysis_id=None)
        p=self.sessions.get_decisions("run-test")[0]
        self.assertIsNone(p.suggestion_action);self.assertFalse(p.is_comparable())
        self.assertEqual(p.model_meta["source"],"manual_observation")

    def test_06_adopt_requires_successful_suggestion(self):
        with self.assertRaises(ValidationError):self.save(analysis_id=None,adopt=True)
        response=self.save(adopt=True,action=None)
        self.assertTrue(response["decision"]["is_consistent"])

    def test_07_unknown_or_invalid_turn_refused(self):
        for turn in (None,0,True,"2"):
            with self.assertRaises(ValidationError):self.save(turn=turn)

    def test_08_two_observations_same_turn_are_distinct(self):
        self.save()
        r=recognition();r["image_path"]=None;t=self.obs.create(r,"run-test");t=self.obs.save(t["task_id"],0,True)
        self.records.save(t["task_id"],t["revision"],"run-test",2,self.action)
        points=self.sessions.get_decisions("run-test")
        self.assertEqual([p.seq for p in points],[1,2]);self.assertEqual([p.turn for p in points],[2,2])

    def test_09_different_enemy_target_not_consistent(self):
        p=self.sessions.get_decisions("run-test")
        t=self.obs.transition(self.task["task_id"],self.task["revision"],"review")
        t=self.obs.add_item(t["task_id"],t["revision"],"enemies")
        self.task=self.obs.save(t["task_id"],t["revision"],True)
        self.job=self.analyses.run(self.analyses.start(self.task["task_id"])["analysis_id"])
        response=self.save(action={**self.action,"target_index":1})
        self.assertFalse(response["decision"]["is_consistent"])

    def test_10_duplicate_card_different_position_not_consistent(self):
        t=self.obs.transition(self.task["task_id"],self.task["revision"],"review")
        t=self.obs.add_item(t["task_id"],t["revision"],"hand")
        t=self.obs.set_value(t["task_id"],t["revision"],["hand",1,"name"],"打击")
        self.task=self.obs.save(t["task_id"],t["revision"],True)
        self.job=self.analyses.run(self.analyses.start(self.task["task_id"])["analysis_id"])
        self.assertFalse(self.save(action={**self.action,"card_index":1})["decision"]["is_consistent"])

    def test_11_failed_analysis_can_record_own_action_not_adopt(self):
        self.analyses.client.value["card_index"]=99
        self.job=self.analyses.run(self.analyses.start(self.task["task_id"])["analysis_id"])
        with self.assertRaises(ValidationError):self.save(adopt=True)
        self.assertIsNone(self.save()["decision"]["suggestion_action"])

    def test_12_unconfirmed_or_stale_not_written(self):
        self.obs.transition(self.task["task_id"],self.task["revision"],"review")
        with self.assertRaises(ValidationError):self.save()
        self.assertEqual(self.sessions.get_decisions("run-test"),[])

    def test_13_result_unknown_stays_absent_and_zero_is_preserved(self):
        result=self.save(result={"hp_delta":0})["decision"]["result"]
        self.assertEqual(result["hp_delta"],0);self.assertNotIn("enemy_hp_delta",result)

    def test_14_result_validation_and_target_clarity(self):
        for result in ({"hp_delta":True},{"hp_delta":"-3"},{"other":2}):
            with self.assertRaises(ValidationError):self.save(result=result)
        with self.assertRaises(ValidationError):
            self.save(action={"action_type":"end_turn","card_index":None,"target_index":None},result={"enemy_hp_delta":-1})

    def test_15_saved_report_has_actual_targets_and_no_false_accuracy(self):
        self.save(analysis_id=None)
        result=self.sessions.build_report("run-test");text=Path(result["path"]).read_text(encoding="utf-8")
        self.assertIn("无建议",text);self.assertIn("画面、分析与记录来源",text)
        self.assertIn("第1张",text);self.assertIn("敌人1",text)
        self.assertIn(self.task["task_id"],text)
        self.assertEqual(result["summary"]["comparable_count"],0)

    def test_16_atomic_write_failure_can_retry(self):
        with patch("guanyi.data.store.os.replace",side_effect=OSError("failed")):
            with self.assertRaises(StorageError):self.save()
        self.assertEqual(self.sessions.get_decisions("run-test"),[])
        self.assertTrue(self.save()["ok"])

    def test_17_unbound_same_observation_cannot_move_run_on_retry(self):
        r=recognition();r["image_path"]=None;t=self.obs.create(r);t=self.obs.save(t["task_id"],0,True)
        self.records.save(t["task_id"],t["revision"],"run-test",2,self.action)
        with self.assertRaises(DuplicateError):self.records.save(t["task_id"],t["revision"],"run-other",2,self.action)

    def test_18_corrupted_existing_file_blocks_blind_retry(self):
        self.sessions.store.decisions_file("run-test").write_text('{broken}\n',encoding="utf-8")
        with self.assertRaises(StorageError):self.save()

    def test_19_analysis_from_other_observation_rejected(self):
        r=recognition();r["image_path"]=None;t=self.obs.create(r);t=self.obs.save(t["task_id"],0,True)
        j=self.analyses.run(self.analyses.start(t["task_id"])["analysis_id"])
        with self.assertRaises(ValidationError):self.save(analysis_id=j["analysis_id"])

    def test_20_actual_action_is_reported_not_proven_legal(self):
        self.save(action={"action_type":"end_turn","card_index":None,"target_index":None})
        p=self.sessions.get_decisions("run-test")[0]
        self.assertFalse(p.is_consistent);self.assertTrue(p.integration["player_reported"])

    def test_21_concurrent_retries_write_one_record(self):
        responses=[];errors=[]
        def save():
            try:responses.append(self.save())
            except Exception as exc:errors.append(exc)
        threads=[threading.Thread(target=save) for _ in range(3)]
        for t in threads:t.start()
        for t in threads:t.join()
        self.assertFalse(errors);self.assertEqual(len(responses),3)
        self.assertEqual(len(self.sessions.get_decisions("run-test")),1)

    def test_22_image_copied_as_durable_record_evidence(self):
        from PIL import Image
        image=self.root/"source.png";Image.new("RGB",(200,200),"#456789").save(image)
        r=recognition();r["image_path"]=str(image)
        t=self.obs.create(r,"run-test");self.task=self.obs.save(t["task_id"],0,True)
        response=self.save(analysis_id=None)
        evidence=response["decision"]["integration"]["image_evidence"]
        self.assertTrue(Path(evidence["path"]).exists())
        image.unlink();self.assertTrue(Path(evidence["path"]).exists())

    def test_23_old_decision_files_still_read(self):
        r=self.save()["decision"];r.pop("integration")
        self.assertEqual(DecisionPoint.from_dict(r).integration,{})

    def test_24_stats_ignore_no_advice_records(self):
        from guanyi.agent.tools import build_registry
        self.save(analysis_id=None)
        stats=build_registry(service=self.sessions).call("compute_stats",{"run_id":"run-test"})
        self.assertEqual(stats["comparable_count"],0);self.assertEqual(stats["inconsistent_turns"],[])

    def test_25_x_cost_not_replaced_with_one(self):
        t=self.obs.transition(self.task["task_id"],self.task["revision"],"review")
        t=self.obs.set_value(t["task_id"],t["revision"],["hand",0,"cost"],"X")
        self.task=self.obs.save(t["task_id"],t["revision"],True)
        action=self.save(analysis_id=None)["decision"]["player_action"]
        self.assertEqual(action["observed_cost"],"X");self.assertIsNone(action["energy_cost"])

    def test_26_empty_nondict_result_rejected(self):
        with self.assertRaises(ValidationError):self.save(result=[])

    def test_27_retry_after_write_acknowledgement_lost(self):
        original=self.sessions.store.append_integrated_once
        def write_then_fail(point):
            original(point)
            raise StorageError("写入已发生但调用方没有收到成功")
        with patch.object(self.sessions.store,"append_integrated_once",side_effect=write_then_fail):
            with self.assertRaises(StorageError):self.save()
        self.assertTrue(self.save()["reused"])
        self.assertEqual(len(self.sessions.get_decisions("run-test")),1)

    def test_28_running_analysis_cannot_be_recorded_as_finished(self):
        queued=self.analyses.start(self.task["task_id"])
        with self.assertRaises(ValidationError):self.save(analysis_id=queued["analysis_id"])

    def test_29_manual_note_does_not_break_markdown_table(self):
        self.save(result={"note":"A|B\n下一行"})
        result=self.sessions.build_report("run-test")
        text=Path(result["path"]).read_text(encoding="utf-8")
        table=[line for line in text.splitlines() if line.startswith("| 2 |")]
        self.assertEqual(len(table),1);self.assertIn("A／B；下一行",table[0])

    def test_30_refreshed_service_can_read_saved_snapshots(self):
        self.save()
        sessions=SessionService(JsonlStore(self.root/"runs"))
        point=sessions.get_decisions("run-test")[0]
        self.assertEqual(point.integration["analysis"]["proposal"]["card_index"],0)
        self.assertEqual(point.integration["observation"]["task_id"],self.task["task_id"])
