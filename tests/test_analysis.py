import copy
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from guanyi.ai.llm_client import LlmResult
from guanyi.app.observation_service import ObservationService
from guanyi.app.analysis_service import AnalysisService
from guanyi.core.errors import ValidationError
from test_observation_review import recognition


def proposal(**updates):
    value={"action":"play_card","card_index":0,"target_index":0,"reason":"利用当前可见手牌施压，后续效果需核对。",
           "evidence":["payload.player.energy","payload.hand.0.name"],"citations":["K1"],"cautions":[]}
    value.update(updates);return value


class Retriever:
    def search(self, name, **kwargs):
        return {"ok":True,"hits":[{"title":name,"text":f"{name}的模拟公开资料。","source":"public-rule"}]}


class Client:
    def __init__(self):self.value=proposal();self.messages=[];self.callback=None
    def chat(self,messages,**kwargs):
        self.messages.append(messages)
        if self.callback:self.callback()
        return LlmResult(ok=True,text=json.dumps(self.value,ensure_ascii=False),model="fake",finish_reason="stop")


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix="guanyi-analysis-");self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.obs=ObservationService(self.root/"obs")
        result=recognition();result.pop("image_path",None)
        task=self.obs.create(result,"run-0001");self.task=self.obs.save(task["task_id"],0,confirm=True)
        self.client=Client();self.service=AnalysisService(self.obs,self.client,Retriever(),self.root/"analysis")

    def run_job(self):return self.service.run(self.service.start(self.task["task_id"])["analysis_id"])

    def test_01_confirmed_context_checked_and_saved(self):
        job=self.run_job();self.assertEqual(job["state"],"succeeded")
        self.assertIn("第1张",job["summary"])
        self.assertEqual(job["observation_revision"],self.task["revision"])
        self.assertTrue(Path(job["saved_path"]).exists())
        content=json.loads(self.client.messages[0][1]["content"][0]["text"])
        self.assertNotIn("source",content)
        self.assertEqual(content["visual_observation"]["player"]["energy"],3)
        self.assertEqual(content["public_target_rules"][0]["allowed_target_indices"], [0])
        self.assertNotIn("requires_enemy_target", content["visual_observation"]["hand"][0])

    def test_hand_slots_and_checker_share_target_requirements(self):
        from guanyi.analysis.sts2 import Sts2AnalysisAdapter
        adapter = Sts2AnalysisAdapter()
        payload = copy.deepcopy(self.task["payload"])
        names = ["打击+", "防御＋", "飞剑回旋镖", "笨拙", "未收录的牌", "打击+", "突破", None]
        payload["hand"] = [{"name": name, "cost": 0, "upgraded": False} for name in names]
        payload["hand"][5]["playable"] = False
        payload["enemies"] = [{"hp": 0}, {"hp": 7}, {"hp": None}, {"hp": 3}]
        rules = adapter.context(payload)
        self.assertEqual([r["card_index"] for r in rules], list(range(len(names))))
        self.assertEqual([r["name"] for r in rules], names)
        self.assertEqual([r["requires_enemy_target"] for r in rules],
                         [True, False, False, False, None, True, False, None])
        options = [[1, 3], [None], [None], [], [], [], [None], []]
        self.assertEqual([r["allowed_target_indices"] for r in rules], options)
        for slot, allowed in enumerate(options):
            for target in (None, 0, 1, 2, 3, 4):
                with self.subTest(slot=slot, target=target):
                    candidate = proposal(card_index=slot, target_index=target, evidence=["payload.player.energy"])
                    self.assertEqual(adapter.check(candidate, payload, [{"id": "K1"}])["ok"],
                                     target in allowed)

    def test_02_review_input_rejected(self):
        task=self.obs.create(recognition())
        with self.assertRaises(ValidationError):self.service.start(task["task_id"])

    def test_03_insufficient_no_model_call(self):
        task=self.obs.create(game="sts2");self.task=self.obs.save(task["task_id"],0,True)
        self.assertEqual(self.run_job()["state"],"insufficient");self.assertEqual(self.client.messages,[])

    def test_04_generic_not_silently_treated_as_sts2(self):
        result=recognition();result["game_profile"]="generic"
        task=self.obs.create(result);self.task=self.obs.save(task["task_id"],0,True)
        self.assertEqual(self.run_job()["state"],"unsupported")

    def test_05_unknown_cost_blocks_candidate(self):
        t=self.obs.transition(self.task["task_id"],self.task["revision"],"review")
        t=self.obs.set_value(t["task_id"],t["revision"],["hand",0,"cost"],None)
        self.task=self.obs.save(t["task_id"],t["revision"],True)
        self.assertEqual(self.run_job()["state"],"blocked")

    def test_06_energy_insufficient_blocks(self):
        t=self.obs.transition(self.task["task_id"],self.task["revision"],"review")
        t=self.obs.set_value(t["task_id"],t["revision"],["player","energy"],0)
        self.task=self.obs.save(t["task_id"],t["revision"],True)
        self.assertEqual(self.run_job()["state"],"blocked")

    def test_07_unplayable_rule_blocks_even_user_removed_flag(self):
        t=self.obs.transition(self.task["task_id"],self.task["revision"],"review")
        t=self.obs.set_value(t["task_id"],t["revision"],["hand",0,"name"],"笨拙")
        t=self.obs.set_value(t["task_id"],t["revision"],["hand",0,"cost"],0)
        self.task=self.obs.save(t["task_id"],t["revision"],True)
        self.assertEqual(self.run_job()["state"],"blocked")

    def test_08_invalid_card_and_enemy_indices_block(self):
        for updates in ({"card_index":99},{"target_index":99},{"target_index":None}):
            self.client.value=proposal(**updates);self.assertEqual(self.run_job()["state"],"blocked")

    def test_09_unknown_citation_and_evidence_block(self):
        for updates in ({"citations":["K99"]},{"evidence":["payload.player.not_exists"]},{"evidence":[]}):
            self.client.value=proposal(**updates);self.assertEqual(self.run_job()["state"],"blocked")

    def test_10_model_abstain_and_end_turn_are_distinct(self):
        self.client.value=proposal(action="abstain",card_index=None,target_index=None,evidence=[])
        self.assertEqual(self.run_job()["state"],"abstained")
        self.client.value=proposal(action="end_turn",card_index=None,target_index=None)
        self.assertEqual(self.run_job()["state"],"succeeded")

    def test_11_duplicate_submission_refused(self):
        self.service.start(self.task["task_id"])
        with self.assertRaises(ValidationError):self.service.start(self.task["task_id"])

    def test_12_cancel_before_network(self):
        job=self.service.start(self.task["task_id"]);self.service.cancel(job["analysis_id"])
        self.assertEqual(self.service.run(job["analysis_id"])["state"],"cancelled")
        self.assertEqual(self.client.messages,[])

    def test_13_cancel_during_model_never_publishes_late_answer(self):
        job=self.service.start(self.task["task_id"])
        self.client.callback=lambda:self.service.cancel(job["analysis_id"])
        result=self.service.run(job["analysis_id"])
        self.assertEqual(result["state"],"cancelled");self.assertIsNone(result["proposal"])

    def test_14_reopened_observation_makes_response_stale(self):
        self.client.callback=lambda:self.obs.transition(self.task["task_id"],self.task["revision"],"review")
        self.assertEqual(self.run_job()["state"],"stale")

    def test_15_existing_success_invalidated_on_edit(self):
        job=self.run_job();self.obs.transition(self.task["task_id"],self.task["revision"],"review")
        self.assertEqual(self.service.snapshot(job["analysis_id"])["state"],"stale")

    def test_16_timeout_returns_without_late_storage_overwrite(self):
        self.service.timeout_s=.03;self.client.callback=lambda:time.sleep(.12)
        job=self.run_job();self.assertEqual(job["state"],"timeout")
        time.sleep(.15)
        self.assertEqual(self.service.snapshot(job["analysis_id"])["state"],"timeout")

    def test_17_missing_knowledge_stops_before_model(self):
        self.service.retriever.search=lambda *a,**kw:{"ok":False,"hits":[]}
        self.assertEqual(self.run_job()["state"],"insufficient");self.assertEqual(self.client.messages,[])

    def test_18_two_tasks_preserve_own_revision_and_run(self):
        other=self.obs.create({**recognition(),"image_path":None},"run-0002");other=self.obs.save(other["task_id"],0,True)
        first=self.service.start(self.task["task_id"]);second=self.service.start(other["task_id"])
        b=self.service.run(second["analysis_id"]);a=self.service.run(first["analysis_id"])
        self.assertEqual((a["run_id"],b["run_id"]),("run-0001","run-0002"))

    def test_19_zero_cost_self_target_supported(self):
        t=self.obs.transition(self.task["task_id"],self.task["revision"],"review")
        t=self.obs.set_value(t["task_id"],t["revision"],["hand",0,"name"],"防御")
        t=self.obs.set_value(t["task_id"],t["revision"],["hand",0,"cost"],0)
        self.task=self.obs.save(t["task_id"],t["revision"],True)
        self.client.value=proposal(target_index=None)
        self.assertEqual(self.run_job()["state"],"succeeded")

    def test_20_unknown_card_rules_and_dead_target_blocked(self):
        from guanyi.analysis.sts2 import Sts2AnalysisAdapter
        payload=copy.deepcopy(self.task["payload"]);payload["hand"][0]["name"]="不存在的卡"
        adapter=Sts2AnalysisAdapter()
        self.assertFalse(adapter.check(proposal(),payload,[{"id":"K1"}])["ok"])
        payload["hand"][0]["name"]="打击";payload["enemies"][0]["hp"]=0
        self.assertFalse(adapter.check(proposal(),payload,[{"id":"K1"}])["ok"])

    def test_21_bracket_paths_supported_without_evaluating_code(self):
        from guanyi.analysis.sts2 import known_path
        self.assertTrue(known_path(self.task["payload"],"payload.hand[0].cost"))
        self.assertTrue(known_path(self.task["payload"],"payload.hand.0.cost"))
        for value in ("payload.hand[-1].cost","__import__('os')","payload.hand[999].cost"):
            self.assertFalse(known_path(self.task["payload"],value))

    def test_22_image_hash_mismatch_prevents_upload(self):
        from PIL import Image
        image=self.root/"image.png";Image.new("RGB",(200,200),"#456789").save(image)
        result=recognition();result["image_path"]=str(image);result["image"]={"submitted_sha256":"wrong"}
        t=self.obs.create(result);self.task=self.obs.save(t["task_id"],0,True)
        self.assertEqual(self.run_job()["error"]["code"],"image_changed")
        self.assertEqual(self.client.messages,[])

    def test_23_snapshot_cannot_mutate_proposal(self):
        job=self.run_job();job["proposal"]["card_index"]=90
        self.assertEqual(self.service.snapshot(job["analysis_id"])["proposal"]["card_index"],0)

    def test_corrected_status_does_not_reintroduce_raw_unknown(self):
        from guanyi.analysis.sts2 import Sts2AnalysisAdapter
        payload = copy.deepcopy(self.task["payload"])
        payload["player"]["statuses"] = [{"name":"薪火之源","amount":1}]
        payload["uncertainties"] = ["玩家第二个和第三个状态图标名称未知", "敌人名称待核对"]
        edits = [{"action":"set","path":["player","statuses",0,"name"]}]
        reviewed = Sts2AnalysisAdapter().reviewed_payload(payload, edits)
        self.assertEqual(reviewed["uncertainties"], ["敌人名称待核对"])
        self.assertEqual(len(payload["uncertainties"]), 2)
        payload["player"]["statuses"][0]["name"] = None
        self.assertEqual(Sts2AnalysisAdapter().reviewed_payload(payload, edits), payload)

    def test_card_lookup_excludes_similarly_named_cards(self):
        self.service.retriever = None
        payload = copy.deepcopy(self.task["payload"])
        payload["hand"] = [{"name":"打击"}]
        payload["player"]["statuses"] = [{"name":"薪火之源","amount":1}]
        payload["enemies"] = [
            {"name":"偷窃草蜢","hp":33,"max_hp":79,"statuses":[{"name":"逃脱大师","amount":1}]},
            {"name":"外骨骼虫","hp":16,"max_hp":24,"statuses":[]},
            {"name":"外骨骼虫","hp":25,"max_hp":25,"statuses":[]},
            {"name":None,"hp":10,"max_hp":20,"statuses":[]},
        ]
        sources = self.service._sources(payload)
        titles = [s["title"] for s in sources]
        self.assertIn("【打击】STRIKE_IRONCLAD", titles)
        self.assertIn("【偷窃草蜢】THIEVING_HOPPER", titles)
        self.assertIn("【外骨骼虫】EXOSKELETON", titles)
        self.assertIn("【薪火之源】PYRE", titles)
        self.assertIn("【逃脱大师】ESCAPE_ARTIST", titles)
        self.assertEqual(sum("外骨骼虫" in t for t in titles), 1)
        self.assertFalse(any("完美打击" in title for title in titles))
        hopper = next(s["text"] for s in sources if "偷窃草蜢" in s["title"])
        self.assertIn("出招规律", hopper)
        self.assertIn("逃跑", hopper)

    def test_enemy_move_knowledge_not_injected_into_vision_prompts(self):
        from types import SimpleNamespace
        from guanyi.vision.prompts import build_messages
        frame = SimpleNamespace(data_uri="data:image/png;base64,AA==", png=b"")
        for local in (True, False):
            msgs = build_messages(frame, game="sts2", local=local, include_hand_crop=False)
            blob = json.dumps(msgs, ensure_ascii=False)
            self.assertNotIn("出招规律", blob)
            self.assertNotIn("帽子戏法", blob)

    def test_unavailable_local_service_gives_startup_hint(self):
        from unittest.mock import patch
        with patch("urllib.request.OpenerDirector.open", side_effect=ConnectionRefusedError()):
            job = self.service.run(self.service.start(self.task["task_id"], "local")["analysis_id"])
        self.assertEqual(job["state"], "failed")
        self.assertIn("llama-server", job["summary"])
        self.assertEqual(self.client.messages, [])
