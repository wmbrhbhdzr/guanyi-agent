import copy
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from guanyi.ai.llm_client import LlmResult
from guanyi.analysis.sts2 import CARD_SECTION, Sts2AnalysisAdapter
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


class SingleHitTests(unittest.TestCase):
    """Synthetic confirmed positions and the checked-in rules; no gameplay files."""

    def setUp(self):
        self.adapter = Sts2AnalysisAdapter()
        self.payload = recognition()["observation"]
        self.payload["player"]["statuses"] = [{"name": "力量", "amount": 2}]
        self.payload["hand"].append({"name": "愤怒+", "cost": 0, "upgraded": True})
        self.payload["enemies"][0].update(name="外骨骼虫", hp=4, block=0, statuses=[
            {"name": "难以杀灭", "amount": 9}, {"name": "力量", "amount": 7}])
        self.sources = AnalysisService(None, client=object())._sources(self.payload)
        self.ids = {s["title"]: s["id"] for s in self.sources}
        self.refs = [self.ids[t] for t in ("【愤怒】ANGER", "【力量】STRENGTH", "【难以杀灭】HARD_TO_KILL")]

    def check(self, **changes):
        slot, target = changes.get("card_index", 1), changes.get("target_index", 0)
        candidate = proposal(card_index=slot, target_index=target, citations=self.refs,
                             evidence=[f"payload.hand[{slot}].name", f"payload.enemies[{target}].hp"])
        candidate.update(changes)
        return self.adapter.check(candidate, self.payload, self.sources)

    def test_same_action_distinguishes_damage_cap_from_remaining_hp(self):
        wrong = "使用【愤怒+】可造成8点伤害，扣除减伤后剩余4点伤害将直接斩杀该敌人。"
        # Even with every relevant citation, the old explanation must be rejected.
        rejected = self.check(reason=wrong)
        self.assertFalse(rejected["ok"])
        self.assertTrue(rejected["basic_ok"])
        self.assertEqual(rejected["reason_check"]["status"], "blocked")
        reason = "优先处理即将攻击的残血敌人，这张牌不消耗能量。"
        # The HP field supports low health, not the claim that this enemy will attack.
        missing = self.check(reason=reason)
        self.assertTrue(missing["basic_ok"])
        self.assertFalse(missing["ok"])
        self.assertIn("攻击敌人", missing["errors"][0])
        good = self.check(reason=reason, evidence=["payload.hand[1].name", "payload.hand[1].cost",
                                                  "payload.enemies[0].hp", "payload.enemies[0].intent"])
        self.assertTrue(good["ok"])
        hit = good["reason_check"]["estimate"]
        self.assertEqual([hit[k] for k in ("base", "player_strength", "before_cap", "cap", "damage",
                                           "hp_before", "hp_loss", "hp_after")], [8, 2, 10, 9, 9, 4, 4, 0])
        self.assertCountEqual(hit["citations"], self.refs)
        self.assertEqual(rejected["reason_check"]["estimate"], hit)

    def test_only_the_estimated_hit_can_support_a_numeric_reason(self):
        # Printed 8, plus 2 strength, capped at 9, only 4 HP remaining.
        reason = "利用升级后的愤怒+造成9点伤害。"
        result = self.check(reason=reason)
        self.assertTrue(result["ok"])
        self.assertIn("估算", result["reason_check"]["checked_reason"])
        self.assertTrue(self.check(reason="造成 9 点伤害")["ok"])
        for n in (8, 10, 4):
            self.assertFalse(self.check(reason=reason.replace("9", str(n)))["ok"])
        for bad in ("直接斩杀，" + reason, "造成3点伤害，再" + reason, reason + "还能斩杀。",
                    "敌人造成9点伤害。", "针对攻击意图施压，" + reason):
            self.assertFalse(self.check(reason=bad)["ok"], bad)
        self.assertFalse(self.check(reason=reason, cautions=["必定击杀"])["ok"])
        self.assertFalse(self.check(reason=reason, citations=self.refs[:-1])["ok"])
        self.payload["enemies"][0]["block"] = 2
        self.assertFalse(self.check(reason=reason)["ok"])

    def test_short_finish_claims_use_the_selected_hit_and_publish_only_an_estimate(self):
        for reason in ("直接造成斩杀。", "可以直接击杀该目标。", "优先针对外骨骼虫的极低血量施压，直接造成斩杀。",
                       "优先针对血量极低的目标施压，利用其4点血量特性实现快速击杀。",
                       "目标只剩4点生命，可以击杀。", "优先击杀残血的外骨骼虫。", "愤怒+可直接斩杀。"):
            with self.subTest(reason=reason):
                result = self.check(reason=reason)
                self.assertTrue(result["ok"], result["errors"])
                checked = result["reason_check"]["checked_reason"]
                self.assertIn("估算", checked)
                self.assertIn("9 点伤害", checked)
                self.assertIn("4 点生命", checked)
                self.assertNotIn("击杀", checked)
                self.assertNotIn("斩杀", checked)

    def test_finish_is_not_permission_to_ignore_other_claims(self):
        for reason in ("利用其9点血量特性实现快速击杀。", "目标只剩5点生命，可以击杀。",
                       "直接击杀所有敌人。", "敌人直接击杀玩家。", "必定击杀。", "无法直接击杀。",
                       "优先击杀其他敌人。", "优先击杀所有目标。", "打击可直接斩杀。", "优先击杀5血目标。",
                       "优先针对其他敌人施压，直接造成斩杀。", "造成4点伤害，直接斩杀。",
                       "造成九点伤害实现快速击杀。", "直接斩杀后抽一张牌。", "直接斩杀，再击杀。"):
            with self.subTest(reason=reason):
                result = self.check(reason=reason)
                self.assertFalse(result["ok"])
                self.assertIsNone(result["reason_check"]["checked_reason"])
        for option in (dict(cautions=["可以击杀"]), dict(citations=self.refs[:-1]),
                       dict(evidence=["payload.enemies[1].hp"]), dict(citations=["K999"])):
            self.assertFalse(self.check(reason="可以直接击杀。", **option)["ok"])
        self.payload["enemies"][0]["hp"] = 10
        result = self.check(reason="直接造成斩杀。")
        self.assertFalse(result["ok"])
        self.assertIn("剩余 1 点生命", result["errors"][0])

    def test_cap_is_not_a_subtraction_and_cannot_raise_a_smaller_hit(self):
        enemy = self.payload["enemies"][0]
        enemy["hp"] = 19
        for strength, cap, damage in ((0, 9, 8), (2, 9, 9), (2, 7, 7)):
            with self.subTest(strength=strength, cap=cap):
                self.payload["player"]["statuses"] = [{"name": "力量", "amount": strength}] if strength else []
                enemy["statuses"][0]["amount"] = cap
                hit = self.check()["reason_check"]["estimate"]
                self.assertEqual((hit["damage"], hit["hp_loss"], hit["hp_after"]), (damage, damage, 19-damage))
                self.assertFalse(self.check(reason="优先击杀该目标。")["ok"])
        enemy["statuses"] = []  # No cap observed. Do not copy the monster's initial status.
        hit = self.check()["reason_check"]["estimate"]
        self.assertIsNone(hit["cap"])
        self.assertEqual(hit["damage"], 10)
        self.assertNotIn(self.refs[2], hit["citations"])

    def test_duplicate_cards_and_targets_use_the_exact_slot_and_confirmed_upgrade(self):
        self.payload["hand"].append({"name": "愤怒", "cost": 0, "upgraded": False})
        self.payload["enemies"].append({**self.payload["enemies"][0], "hp": 19})
        rows = self.adapter.context(self.payload, self.sources)
        line = rows[2]["single_hits"][1]["calculation"]
        self.assertIn("基础6＋玩家力量2＝8", line)
        self.assertIn("剩余11 HP", line)
        self.assertTrue(self.check(card_index=2, target_index=1, reason=line)["ok"])
        for changes in ({"card_index": 1, "target_index": 1}, {"card_index": 2, "target_index": 0}):
            self.assertFalse(self.check(reason=line, **changes)["ok"])
        self.assertFalse(self.check(reason=line.replace("11 HP", "10 HP"), card_index=2, target_index=1)["ok"])

    def test_unknown_inputs_never_imply_a_kill(self):
        original = self.payload
        service = AnalysisService(None, client=object())
        for owner, field, value in (
            ("card", "upgraded", None), ("card", "upgraded", False),
            ("card", "name", "双重打击"), ("card", "name", "完美打击"),
            ("player", "statuses", None), ("player", "statuses", [{"name": "力量", "amount": None}]),
            ("player", "statuses", [{"name": "虚弱", "amount": 1}]),
            ("enemy", "block", None), ("enemy", "block", 1), ("enemy", "name", None),
            ("enemy", "statuses", None), ("enemy", "statuses", [{"name": None, "amount": 3}]),
            ("enemy", "statuses", [{"name": "难以杀灭", "amount": None}]),
            ("enemy", "statuses", [{"name": "易伤", "amount": 1}]),
        ):
            with self.subTest(owner=owner, field=field, value=value):
                self.payload = copy.deepcopy(original)
                owners = {"card": self.payload["hand"][1], "player": self.payload["player"],
                          "enemy": self.payload["enemies"][0]}
                owners[owner][field] = value
                # Rebind references when substituting a different card. Missing
                # calculations should not be confused with a wrong card citation.
                self.sources = service._sources(self.payload)
                self.refs = [s["id"] for s in self.sources if s["section"] == CARD_SECTION]
                self.assertNotIn("single_hits", self.adapter.context(self.payload, self.sources)[1])
                result = self.check()
                self.assertTrue(result["ok"])
                self.assertEqual(result["reason_check"]["status"], "unavailable")
                self.assertIsNone(result["reason_check"]["estimate"])
                self.assertFalse(self.check(reason="可以直接斩杀。")["ok"])

    def test_retrieved_rules_and_references_are_both_required(self):
        self.assertFalse(self.check(citations=self.refs[:1])["ok"])
        self.assertFalse(self.check(reason="利用敌方力量加成进行攻击。")["ok"])
        self.assertFalse(self.check(cautions=["扣除减伤后剩余4点伤害"])["ok"])
        for source in self.sources:
            if source["id"] in self.refs:
                with self.subTest(rule=source["title"]):
                    text = source["text"]
                    source["text"] = "标题仍在，但效果未命中。"
                    self.assertIsNone(self.check()["reason_check"]["estimate"])
                    source["text"] = text
        # Source numbering only has meaning within this exact request.
        for source in self.sources:
            source["id"] += "0"
        new_refs = [ref+"0" for ref in self.refs]
        result = self.check(citations=new_refs)
        self.assertTrue(result["ok"])
        self.assertCountEqual(result["reason_check"]["estimate"]["citations"], new_refs)

    def test_cap_uses_reviewed_power_not_the_monster_initial_value_or_identity(self):
        enemy = self.payload["enemies"][0]
        monster_ref = self.ids["【外骨骼虫】EXOSKELETON"]
        self.assertFalse(self.check(citations=self.refs[:2]+[monster_ref])["ok"])
        self.sources = [s for s in self.sources if s["id"] != self.refs[2]]
        self.assertIsNone(self.check(citations=self.refs[:2])["reason_check"]["estimate"])
        enemy["name"] = "另一个已确认目标"
        enemy["statuses"][0]["amount"] = 5
        self.sources = AnalysisService(None, client=object())._sources(self.payload)
        self.refs = [s["id"] for s in self.sources if s["title"] in
                     ("【愤怒】ANGER", "【力量】STRENGTH", "【难以杀灭】HARD_TO_KILL")]
        check = self.check()
        self.assertTrue(check["ok"])
        self.assertEqual(check["reason_check"]["estimate"]["damage"], 5)

    def test_ineligible_actions_do_not_get_estimates(self):
        for field, value in (("cost", 99), ("playable", False)):
            with self.subTest(field=field):
                card = self.payload["hand"][1]
                card[field] = value
                result = self.check()
                self.assertFalse(result["basic_ok"])
                self.assertIsNone(result["reason_check"]["estimate"])
                self.assertNotIn("single_hits", self.adapter.context(self.payload, self.sources)[1])
                card["cost"] = 0
        self.payload["enemies"][0]["hp"] = 0
        self.assertNotIn("single_hits", self.adapter.context(self.payload, self.sources)[0])

    def test_same_basis_in_both_backends_and_raw_rejected_candidate_preserved(self):
        with tempfile.TemporaryDirectory() as root:
            obs = ObservationService(Path(root)/"obs")
            task = obs.create({**recognition(), "observation": self.payload, "image_path": None})
            oid = task["task_id"]
            obs.save(oid, 0, confirm=True)
            client = Client()
            svc = AnalysisService(obs, client, local_client=client, out_dir=Path(root)/"analysis")
            client.value = proposal(card_index=1, reason="扣除减伤后剩余4点伤害。", citations=self.refs[:1],
                                    evidence=["payload.hand[1].name"])
            job = svc.run(svc.start(oid, "local")["analysis_id"])
            self.assertEqual(job["state"], "blocked")
            self.assertIsNone(job["proposal"])
            self.assertIn("动作通过基础检查", job["summary"])
            self.assertNotIn(client.value["reason"], job["summary"])
            saved = json.loads(Path(job["saved_path"]).read_text(encoding="utf-8"))
            self.assertEqual(json.loads(saved["raw_response"]), client.value)
            self.assertEqual(saved["candidate"], client.value)
            client.value.update(reason="优先击杀正在攻击的低血量目标。", citations=self.refs)
            good = svc.run(svc.start(oid, "cloud")["analysis_id"])
            self.assertEqual(good["state"], "succeeded")
            self.assertEqual(client.messages[0], client.messages[1])
            content = json.loads(client.messages[0][1]["content"][0]["text"])
            self.assertEqual(content["visual_observation"], self.payload)
            row = content["public_target_rules"][1]["single_hits"][0]
            self.assertCountEqual(row["citations"], self.refs)
            for result in (job, good):
                self.assertIn(row["calculation"], result["summary"])
                self.assertIn("假设无其他修正", result["summary"])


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
        adapter = Sts2AnalysisAdapter()
        payload = copy.deepcopy(self.task["payload"])
        names = ["打击+", "防御＋", "飞剑回旋镖", "笨拙", "未收录的牌", "打击+", "突破", None]
        payload["hand"] = [{"name": name, "cost": 0, "upgraded": False} for name in names]
        payload["hand"][5]["playable"] = False
        payload["enemies"] = [{"hp": 0}, {"hp": 7}, {"hp": None}, {"hp": 3}]
        sources = AnalysisService(None, client=object())._sources(payload)
        rules = adapter.context(payload, sources)
        self.assertEqual([r["card_index"] for r in rules], list(range(len(names))))
        self.assertEqual([r["name"] for r in rules], names)
        self.assertEqual([r["requires_enemy_target"] for r in rules],
                         [True, False, False, False, None, True, False, None])
        options = [[1, 3], [None], [None], [], [], [], [None], []]
        self.assertEqual([r["allowed_target_indices"] for r in rules], options)
        for slot, allowed in enumerate(options):
            for target in (None, 0, 1, 2, 3, 4):
                with self.subTest(slot=slot, target=target):
                    ref = rules[slot]["card_source_id"]
                    candidate = proposal(card_index=slot, target_index=target, evidence=["payload.player.energy"],
                                         citations=[ref] if ref else [])
                    self.assertEqual(adapter.check(candidate, payload, sources)["ok"],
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

    def test_text_only_cloud_does_not_read_or_send_the_confirmed_screenshot(self):
        result = recognition()
        result["image_path"] = str(self.root / "not-read.png")
        task = self.obs.create(result)
        task = self.obs.save(task["task_id"], 0, True)
        self.service.attach_image = False
        job = self.service.start(task["task_id"])
        self.service.attach_image = True  # the queued job must keep its own choice
        reply = self.service.run(job["analysis_id"])
        self.assertEqual(reply["state"], "succeeded")
        self.assertEqual(reply["image_status"], "confirmed_text_only")
        content = self.client.messages[0][1]["content"]
        self.assertIsInstance(content, str)
        self.assertNotIn("image_url", content)
        self.assertNotIn("not-read.png", content)
        self.assertEqual(json.loads(content)["visual_observation"]["player"]["energy"], 3)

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
