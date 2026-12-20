"""Confirmed-position knowledge: local files, synthetic positions, no model calls."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from guanyi.ai.llamacpp import request_format
from guanyi.analysis.sts2 import CARD_SECTION, Sts2AnalysisAdapter, tactical_summary
from guanyi.app.analysis_service import MAX_SOURCES, AnalysisService
from guanyi.app.observation_service import ObservationService
from guanyi.core.errors import ValidationError
from guanyi.knowledge import Chunk, Retriever, sts2_cards
from scripts import build_kb
from test_analysis import Client, proposal
from test_observation_review import recognition


class DecisionKnowledgeTests(unittest.TestCase):
    def test_ritual_condition_survives_both_card_snapshots_and_kb_rebuild(self):
        raw = dict(id="FORGOTTEN_RITUAL", name="被遗忘的仪式", cost=1, target="Self",
                   type="技能", rarity="罕见", color="ironclad", keywords=["消耗"], energy_gain=3)
        self.payload["hand"] = [dict(name="被遗忘的仪式", cost=1, upgraded=False),
                                dict(name="受伤", cost=None, upgraded=None, cost_marked=False)]
        sources = self.service._sources(self.payload)
        rules = self.adapter.context(self.payload, sources)
        self.assertEqual(rules[0]["allowed_target_indices"], [None])
        self.assertTrue(rules[1]["unplayable"])
        self.assertIn("不能被打出", sources[1]["text"])
        for prefix in ("", "如果你在本回合[gold]消耗过[/gold]卡牌，则"):
            text = sts2_cards.card_block(dict(raw, description=prefix+"获得[energy:3]。",
                                              upgrade_description=prefix+"获得[energy:4]。"))
            self.assertIn(sources[0]["text"], text)
            self.assertEqual(text.count("本回合消耗过卡牌"), 2)
            self.assertNotIn("- 数值：获得能量", text)

    def setUp(self):
        self.service = AnalysisService(None, client=object())
        self.adapter = Sts2AnalysisAdapter()
        self.payload = recognition()["observation"]
        self.payload["hand"].extend([
            {"name": "燃烧＋", "cost": 1, "upgraded": True},
            {"name": "笨拙", "cost": None, "upgraded": False},
        ])
        self.payload["enemies"][0].update(name="偷窃草蜢", intent="逃跑", intent_damage=None,
            intent_hits=None, statuses=[{"name": "逃脱大师", "amount": 1}, {"name": "顺走", "amount": None},
                                      {"name": "振翅", "amount": 3}, {"name": "易伤", "amount": 1}])

    def test_both_backends_receive_same_effects_and_target_rules_without_mutating_pixels(self):
        with tempfile.TemporaryDirectory() as root:
            obs = ObservationService(Path(root)/"obs")
            task = obs.create({**recognition(), "observation": self.payload, "image_path": None})
            oid = task["task_id"]
            client = Client()
            service = AnalysisService(obs, client, local_client=client, out_dir=Path(root)/"jobs")
            with self.assertRaises(ValidationError):
                service.inspect_knowledge(oid)
            obs.save(oid, 0, confirm=True)
            confirmed = obs.confirmed_input(oid)
            preview = service.inspect_knowledge(oid)
            self.assertFalse(service.out_dir.exists())
            self.assertFalse(client.messages)
            self.assertEqual(preview["source_gaps"], [])
            sources = preview["sources"]
            ids = {s["title"]:s["id"] for s in sources}
            reference = ids["【燃烧】INFLAME"]
            client.value = proposal(card_index=1, target_index=None, citations=[reference],
                                    evidence=["payload.hand[1].name"], reason="先强化后续攻击。")
            for backend in ("local", "cloud"):
                job = service.run(service.start(oid, backend)["analysis_id"])
                self.assertEqual(job["state"], "succeeded", job.get("summary"))
                self.assertEqual(job["observation_revision"], confirmed["revision"])
                content = json.loads(client.messages[-1][1]["content"][0]["text"])
                self.assertEqual(content["knowledge"], job["sources"])
                self.assertEqual(content["knowledge"], sources)
                self.assertEqual(content["tactics"], preview["tactics"])
                self.assertEqual(content["tactics"], job["tactics"])
                self.assertNotIn("已知攻击意图合计", job["tactics"])
                self.assertIn("敌人1「振翅」，当前值 3", job["summary"])
                self.assertEqual(job["candidate"]["citations"], [reference])
                self.assertNotIn("source_gaps", content)
                self.assertEqual(content["visual_observation"], confirmed["payload"])
                rules = content["public_target_rules"]
                self.assertEqual(rules, preview["public_target_rules"])
                self.assertEqual(rules[1]["card_source_id"], reference)
                self.assertEqual([r["allowed_target_indices"] for r in rules], [[0], [None], []])
                self.assertNotIn("single_hits", rules[0])
                texts = {s["title"]: s["text"] for s in job["sources"]}
                self.assertIn("获得3点力量", texts["【燃烧】INFLAME"])
                self.assertIn("虚无", texts["【笨拙】CLUMSY"])
                self.assertIn("取回", texts["【顺走】SWIPE"])
                self.assertIn("减少50%", texts["【振翅】FLUTTER"])
                self.assertIn("当前计数", texts["【逃脱大师】ESCAPE_ARTIST"])
                self.assertIsNone(content["visual_observation"]["enemies"][0]["statuses"][1]["amount"])
            self.assertEqual(client.messages[0], client.messages[1])
            self.assertEqual(obs.confirmed_input(oid), confirmed)

    def test_status_cards_are_not_damage_and_status_rules_are_retrieved_on_demand(self):
        self.payload["player"]["statuses"] = [{"name":"缩小", "amount":None}]
        self.payload["enemies"] = [dict(hp=6, intent="添加状态牌×3", intent_damage=None, intent_hits=None,
                                       statuses=[{"name":"幻象"}, {"name":"领地意识", "amount":2}]),
                                   dict(hp=7, intent="攻击+减益", intent_damage=8, intent_hits=1,
                                        statuses=[{"name":"埋地", "amount":None}])]
        gaps = []
        sources = self.service._sources(self.payload, gaps=gaps)
        self.assertFalse(gaps)
        self.assertEqual({s["title"] for s in sources if s["section"] != CARD_SECTION},
                         {"【缩小】SHRINK", "【幻象】ILLUSION", "【领地意识】TERRITORIAL", "【埋地】BURROWED"})
        focus = self.adapter.tactics(self.payload, sources, self.adapter.context(self.payload, sources))
        self.assertEqual(focus["按敌人索引的攻击小计"], [None, 8])
        self.assertEqual(focus["已知攻击意图合计"], 8)

    def test_status_sources_distinguish_static_rules_from_current_counters(self):
        self.payload["player"]["statuses"] = [{"name":"黑暗之拥", "amount":2}]
        self.payload["enemies"][0]["statuses"] = [{"name":"接续", "amount":None},
                                                 {"name":"力量", "amount":2}]
        before = copy.deepcopy(self.payload)
        texts = {s["title"]: s["text"] for s in self.service._sources(self.payload)}
        self.assertIn("其他部分", texts["【接续】REATTACH"])
        self.assertIn("消耗", texts["【黑暗之拥】DARK_EMBRACE"])
        self.assertNotIn("抽1张", texts["【黑暗之拥】DARK_EMBRACE"])
        self.assertIn("负数减少", texts["【力量】STRENGTH"])
        self.assertEqual(self.payload, before)
        self.assertTrue({"REATTACH", "DARK_EMBRACE"}.issubset(build_kb.POWERS_KEEP))
        value = dict(id="TEST", name="测试", stack_type="Counter", description="抽[blue]3[/blue]张牌。")
        self.assertIn("抽相应数量的牌", build_kb.power_block(value))
        self.assertIn("抽3张牌", build_kb.power_block(dict(value, stack_type="Single")))

    def test_counter_rules_do_not_infer_a_duration_or_copy_a_monster_default(self):
        self.payload["enemies"][0].update(name="墨宝", statuses=[{"name": "滑溜", "amount": 3}])
        self.payload["enemies"].append({"name": "无厌沙虫", "statuses": [{"name": "沙坑", "amount": 4}]})
        before = copy.deepcopy(self.payload)
        texts = {s["title"]: s["text"] for s in self.service._sources(self.payload)}
        self.assertNotIn("初始状态", texts["【墨宝】INKLET"])
        self.assertIn("只会失去1点生命", texts["【滑溜】SLIPPERY"])
        self.assertNotIn("下1次", texts["【滑溜】SLIPPERY"])
        self.assertIn("未说明计数", texts["【沙坑】SANDPIT"])
        self.assertEqual(self.payload, before)
        self.assertTrue({"SLIPPERY", "SANDPIT"}.issubset(build_kb.POWERS_KEEP))
        sample = dict(id="TEST", name="测试", stack_type="Counter", description="某生物的能力。")
        self.assertIn("未说明计数", build_kb.power_block(sample))
        self.assertNotIn("未说明计数", build_kb.power_block(dict(sample, description="某生物的能力。抽牌。")))

    def test_ringing_has_a_fixed_play_limit_without_a_counter(self):
        self.payload["player"]["statuses"] = [dict(name="昏眩", amount=None)]
        texts = {s["title"]: s["text"] for s in self.service._sources(self.payload)}
        self.assertIn("本回合你只能打出1张牌", texts["【昏眩】RINGING"])
        self.assertIn("RINGING", build_kb.POWERS_KEEP)
        self.assertIsNone(self.payload["player"]["statuses"][0]["amount"])

    def test_stun_threshold_is_read_from_the_icon_not_the_monster(self):
        self.payload["enemies"][0]["statuses"] = [dict(name="横冲直撞", amount=72)]
        texts = {s["title"]: s["text"] for s in self.service._sources(self.payload)}
        rule = texts["【横冲直撞】PLOW"]
        self.assertIn("首次降至图标所示数值或更低", rule)
        self.assertIn("失去所有力量", rule)
        self.assertNotIn("72", rule)
        self.assertNotIn("150", rule)
        self.assertIn("PLOW", build_kb.POWERS_KEEP)

    def test_signed_counter_requires_direction_and_magnitude_in_source(self):
        raw = dict(id="TEST", name="测试", stack_type="Counter",
                   description="增加属性值[blue][/blue]点。",
                   description_raw="{Amount:cond:<0?减少|增加}属性值[blue]{Amount:abs()}[/blue]点。")
        self.assertIn("按当前数值调整属性值，正数增加，负数减少。", build_kb.power_block(raw))
        for partial in ("{Amount:abs()}", "{Amount:cond:<0?减少|增加}", None):
            self.assertNotIn("负数减少", build_kb.power_block(dict(raw, description_raw=partial)))

    def test_counter_rules_keep_trigger_but_not_example_amounts(self):
        raw = dict(id="SAMPLE", name="测试状态", stack_type="Counter",
                   description="获得[blue]4[/blue]点[gold]格挡[/gold]，造成[blue]6[/blue]点伤害。"
                               "受到的伤害减少[blue]50%[/blue]，每回合减少[blue]1[/blue]。")
        effect = build_kb.power_block(raw)
        self.assertIn("获得相应格挡，造成相应伤害", effect)
        self.assertIn("减少50%，每回合减少1", effect)
        self.assertIn("造成6点伤害", build_kb.power_block({**raw, "stack_type": "Single"}))

    def test_trigger_counter_stays_with_its_owner_and_is_not_a_damage_estimate(self):
        self.payload["hand"] = [{"name": "耸肩无视", "cost": 1, "upgraded": False},
                                {"name": "势不可当", "cost": 2, "upgraded": False}]
        self.payload["enemies"][0]["statuses"] = [{"name": "荆棘", "amount": 5}]
        for amount in (6, 8, None):
            self.payload["player"]["statuses"] = [{"name": "势不可当", "amount": amount}]
            sources = self.service._sources(self.payload)
            state = next(s for s in sources if "势不可当" in s["title"] and s["section"] != CARD_SECTION)
            self.assertNotIn("6点伤害", state["text"])
            note = tactical_summary(self.payload, {}, sources)
            counter = "数值未知" if amount is None else f"当前值 {amount}"
            self.assertIn(f"玩家「势不可当」，{counter}（{state['id']}）", note)
            self.assertIn("敌人1「荆棘」，当前值 5", note)
            self.assertNotIn("敌人1「势不可当」", note)
            candidate = proposal(target_index=None, citations=[sources[0]["id"], state["id"]],
                                 reason="先获得格挡，触发势不可当对随机敌人的效果。")
            self.assertTrue(self.adapter.check(candidate, self.payload, sources)["ok"])
            for wrong in ({"reason": "获得8点格挡，触发势不可当对随机敌人造成6点伤害。"},
                          {"cautions": ["将反击造成八点伤害。"]}):
                result = self.adapter.check({**candidate, **wrong}, self.payload, sources)
                self.assertTrue(result["basic_ok"])
                self.assertFalse(result["ok"])
        self.payload["player"]["statuses"] = []
        self.assertNotIn("势不可当", tactical_summary(self.payload, {}, sources))

    def test_pressure_uses_known_intents_and_only_payable_supported_block_slots(self):
        self.payload["enemies"] = [dict(hp=1, intent="攻击+增益", intent_damage=3, intent_hits=3),
                                   dict(hp=0, intent="攻击", intent_damage=90, intent_hits=1),
                                   dict(hp=2, intent="逃跑", intent_damage=30, intent_hits=1),
                                   dict(hp=3, intent="攻击", intent_damage=10, intent_hits=None),
                                   dict(hp=4, intent="攻击", intent_damage=8, intent_hits=1)]
        self.payload["hand"] = [dict(name="防御", cost=1, upgraded=up) for up in (True, None, False, False)]
        self.payload["hand"][2]["cost"] = 99
        self.payload["hand"][3]["playable"] = False
        sources = self.service._sources(self.payload)
        rules = self.adapter.context(self.payload, sources)
        focus = self.adapter.tactics(self.payload, sources, rules)
        self.assertEqual(focus["已知攻击意图合计"], 17)
        self.assertTrue(focus["部分意图或攻击数字未知"])
        self.assertEqual(focus["按敌人索引的攻击小计"], [9, None, None, None, 8])
        self.assertEqual([r["card_index"] for r in focus["可考虑的格挡牌"]], [0])
        for block in (17, None):
            self.payload["player"]["block"] = block
            self.assertNotIn("可考虑的格挡牌", self.adapter.tactics(self.payload, sources, rules))

    def test_fee_gate_preserves_indices_and_does_not_confuse_zero_energy_with_no_moves(self):
        p = self.payload
        p["player"]["energy"] = 0
        p["hand"] = [dict(name="打击", cost=cost, upgraded=False) for cost in (1, 0, "X", None)]
        sources = self.service._sources(p)
        rules = self.adapter.context(p, sources)
        self.assertEqual([r["allowed_target_indices"] for r in rules], [[], [0], [0], []])
        self.assertFalse(rules[0]["unplayable"])  # unaffordable now, not permanently unplayable
        for i in range(4):
            check = self.adapter.check(proposal(card_index=i, citations=[rules[i]["card_source_id"]]), p, sources)
            self.assertEqual(check["basic_ok"], i in (1, 2))
        def options():
            context, _ = self.service._decision_context({"payload": p}, self.adapter)
            schema = request_format([{"role": "system", "content": ""},
                                     {"role": "user", "content": json.dumps(context)}])
            return context["tactics"], schema["properties"]
        tactics, schema = options()
        self.assertNotIn("allowed_actions", tactics)
        self.assertEqual(schema["card_index"]["enum"], [1, 2, None])
        p["hand"] = [p["hand"][0], p["hand"][3]]
        end = proposal(action="end_turn", card_index=None, target_index=None)
        tactics, schema = options()
        self.assertEqual(schema["action"]["enum"], ["abstain"])
        self.assertFalse(self.adapter.check(end, p, sources, tactics=tactics)["basic_ok"])
        p["hand"].pop()
        tactics, schema = options()
        self.assertEqual(schema["action"]["enum"], ["end_turn", "abstain"])
        self.assertEqual(schema["card_index"], {"type": "null"})
        self.assertTrue(self.adapter.check(end, p, sources, tactics=tactics)["basic_ok"])
        p["player"]["energy"] = 1
        self.assertNotIn("allowed_actions", options()[0])

    def test_local_citations_are_scoped_to_current_sources(self):
        sources = self.service._sources(self.payload)
        self.assertTrue(all(s["source"] and not s["text"].startswith("## ") and "- 来源：" not in s["text"]
                            for s in sources))
        for group in (sources, sources[:1]):
            content = {"visual_observation": self.payload, "knowledge": group}
            schema = request_format([{"role": "system", "content": ""},
                                     {"role": "user", "content": json.dumps(content)}])
            self.assertEqual(schema["properties"]["citations"]["items"]["enum"], [s["id"] for s in group])

    def test_hopper_never_uses_vulnerable_alone_to_estimate_or_predict_stun(self):
        sources = self.service._sources(self.payload)
        refs = [s["id"] for s in sources if s["title"] in ("【打击】STRIKE_IRONCLAD", "【易伤】VULNERABLE")]
        wrong = proposal(citations=refs, reason="易伤使打击造成9点伤害。")
        check = self.adapter.check(wrong, self.payload, sources)
        self.assertTrue(check["basic_ok"])
        self.assertFalse(check["ok"])
        self.assertIsNone(check["reason_check"]["estimate"])
        candidate = proposal(citations=refs, reason="优先处理即将逃跑的目标。")
        result = self.adapter.check(candidate, self.payload, sources)
        self.assertTrue(result["ok"])
        self.assertEqual(result["reason_check"]["status"], "unavailable")

    def test_inflame_needs_own_card_citation_self_target_and_confirmed_cost(self):
        sources = self.service._sources(self.payload)
        idx = next(s["id"] for s in sources if s["title"] == "【燃烧】INFLAME")
        for target, refs, cost in [(0, [idx], 1), (None, [sources[0]["id"]], 1), (None, [idx], 9)]:
            self.payload["hand"][1]["cost"] = cost
            result = self.adapter.check(proposal(card_index=1, target_index=target, citations=refs),
                                        self.payload, sources)
            self.assertFalse(result["ok"])
        self.payload["hand"][2]["cost"] = 0
        self.assertFalse(self.adapter.check(proposal(card_index=2, target_index=None),
                                            self.payload, sources)["basic_ok"])

    def test_unverified_multipliers_and_self_card_lethal_claims_are_not_adopted(self):
        sources = self.service._sources(self.payload)
        rules = self.adapter.context(self.payload, sources)
        for index, target, text in [(0, 0, "易伤使伤害翻倍。"), (0, 0, "对其造成双倍伤害。"),
                                    (1, None, "可以借此触发斩杀效果。")]:
            candidate = proposal(card_index=index, target_index=target, reason=text,
                                 citations=[rules[index]["card_source_id"]])
            check = self.adapter.check(candidate, self.payload, sources)
            self.assertTrue(check["basic_ok"])
            self.assertFalse(check["ok"])
        candidate["reason"] = "获得力量加成，为后续出牌做准备。"
        self.assertTrue(self.adapter.check(candidate, self.payload, sources)["ok"])

    def test_uncited_status_in_prose_warns_without_rewriting_model_citations(self):
        sources = self.service._sources(self.payload)
        refs = {s["title"]: s["id"] for s in sources}
        flutter = refs["【振翅】FLUTTER"]
        card = refs["【打击】STRIKE_IRONCLAD"]
        candidate = proposal(citations=[card], cautions=["请核对振翅的计数。"])
        check = self.adapter.check(candidate, self.payload, sources)
        self.assertEqual(check["reason_check"]["uncited_statuses"], [flutter])
        self.assertIn("振翅", check["warnings"][-1])
        self.assertEqual(candidate["citations"], [card])
        candidate["citations"].append(flutter)
        self.assertEqual(self.adapter.check(candidate, self.payload, sources)["reason_check"]["uncited_statuses"], [])

    def test_same_name_status_cannot_replace_card_in_prompt_or_checks(self):
        self.payload["hand"][1].update(name="势不可当", upgraded=False)
        self.payload["player"]["statuses"] = [{"name": "势不可当", "amount": 6}]
        sources = self.service._sources(self.payload)
        both = [s for s in sources if s["title"] == "【势不可当】JUGGERNAUT"]
        self.assertEqual(len(both), 2)
        card, state = both
        self.assertEqual(card["section"], CARD_SECTION)
        self.assertNotEqual(card["section"], state["section"])
        candidate = proposal(card_index=1, target_index=None, citations=[state["id"]])
        self.assertFalse(self.adapter.check(candidate, self.payload, sources)["ok"])
        candidate["citations"] = [card["id"]]
        self.assertTrue(self.adapter.check(candidate, self.payload, sources)["ok"])
        sources.remove(card)
        self.assertEqual(self.adapter.context(self.payload, sources)[1]["allowed_target_indices"], [])
        candidate["citations"] = [state["id"]]
        self.assertFalse(self.adapter.check(candidate, self.payload, sources)["ok"])

    def test_exact_lookup_rejects_ambiguous_titles_and_excludes_body_only_hits(self):
        one = Chunk("a", "a", CARD_SECTION, "【燃烧】INFLAME", "效果正文")
        other = Chunk("b", "b", "其他", "【燃烧】OTHER", "其他资料")
        distractor = Chunk("c", "c", CARD_SECTION, "【燃烧之火】FIRE", "燃烧"*50)
        search = Retriever([distractor, other, one]).search
        self.assertEqual(search("燃烧", exact_section=CARD_SECTION)["hits"][0]["chunk_id"], "a")
        self.assertFalse(search("燃烧", exact_section="未知")["ok"])
        self.assertTrue(search("燃烧")["ok"])
        ambiguous = Retriever([one, copy.deepcopy(one)])
        self.assertFalse(ambiguous.search("燃烧", exact_section=CARD_SECTION)["ok"])

    def test_enemy_only_knowledge_cannot_trigger_analysis_of_unknown_hand(self):
        with tempfile.TemporaryDirectory() as root:
            obs = ObservationService(Path(root)/"obs")
            self.payload["hand"] = [{"name": "未录入", "cost": 1, "upgraded": False}]
            t = obs.create({**recognition(), "observation": self.payload, "image_path": None})
            obs.save(t["task_id"], 0, confirm=True)
            client = Client()
            svc = AnalysisService(obs, client, out_dir=Path(root)/"jobs")
            result = svc.run(svc.start(t["task_id"])["analysis_id"])
            self.assertEqual(result["state"], "insufficient")
            self.assertEqual(result["source_gaps"][0]["name"], "未录入")
            self.assertFalse(client.messages)

    def test_cross_pool_rules_and_status_effects_are_independent_of_card_cost(self):
        p = self.payload
        p["hand"] = [dict(name=n, cost=cost, upgraded=False) for n, cost in
                     [("究极打击", 1), ("踩踏", 0), ("中和", 0), ("预备打击", 1)]]
        p["player"]["statuses"] = [dict(name="力量", amount=4), dict(name="临时力量", amount=4)]
        original = copy.deepcopy(p)
        context, gaps = self.service._decision_context({"payload": p}, self.adapter)
        self.assertFalse(gaps)
        self.assertEqual(p, original)
        rules = context["public_target_rules"]
        self.assertEqual([r["allowed_target_indices"] for r in rules], [[0], [None], [0], [0]])
        self.assertTrue(all(r["card_source_id"] for r in rules))
        self.assertTrue(all("single_hits" not in r for r in rules))
        texts = {s["title"]: s["text"] for s in context["knowledge"]}
        self.assertIn("colorless", texts["【究极打击】ULTIMATE_STRIKE"])
        self.assertIn("silent", texts["【中和】NEUTRALIZE"])
        self.assertIn("4点力量", texts["【预备打击】SETUP_STRIKE"])
        self.assertIn("相加", texts["【临时力量】TEMPORARY_STRENGTH"])
        self.assertNotIn("11 点能量", texts["【踩踏】STOMP"])

    def test_optional_catalog_never_guesses_an_ambiguous_target_or_star_balance(self):
        from unittest.mock import patch
        card = dict(name="测试卡", id="EXAMPLE", cost=1, target="Self", color="other", description="效果说明")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.json"
            self.assertIsNone(sts2_cards.lookup("测试卡", path))
            path.write_bytes(b"[]")
            self.assertIsNone(sts2_cards.lookup("测试卡", path))
            with patch.object(sts2_cards, "verified_cards", return_value=[card, dict(card, id="OTHER")]):
                self.assertIsNone(sts2_cards.lookup("测试卡", path))
        self.assertIsNone(sts2_cards.card_rule(dict(card, star_cost=1))["target"])
        self.assertTrue(sts2_cards.card_rule(dict(card, keywords=["不能被打出"]))["unplayable"])
        self.payload["hand"] = [dict(name="测试卡+", cost=0, upgraded=True)]
        with patch("guanyi.app.analysis_service.lookup", return_value=card), \
             patch("guanyi.analysis.sts2.lookup", return_value=card):
            context, gaps = self.service._decision_context({"payload": self.payload}, self.adapter)
            self.assertFalse(gaps)
            self.assertEqual(context["public_target_rules"][0]["allowed_target_indices"], [None])
            self.assertIn("效果说明", context["knowledge"][0]["text"])

    def test_character_budget_does_not_turn_a_truncated_rule_into_card_evidence(self):
        p = self.payload
        p["hand"] = [dict(name="打击", cost=1, upgraded=False), dict(name="中和", cost=0, upgraded=False)]
        self.service.retriever = Retriever([
            Chunk("a", "a", CARD_SECTION, "【打击】STRIKE_IRONCLAD", "资料" * 701),
            Chunk("b", "b", CARD_SECTION, "【中和】NEUTRALIZE", "效果正文")])
        context, gaps = self.service._decision_context({"payload": p}, self.adapter)
        self.assertEqual(gaps[0]["name"], "打击")
        self.assertIn("预算", gaps[0]["reason"])
        self.assertEqual([r["allowed_target_indices"] for r in context["public_target_rules"]], [[], [0]])

    def test_audit_distinguishes_budget_from_absent_rules(self):
        self.payload["hand"] = [{"name": n, "cost": 1, "upgraded": False}
                                for n in ["资料未收录", *list(self.adapter.rules)[:MAX_SOURCES + 1]]]
        gaps = []
        sources = self.service._sources(self.payload, gaps=gaps)
        self.assertEqual(len(sources), MAX_SOURCES)
        self.assertEqual(gaps[0]["name"], "资料未收录")
        self.assertIn("没有同名条目", gaps[0]["reason"])
        self.assertIn("上限", gaps[1]["reason"])
        rules = self.adapter.context(self.payload, sources)
        self.assertIsNone(rules[-1]["card_source_id"])
        self.assertEqual(rules[-1]["allowed_target_indices"], [])

    def test_committed_cards_and_action_rules_agree_and_rebuild_keeps_additions(self):
        retriever = Retriever(kb_dir=str(Path(__file__).resolve().parents[1]/"knowledge"))
        cards = [c for c in retriever.chunks if c.section == CARD_SECTION]
        self.assertCountEqual([c.title for c in cards],
                              [f'【{r["name"]}】{r["id"]}' for r in self.adapter.rules.values()])
        self.assertTrue({"INFLAME", "CLUMSY"}.issubset(build_kb.EXTRA_CARDS))
        self.assertTrue({"SWIPE", "FLUTTER", "HARD_TO_KILL"}.issubset(build_kb.POWERS_KEEP))
        text = build_kb.card_block(dict(id="CLUMSY", name="笨拙", cost=-1, keywords=["虚无", "不能被打出"]))
        self.assertNotIn("费用 -1", text)
        self.assertIn("不能被打出", text)
        self.assertNotIn("4回合", build_kb.power_block(dict(id="ESCAPE_ARTIST", description="在4回合后离开战斗。")))
