"""The UI tests use simulated model clients and a fake window. No real game input."""

from copy import deepcopy
from dataclasses import replace
import json
import threading
import unittest
from unittest.mock import patch

from guanyi.app.card_play import AutoTurn, Outcome, _check_source, play_segment
from guanyi.app.play_plan import automatic_actions
from guanyi.core.errors import UnreadFrame
from guanyi.exec import bridge, sts2
import test_advice_overlay as fixtures


class PlayTests(unittest.TestCase):
    setUp = fixtures.OverlayTests.setUp
    tearDown = fixtures.OverlayTests.tearDown
    wait = fixtures.OverlayTests.wait

    advance = fixtures.OverlayTests.advance

    def connect(self, cards=1):
        self.enterContext(patch("guanyi.exec.bridge.available", return_value=True))
        self.enterContext(patch("guanyi.ui.play_controls.StopKey.start", return_value=True))
        self.enterContext(patch("guanyi.exec.sts2.check_before"))
        self.enterContext(patch("guanyi.exec.sts2.locate"))
        self.wait_ready = self.enterContext(patch("guanyi.exec.sts2.wait_ready", return_value="ready"))
        self.send = self.enterContext(patch("guanyi.exec.bridge.send", return_value="accepted"))
        self.panel.analysis_service.retriever = None
        self.reader.obs["enemies"][0]["statuses"] = []
        self.reader.obs["hand"] *= cards
        self.panel._controls()

    def prepare(self, cards=1, *, continuous=False):
        self.connect(cards)
        (self.overlay.loop if continuous else self.overlay.once).invoke()
        self.wait()
        self.assertTrue(self.panel.play.ready)
        self.assertFalse(self.send.called)
        p = self.panel
        self.job = p.analysis_service.snapshot(p.play.offer)
        self.args = (p.window_service, p.analysis_service, p.play.offer, p.selected_window, p.result,
                     p.context_provider(), "local", threading.Event())

    def test_turn_consumes_one_frame_and_records_separately(self):
        self.prepare(2)
        self.overlay.auto.invoke()
        self.panel.play.auto.invoke()
        self.wait(lambda: not self.panel.play.active)
        self.assertEqual(self.reader.calls, 1)
        self.assertFalse(self.panel.play.ready)
        self.assertFalse(play_segment(*self.args, auto=AutoTurn()).verified)
        self.assertEqual(self.commands(), ["play_card", "play_card", "end_turn", "ended"])
        path = self.panel.analysis_service.out_dir.parent / "executions" / (self.job["analysis_id"] + ".json")
        record = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual((record["state"], record["mode"]), ("verified", "turn"))
        self.assertNotIn("payload", record)

    def test_reject_wrong_window_source_backend_choice_and_unchecked_actions(self):
        self.prepare()
        _, _, _, window, reading, run_id, backend, _ = self.args
        def check(job, w=window, r=reading):
            _check_source(job, w, r, run_id, backend)
            return automatic_actions(job)[0]
        action = check(self.job)
        self.assertEqual(action["action"], "play_card")
        for change in (dict(restored=True), dict(backend="cloud"), dict(state="stale"),
                       dict(check={"ok": False}), dict(run_id="unrelated"),
                       dict(model_sequence={"settlement": "choice"})):
            with self.assertRaises(ValueError):
                check(dict(self.job, **change))
        for fields in (dict(action="end_turn"), dict(card_index=False), dict(target_index=None),
                       dict(target_index=4), dict(needs_choice=True), dict(upgrade_index=1)):
            with self.assertRaises(ValueError):
                check(dict(self.job, turn_plan={"steps": [dict(action, **fields)]}))
        for other in (replace(window, pid=999), replace(window, process="lookalike.exe")):
            with self.assertRaises(ValueError):
                check(self.job, w=other)
        with self.assertRaises(ValueError):
            check(self.job, r=dict(reading, request_id="old"))
        changed = deepcopy(self.job)
        changed["input"]["payload"]["player"]["energy"] = 0
        with self.assertRaises(ValueError):
            check(changed)
        self.send.assert_not_called()

    def test_expired_frame_and_changed_revision_cannot_execute(self):
        self.prepare()
        self.assertFalse(play_segment(*self.args[:4], deepcopy(self.args[4]), *self.args[5:], auto=AutoTurn()).verified)
        with patch.object(self.panel.analysis_service, "snapshot",
                          side_effect=[self.job, dict(self.job, state="stale")]):
            self.assertFalse(play_segment(*self.args, auto=AutoTurn()).verified)
        self.send.assert_not_called()

    def test_backend_change_and_restore_invalidate_offer(self):
        self.prepare()
        self.panel.analysis_panel.restore_button.invoke()
        self.assertFalse(self.panel.play.ready)
        self.panel.vision_backend.set("云端识图")
        self.panel.play.present(self.job)
        self.assertIsNone(self.panel.play.offer)
        self.send.assert_not_called()

    def commands(self):
        return [call.args[3]["action"] for call in self.send.call_args_list]

    def test_decision_details_are_read_only_and_cleared_when_frame_changes(self):
        self.prepare()
        panel = self.panel.analysis_panel
        original = panel.text.get("1.0", "end-1c")
        offer = self.panel.play.offer
        panel.details_button.invoke()
        text = panel.text.get("1.0", "end-1c")
        self.assertIn("本次系统提示", text)
        self.assertIn(self.job["raw_response"], text)
        self.assertIn("程序最终计划", text)
        self.assertNotIn("image_path", text)
        self.assertEqual(self.panel.play.offer, offer)
        self.assertEqual(len(self.client.messages), 1)
        panel.details_button.invoke()
        self.assertEqual(original, panel.text.get("1.0", "end-1c"))
        old = deepcopy(self.job)
        old.pop("decision_trace")
        panel.show_job(old)
        panel.details_button.invoke()
        self.assertIn("没有保存当时的完整提示", panel.text.get("1.0", "end-1c"))
        panel.bind_observation(None)
        self.assertIn("disabled", panel.details_button.state())
        self.assertEqual(panel.text.get("1.0", "end-1c"), "")
        self.send.assert_not_called()

    def test_end_turn_despite_payable_attack_is_explained_before_any_input(self):
        self.connect()
        self.client.value.update(action="end_turn", card_index=None, target_index=None,
                                 reason="建议保留手牌。", citations=[])
        self.overlay.once.invoke()
        self.wait()
        self.assertEqual(self.panel.tip.auto_hold, "需要手动核对")
        self.assertIn("无法自动结束回合", self.panel.tip.detail)
        self.assertFalse(self.panel.play.ready)
        self.assertIsNone(self.panel.play.offer)
        self.send.assert_not_called()

    def test_manual_upgrade_is_explained_before_any_input(self):
        self.connect()
        self.reader.obs["hand"] = [fixtures.card("武装"), fixtures.card("邪眼"), fixtures.card("防御")]
        self.reader.obs["player"].update(block=0, energy=2)
        self.reader.obs["enemies"][0].update(intent="攻击", intent_damage=23)
        self.client.value = fixtures.proposal(target_index=None, reason="先升级手牌。")
        self.overlay.once.invoke()
        self.wait()
        self.assertEqual(self.panel.tip.auto_hold, "需要手动选牌")
        self.assertIn("升级「邪眼」", self.panel.tip.detail)
        self.assertIsNone(self.panel.play.offer)
        self.assertFalse(self.panel.play.can_turn)
        self.assertFalse(self.panel.play.can_toggle)
        self.overlay.auto.invoke()
        self.send.assert_not_called()

    def test_automatic_can_play_prefix_before_manual_upgrade_and_does_not_loop(self):
        self.connect()
        self.reader.obs["hand"] = [fixtures.card("邪眼"), fixtures.card("踩踏", 3), fixtures.card("防御"),
                                   fixtures.card("武装"), fixtures.card("打击")]
        self.reader.obs["player"].update(block=0, energy=3, statuses=[dict(name="力量", amount=1), dict(name="敏捷", amount=1)])
        self.reader.obs["enemies"][0].update(hp=28, intent="攻击", intent_damage=23,
                                             statuses=[dict(name="缓慢", amount=0)])
        self.client.value = fixtures.proposal(card_index=4, citations=["K5"], reason="先进攻。")
        self.overlay.once.invoke()
        self.wait()
        self.assertTrue(self.panel.play.ready, self.panel.tip)
        self.assertIn("自动可先出 1 张", self.panel.tip.detail)
        self.overlay.auto.invoke()
        self.wait(lambda: not self.panel.play.active)
        self.assertEqual(self.commands(), ["play_card", "settle"])
        self.assertEqual(self.reader.calls, 1)
        self.assertIn("升级「邪眼」", self.panel.tip.detail)
        self.assertEqual(self.panel.tip.title, "需要手动选牌")

    def test_transient_motion_rechecked_locally_against_original_before_any_dispatch(self):
        self.prepare()
        with patch("guanyi.exec.sts2.check_before", side_effect=[sts2.HandMotion(), None]) as check:
            self.overlay.auto.invoke()
            self.wait(lambda: not self.panel.play.active)
        self.assertIs(check.call_args_list[0].args[0], check.call_args_list[1].args[0])
        self.assertEqual(self.reader.calls, 1)
        self.assertEqual(self.commands(), ["play_card", "end_turn", "ended"])

    def test_persistent_hand_change_invalidates_advice_without_input(self):
        self.prepare()
        with patch("guanyi.exec.sts2.check_before", side_effect=sts2.HandMotion("手牌或能量已变化")) as check:
            self.overlay.auto.invoke()
            self.wait(lambda: not self.panel.play.active)
        self.assertEqual(check.call_count, 2)
        self.assertEqual(self.reader.calls, 1)
        self.assertIn("能量已变化", self.panel.tip.detail)
        self.send.assert_not_called()

    def test_turn_rechecks_an_unread_preflight_once_before_first_dispatch(self):
        self.prepare()
        self.panel.play.RETRY_DELAY_MS = 5
        with patch("guanyi.exec.sts2.locate", side_effect=[UnreadFrame("费用标不清"), None, None]):
            self.overlay.auto.invoke()
            self.wait(lambda: not self.panel.play.active)
        self.assertEqual(self.reader.calls, 2)
        self.assertEqual(self.commands(), ["play_card", "end_turn", "ended"])
        self.assertEqual(self.panel.tip.title, "本回合完成")

    def test_turn_preflight_does_not_change_turn_or_retry_after_dispatch(self):
        self.prepare()
        self.panel.play.RETRY_DELAY_MS = 5

        def unread(*args, **kwargs):
            self.reader.obs = deepcopy(self.reader.obs)
            self.reader.obs["turn"] += 1
            raise UnreadFrame("亮边不清")

        with patch("guanyi.exec.sts2.locate", side_effect=unread):
            self.overlay.auto.invoke()
            self.wait(lambda: not self.panel.play.active)
        self.assertEqual(self.reader.calls, 2)
        self.assertIn("与预期不符", self.panel.tip.detail)
        self.send.assert_not_called()

    def test_full_uses_five_new_captures_on_same_pixels_then_stops_with_reason(self):
        self.connect()
        self.panel.play.RETRY_DELAY_MS = 5
        self.reader.obs["player"]["energy"] = None
        self.overlay.full.invoke()
        self.overlay.once.invoke()
        self.wait(lambda: not self.panel.play.active)
        self.assertEqual(self.reader.calls, 6)
        self.assertEqual(self.panel.tasks.snapshot(self.panel.task_id)["context"]["vision_retry"], 5)
        self.assertIn("已重新识图 5 次", self.panel.tip.detail)
        self.assertIn("能量", self.panel.tip.detail)
        self.assertFalse(self.panel.play.full_var.get())
        self.assertEqual(self.client.messages, [])
        self.send.assert_not_called()

    def test_f8_during_retry_delay_cancels_next_capture(self):
        self.connect()
        self.reader.obs["enemies"][0]["intent"] = None
        self.overlay.full.invoke()
        self.overlay.once.invoke()
        self.wait(lambda: self.panel.tip.kind == "retry")
        self.assertIn("1/5", self.overlay.headline.cget("text"))
        self.assertIn("1/5", self.panel.play.label.cget("text"))
        self.panel.play.cancel.set()
        self.wait(lambda: not self.panel.play.active)
        self.assertEqual(self.reader.calls, 1)
        self.send.assert_not_called()

    def test_retry_of_invalid_observation_can_be_switched_off_during_recognition(self):
        self.connect()
        self.panel.play.RETRY_DELAY_MS = 5
        entered, release = threading.Event(), threading.Event()
        read = self.reader.recognize

        def recognize(*args, **kwargs):
            result = read(*args, **kwargs)
            if self.reader.calls == 1:
                return dict(ok=False, error={"code": "invalid_observation", "message": "局面未读清"})
            entered.set()
            release.wait(3)
            return result

        self.reader.recognize = recognize
        self.overlay.full.invoke()
        self.overlay.once.invoke()
        try:
            self.wait(entered.is_set)
            self.panel.play.full.invoke()
            self.assertFalse(self.panel.play.active)
        finally:
            release.set()
        self.wait(lambda: not self.panel.window_service.busy)
        self.assertEqual(self.reader.calls, 2)
        self.assertEqual(self.client.messages, [])
        self.send.assert_not_called()

    def test_full_recovers_on_last_retry_then_gets_a_new_budget_next_turn(self):
        self.connect()
        self.panel.play.RETRY_DELAY_MS = 5
        self.panel.memory_switch.invoke()
        self.reader.geometry = dict(image={"submitted_size": [400, 240]},
                                    monster_gallery={"rows": [dict(index=0, anchor=[260, 140], span=[260, 320])]})
        recognize = self.reader.recognize
        def read(*args, **kw):
            result = deepcopy(recognize(*args, **kw))
            if self.reader.calls in (1, 2, 3, 4, 5, 8, 9, 10, 11):
                result["observation"]["player"]["block"] = None
            if self.reader.calls == 7:
                result["observation"].update(scene="unknown", enemies=None)
            return result

        def game(window, size, payload, action, cancel, **kw):
            if action["action"] == "next_turn":
                self.reader.obs["turn"] += 1
                self.window.picture.putpixel((5, 10), (100, 20, 30))
            return "finished" if payload["turn"] == 3 else "accepted"

        self.reader.recognize = read
        self.send.side_effect = game
        self.overlay.full.invoke()
        self.overlay.once.invoke()
        self.wait(lambda: self.reader.calls >= 6 or not self.panel.play.active)
        self.wait(lambda: not self.panel.play.active)
        self.assertEqual(self.commands(), ["play_card", "end_turn", "ended", "next_turn", "play_card"])
        self.assertEqual((self.reader.calls, len(self.client.messages)), (12, 2))
        self.assertEqual(len({c.kwargs["session"] for c in self.send.call_args_list}), 1)
        self.assertEqual(self.panel.tip.title, "战斗结束")

    def test_full_shares_budget_between_missing_information_and_unread_target(self):
        self.connect()
        self.panel.play.RETRY_DELAY_MS = 5
        recognize = self.reader.recognize
        def read(*args, **kw):
            result = deepcopy(recognize(*args, **kw))
            if self.reader.calls in (1, 3):
                result["observation"]["turn"] = None
            return result
        self.reader.recognize = read
        with patch("guanyi.exec.sts2.locate", side_effect=UnreadFrame("目标未读清")):
            self.overlay.full.invoke()
            self.overlay.once.invoke()
            self.wait(lambda: not self.panel.play.active)
        self.assertEqual((self.reader.calls, len(self.client.messages)), (6, 4))
        self.assertIn("已重新识图 5 次", self.panel.tip.detail)
        self.assertIn("目标未读清", self.panel.tip.detail)
        self.send.assert_not_called()

    def test_clearer_target_on_identical_pixels_keeps_battle_without_a_duplicate_hand(self):
        self.panel.memory_switch.invoke()
        self.panel.play.RETRY_DELAY_MS = 5
        self.prepare()
        first = self.panel.result["battle_memory"]
        self.send.side_effect = ["accepted", "finished"]
        with patch("guanyi.exec.sts2.locate", side_effect=[UnreadFrame("目标不清"), None, None]):
            self.overlay.full.invoke()
            self.wait(lambda: not self.panel.play.active)
        self.assertEqual(self.commands(), ["play_card", "end_turn"])
        self.assertEqual(self.reader.calls, 2)
        reading = self.panel.tasks.snapshot(self.panel.task_id)["output"]
        self.assertEqual(reading["battle_memory"]["battle_id"], first["battle_id"])
        self.assertEqual(reading["battle_memory"]["frame_seq"], first["frame_seq"])
        self.assertEqual(reading["battle_memory"]["rows"], [])

    def test_full_does_not_retry_model_service_failure_reward_or_rejected_proposal(self):
        self.connect()
        self.panel.play.RETRY_DELAY_MS = 5
        read = self.reader.recognize
        for case in ("service", "reward", "bad_action"):
            def recognize(*args, **kwargs):
                result = deepcopy(read(*args, **kwargs))
                if case == "service":
                    result.update(ok=False, status="failed", error={"code": "network", "message": "未连接"})
                elif case == "reward":
                    result["observation"].update(scene="reward", enemies=[])
                return result
            self.reader.recognize = recognize
            self.client.value["card_index"] = 6
            previous = self.reader.calls
            self.overlay.full.invoke()
            self.overlay.once.invoke()
            self.wait(lambda: not self.panel.play.active)
            self.assertEqual(self.reader.calls, previous + 1, case)
            self.send.assert_not_called()

    def test_turn_only_stops_immediately_on_unread_followup(self):
        self.prepare(2)
        self.reader.obs = deepcopy(self.reader.obs)
        self.reader.obs["player"]["energy"] = None
        self.send.side_effect = ["accepted", "replan", "accepted"]
        self.overlay.auto.invoke()
        self.wait(lambda: not self.panel.play.active)
        self.assertEqual(self.reader.calls, 2)
        self.assertEqual(self.commands(), ["play_card", "play_card", "settle"])
        self.assertIn("能量", self.panel.tip.detail)

    def test_full_never_retries_an_operation_after_dispatch(self):
        self.prepare(2)
        self.send.side_effect = UnreadFrame("游戏未及时确认指令。")
        self.overlay.full.invoke()
        self.wait(lambda: not self.panel.play.active)
        self.send.assert_called_once()
        self.assertEqual(self.reader.calls, 1)
        self.assertIn("不会重试", self.panel.tip.detail)

    def test_prearm_waits_through_preview_and_starts_on_plain_recognition(self):
        self.connect(2)
        self.send.side_effect = ["accepted", "finished"]
        p = self.panel
        self.overlay.full.invoke()
        self.assertTrue(p.play.waiting)
        self.assertTrue(p.play.full_var.get())
        self.assertFalse(p.play.running)
        self.assertFalse(p.auto_var.get())
        self.assertIn("等待识图", self.overlay.phase.cget("text"))
        self.assertFalse(p.busy)
        self.assertEqual(self.reader.calls, 0)
        p.capture_button.invoke()
        self.wait()
        self.assertTrue(p.play.waiting)
        self.assertEqual(self.reader.calls, 0)
        self.send.assert_not_called()
        p.capture_run_button.invoke()
        self.wait(lambda: not p.play.active)
        self.assertEqual(self.commands(), ["play_card", "play_card"])
        self.assertFalse(p.auto_var.get())
        self.assertFalse(p.play.full_var.get())
        self.assertEqual((self.reader.calls, len(self.client.messages)), (1, 1))

    def test_prearm_then_continuous_button_uses_one_driver(self):
        self.connect()
        p = self.panel
        p.play.full.invoke()
        self.send.return_value = "finished"
        self.overlay.loop.invoke()
        self.assertFalse(p.continuous)
        self.assertIsNone(p._cycle_id)
        self.wait(lambda: not p.play.active)
        self.assertEqual(self.commands(), ["play_card"])
        self.assertFalse(p.play.full_var.get())

    def test_pending_switch_off_f8_and_close_do_not_play_later(self):
        self.connect()
        p = self.panel
        p.play.full.invoke()
        self.overlay.full.invoke()
        self.assertFalse(p.play.active)
        p.play.full.invoke()
        p.play.cancel.set()
        self.wait(lambda: not p.play.active)
        self.assertFalse(p.play.full_var.get())
        self.overlay.full.invoke()
        self.overlay.close()
        self.assertFalse(p.play.active)
        self.assertFalse(p.play.full_var.get())
        p.advise_once()
        self.wait()
        self.assertTrue(p.play.ready)
        self.send.assert_not_called()

    def test_take_over_continuous_with_unchanged_pixels(self):
        self.prepare(2, continuous=True)
        self.assertTrue(self.panel.continuous)
        self.advance()
        p = self.panel
        self.assertEqual(p.result["status"], "unchanged")
        self.assertIsNotNone(p._cycle_id)
        self.assertTrue(p.play.ready)
        self.overlay.auto.invoke()
        self.assertFalse(p.continuous)
        self.assertIsNone(p._cycle_id)
        self.wait(lambda: not p.play.active)
        self.assertEqual(self.commands(), ["play_card", "play_card", "end_turn", "ended"])
        self.assertEqual((self.reader.calls, len(self.client.messages)), (1, 1))
        self.assertIsNone(p._cycle_id)

    def test_full_takes_over_reused_decision_on_new_frame_then_unchanged(self):
        self.prepare(2, continuous=True)
        p = self.panel
        first = p.play.offer
        self.window.picture.putpixel((5, 10), (100, 20, 30))
        self.advance()
        self.assertEqual(p.play.offer, first)
        self.assertEqual(self.reader.calls, 2)
        latest_request = p.result["request_id"]
        self.advance()
        self.assertEqual(p.result["status"], "unchanged")
        self.assertTrue(p.play.ready)
        self.send.side_effect = ["accepted", "finished"]
        self.overlay.full.invoke()
        self.assertFalse(p.continuous)
        self.wait(lambda: not p.play.active)
        self.assertEqual(self.commands(), ["play_card", "play_card"])
        self.assertEqual((self.reader.calls, len(self.client.messages)), (2, 2))
        executions = list((p.analysis_service.out_dir.parent / "executions").glob("*.json"))
        self.assertEqual(len(executions), 1)
        self.assertNotEqual(executions[0].stem, first)
        job = p.analysis_service.snapshot(executions[0].stem)
        self.assertEqual(job["input"]["source"]["request_id"], latest_request)
        self.assertIsNone(p._cycle_id)

    def test_full_during_analysis_joins_current_job_and_can_switch_off(self):
        self.connect()
        p = self.panel
        release = threading.Event()
        self.addCleanup(release.set)
        self.client.callback = lambda: release.wait(4)
        self.overlay.loop.invoke()
        self.wait(lambda: p.analysis_busy)
        self.overlay.full.invoke()
        self.assertFalse(p.continuous)
        self.assertTrue(p.play.running)
        self.assertTrue(p.play.full_var.get())
        p.play.full.invoke()
        release.set()
        self.wait(lambda: not p.play.active and not p.analysis_busy)
        self.assertFalse(p.play.full_var.get())
        self.assertIsNone(p._cycle_id)
        self.send.assert_not_called()

    def test_turn_can_join_first_inflight_continuous_advice(self):
        self.connect()
        p = self.panel
        release = threading.Event()
        self.addCleanup(release.set)
        self.client.callback = lambda: release.wait(4)
        self.overlay.loop.invoke()
        self.wait(lambda: p.analysis_busy)
        self.overlay.auto.invoke()
        self.assertFalse(p.continuous)
        self.assertTrue(p.play.running)
        release.set()
        self.wait(lambda: not p.play.active)
        self.assertEqual(self.commands(), ["play_card", "end_turn", "ended"])
        self.assertEqual((self.reader.calls, len(self.client.messages)), (1, 1))

    def test_full_during_capture_does_not_start_second_capture(self):
        self.connect()
        p = self.panel
        release = threading.Event()
        self.addCleanup(release.set)
        read = self.reader.recognize

        def delayed(*args, **kwargs):
            release.wait(4)
            return read(*args, **kwargs)

        self.reader.recognize = delayed
        self.send.return_value = "finished"
        p.capture_run_button.invoke()
        self.assertTrue(p.busy)
        p.play.full.invoke()
        release.set()
        self.wait(lambda: not p.play.active)
        self.assertEqual((self.reader.calls, len(self.client.messages)), (1, 1))
        self.assertEqual(self.commands(), ["play_card"])

    def test_joining_duplicate_raw_recognition_gets_one_fresh_decision(self):
        self.connect()
        p = self.panel
        self.send.return_value = "finished"
        p.start_button.invoke()
        self.wait()
        self.assertFalse(p._auto_loop)
        p.after_cancel(p._cycle_id)
        p._next_cycle()
        self.assertTrue(p.busy)
        self.overlay.full.invoke()
        self.wait(lambda: not p.play.active)
        self.assertEqual(self.commands(), ["play_card"])
        self.assertFalse(p.continuous)
        self.assertIsNone(p._cycle_id)
        self.assertEqual((self.reader.calls, len(self.client.messages)), (2, 1))

    def test_turning_off_full_during_enemy_phase_cancels_without_next_capture(self):
        self.prepare()
        p = self.panel
        started = threading.Event()

        def game(window, size, payload, action, cancel, **kw):
            if action["action"] == "next_turn":
                started.set()
                cancel.wait(4)
                raise ValueError("已停止。")
            return "accepted"

        self.send.side_effect = game
        p.play.full.invoke()
        self.wait(started.is_set)
        self.assertEqual(self.overlay.full.cget("state"), "normal")
        self.overlay.full.invoke()
        self.wait(lambda: not p.play.active)
        self.assertEqual(self.commands(), ["play_card", "end_turn", "ended", "next_turn"])
        self.assertFalse(p.play.full_var.get())
        self.assertEqual(self.reader.calls, 1)

    def test_full_memory_survives_turn_change_and_clears_on_victory(self):
        self.reader.geometry = dict(image={"submitted_size": [400, 240]},
                                    monster_gallery={"rows": [dict(index=0, anchor=[260, 140], span=[260, 320])]})
        self.panel.memory_switch.invoke()
        self.prepare(1, continuous=True)
        battle = self.panel.memory.battle_id
        self.assertIsNotNone(battle)
        seen = []

        def game(window, size, payload, action, cancel, **kw):
            if action["action"] == "next_turn":
                self.reader.obs = deepcopy(self.reader.obs)
                self.reader.obs["turn"] += 1
                self.window.picture.putpixel((5, 10), (100, 20, 30))
            if action["action"] == "play_card":
                seen.append((payload["turn"], self.panel.memory.battle_id))
            if payload["turn"] == 3:
                return "finished"
            return "accepted"

        self.send.side_effect = game
        self.panel.play.full.invoke()
        self.wait(lambda: not self.panel.play.active)
        self.assertEqual(seen, [(2, battle), (3, battle)])
        self.assertTrue(self.panel.memory.enabled)
        self.assertIsNone(self.panel.memory.battle_id)
        self.assertFalse(self.panel.play.full_var.get())

    def test_turn_handoff_does_not_pause_or_clear_memory(self):
        self.panel.memory_switch.invoke()
        self.prepare(2, continuous=True)
        battle = self.panel.memory.battle_id
        self.assertIsNotNone(battle)
        with patch.object(self.panel.memory, "pause") as pause:
            self.panel.play.auto.invoke()
            self.wait(lambda: not self.panel.play.active)
            pause.assert_not_called()
        self.assertEqual(self.panel.memory.battle_id, battle)
        self.assertEqual(self.commands(), ["play_card", "play_card", "end_turn", "ended"])

    def test_auto_after_mass_upgrade_rechecks_new_slots_without_another_model_decision(self):
        self.connect()
        self.reader.obs["player"].update(energy=3, block=0)
        self.reader.obs["enemies"][0].update(hp=70, max_hp=70, intent="攻击", intent_damage=16)
        self.reader.obs["hand"] = [fixtures.card("武装+"), fixtures.card("邪眼"), fixtures.card("打击")]
        self.client.value = fixtures.proposal(target_index=None, reason="升级手牌。")
        self.overlay.once.invoke()
        self.wait()
        self.assertTrue(self.panel.play.ready)
        first = self.panel.play.offer
        def game(window, size, payload, action, cancel, **ctx):
            if action["action"] == "settle":
                after = deepcopy(self.reader.obs)
                after["hand"] = [fixtures.card("打击+"), fixtures.card("邪眼+")]
                after["player"].update(block=5, energy=2)
                self.reader.obs = after
            return "accepted"
        self.send.side_effect = game
        self.overlay.auto.invoke()
        self.wait(lambda: not self.panel.play.running)
        self.assertEqual(self.commands(), ["play_card","settle","play_card","play_card","end_turn","ended"])
        self.assertEqual([c.args[3]["card_index"] for c in self.send.call_args_list
                          if c.args[3]["action"] == "play_card"], [0,1,0])
        self.assertEqual((self.reader.calls, len(self.client.messages)), (2,1))
        later = next(j for j in self.panel.analysis_service._jobs.values() if j["analysis_id"] != first)
        self.assertEqual(later["continued_from"], first)
        self.assertNotIn("最后一步。", later["summary"])

    def test_turn_chains_original_cards_and_passes_once_then_stops(self):
        self.prepare(3)
        self.overlay.auto.invoke()
        self.wait(lambda: not self.panel.play.running)
        self.assertEqual(self.commands(), ["play_card"] * 3 + ["end_turn", "ended"])
        calls = self.send.call_args_list
        self.assertEqual([c.kwargs["offset"] for c in calls], [0, 1, 2, 3, 3])
        self.assertEqual([c.kwargs["energy"] for c in calls], [3, 2, 1, 0, 0])
        self.assertEqual([c.kwargs["start"] for c in calls], [True, False, False, False, False])
        self.assertEqual(len({c.kwargs["batch"] for c in calls}), 1)
        self.assertEqual((self.reader.calls, len(self.client.messages)), (1, 1))
        self.wait_ready.assert_not_called()
        self.assertIn("已出 3 张", self.panel.tip.detail)
        self.assertFalse(self.panel.play.ready)

    def test_full_stays_in_same_session_until_combat_finishes(self):
        self.prepare(3)

        def game(window, size, payload, action, cancel, **kw):
            if action["action"] == "next_turn":
                self.reader.obs["turn"] += 1
            if payload["turn"] == 3 and kw["offset"] == 1:
                return "finished"
            return "accepted"

        self.send.side_effect = game
        self.overlay.full.invoke()
        self.wait(lambda: not self.panel.play.running)
        self.assertEqual(self.commands(), ["play_card"] * 3 + ["end_turn", "ended", "next_turn"] + ["play_card"] * 2)
        self.assertEqual(self.reader.calls, 2)
        self.assertTrue(self.wait_ready.call_args.kwargs["next_turn"])
        self.assertEqual(len({c.kwargs["session"] for c in self.send.call_args_list}), 1)
        self.assertEqual(len({c.kwargs["batch"] for c in self.send.call_args_list}), 2)
        self.assertEqual(self.panel.tip.title, "战斗结束")
        self.assertIn("已出 4 张", self.panel.tip.detail)

    def test_kill_on_second_attack_uses_the_same_decision_for_next_target_and_pass(self):
        enemy = self.reader.obs["enemies"][0]
        enemy.update(hp=7, statuses=[])
        self.reader.obs["enemies"].append(dict(enemy, hp=24))
        self.prepare(3)
        self.overlay.auto.invoke()
        self.wait(lambda: not self.panel.play.running)
        self.assertEqual(self.commands(), ["play_card"] * 3 + ["end_turn", "ended"])
        packets = [json.loads(bridge.encode(c.args[2], c.args[3], **c.kwargs)[2:])
                   for c in self.send.call_args_list]
        self.assertEqual([m["target"] for m in packets[:3]], [0, 0, 1])
        self.assertEqual([m.get("alive") for m in packets],
                         [[True, True], [True, True], [False, True], [False, True], None])
        self.assertEqual(len({m["batch"] for m in packets}), 1)
        self.assertEqual((self.reader.calls, len(self.client.messages)), (1, 1))
        self.wait_ready.assert_not_called()

    def test_full_does_not_play_if_next_reading_still_shows_previous_turn(self):
        self.prepare(2)
        self.panel.play.full.invoke()
        self.wait(lambda: not self.panel.play.running)
        self.assertEqual(self.reader.calls, 2)
        self.assertEqual(self.commands(), ["play_card", "play_card", "end_turn", "ended", "next_turn"])
        self.assertIn("与预期不符", self.panel.tip.detail)

    def test_new_reading_when_effect_changes_remaining_hand(self):
        self.prepare(3)

        def game(window, size, payload, action, cancel, **kw):
            if kw["offset"] == 1 and action["action"] == "play_card":
                self.reader.obs["hand"] = []
                return "replan"
            return "accepted"

        self.send.side_effect = game
        self.panel.play.auto.invoke()
        self.wait(lambda: not self.panel.play.running)
        self.assertEqual(self.commands(), ["play_card", "play_card", "settle", "end_turn", "ended"])
        self.assertEqual((self.reader.calls, len(self.client.messages)), (2, 1))
        self.assertFalse(self.wait_ready.call_args.kwargs["next_turn"])

    def test_empty_hand_only_offers_automatic_pass(self):
        self.prepare(0)
        self.assertFalse(hasattr(self.overlay, "step"))
        self.assertFalse(hasattr(self.panel.play, "step"))
        self.assertEqual(self.client.messages, [])
        self.panel.play.auto.invoke()
        self.wait(lambda: not self.panel.play.running)
        self.assertEqual(self.commands(), ["end_turn", "ended"])

    def test_full_after_draw_passes_with_unread_block_and_waits_for_the_next_turn(self):
        obs = self.reader.obs
        obs["hand"] = [dict(name="耸肩无视", cost=1, upgraded=False)]
        obs["player"]["energy"] = 1
        self.client.value["target_index"] = None
        self.prepare()
        self.assertEqual(self.job["turn_plan"]["steps"][-1]["wait_for"], "draw")

        def game(window, size, payload, action, cancel, **kw):
            if action["action"] == "settle":
                after = self.reader.obs = deepcopy(obs)
                after["hand"] = [dict(name="防御", cost=1, upgraded=False) for _ in range(3)]
                after["player"].update(energy=0, block=None)
                self.reader.geometry["icon_gallery"] = {"rows": [dict(owner="player", index=0, blue_rim=False)]}
            if action["action"] == "next_turn":
                return "finished"
            return "accepted"

        self.send.side_effect = game
        self.overlay.full.invoke()
        self.wait(lambda: not self.panel.play.running)
        self.assertEqual(self.commands(), ["play_card", "settle", "end_turn", "ended", "next_turn"])
        self.assertEqual((self.reader.calls, len(self.client.messages)), (2, 1))
        call = self.send.call_args_list[2]
        self.assertIsNone(call.args[2]["player"]["block"])
        packet = json.loads(bridge.encode(call.args[2], call.args[3], **call.kwargs)[2:])
        self.assertEqual(packet["hand"], [[None, None]] * 3)
        self.assertEqual(packet["energy"], 0)
        self.assertEqual(len({c.kwargs["session"] for c in self.send.call_args_list}), 1)

    def test_unresolved_suffix_waits_for_recognition_and_discards_old_plan(self):
        self.prepare(3)
        # The bridge accepts the first card. The vision fixture deliberately
        # returns the exact same position, so the app must not submit it twice.
        locate_count = 0

        def uncertain(*args, **kwargs):
            nonlocal locate_count
            locate_count += 1
            if locate_count == 2:
                raise ValueError("目标不清")

        with patch("guanyi.exec.sts2.locate", side_effect=uncertain):
            self.overlay.full.invoke()
            self.wait(lambda: not self.panel.play.running)
        self.assertEqual(self.commands(), ["play_card", "settle"])
        self.assertEqual((self.reader.calls, len(self.client.messages)), (2, 2))
        self.assertIn("重复出牌", self.panel.tip.detail)
        path = self.panel.analysis_service.out_dir.parent / "executions" / (self.job["analysis_id"] + ".json")
        record = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(record["message"], "第 2 步未执行，目标不清")

    def test_cancel_while_settling_stops_before_next_card(self):
        self.prepare(3)

        def game(window, size, payload, action, cancel, **kw):
            cancel.set()
            return "accepted"

        self.send.side_effect = game
        self.panel.play.full.invoke()
        self.wait(lambda: not self.panel.play.running)
        self.assertEqual(self.commands(), ["play_card"])
        self.assertIn("已出 1 张", self.panel.tip.detail)
        self.assertEqual(self.reader.calls, 1)

    def test_failed_or_uncertain_input_is_not_retried(self):
        self.prepare(3)
        self.send.side_effect = RuntimeError("游戏未及时确认指令。")
        self.overlay.auto.invoke()
        self.wait()
        self.send.assert_called_once()
        self.assertEqual(self.reader.calls, 1)
        self.assertIn("不会重试", self.panel.tip.detail)
        self.assertFalse(self.panel.play.running)

    def test_stop_while_waiting_for_capture_discards_late_advice(self):
        self.prepare(3)
        entered, release = threading.Event(), threading.Event()
        read = self.reader.recognize
        def delayed(*args, **kwargs):
            entered.set()
            release.wait(3)
            return read(*args, **kwargs)
        self.reader.recognize = delayed
        self.send.side_effect = ["accepted", "replan", "accepted"]
        self.panel.play.auto.invoke()
        try:
            self.wait(entered.is_set)
            self.assertEqual(self.overlay.stop.cget("state"), "normal")
            self.overlay.close()
            self.assertFalse(self.panel.play.running)
        finally:
            release.set()
        self.wait(lambda: not self.panel.window_service.busy)
        self.assertEqual(self.commands(), ["play_card", "play_card", "settle"])
        self.assertEqual(len(self.client.messages), 1)

    def test_f8_cancels_before_dispatch(self):
        self.prepare()
        with patch("guanyi.exec.sts2.locate", side_effect=lambda *a, **kw: self.panel.play.cancel.set()):
            self.overlay.auto.invoke()
            self.wait(lambda: not self.panel.play.running)
        self.send.assert_not_called()

    def test_hotkey_conflict_never_arms(self):
        self.prepare()
        with patch("guanyi.ui.play_controls.StopKey.start", return_value=False):
            self.overlay.auto.invoke()
        self.assertIn("F8", self.panel.tip.detail)
        self.assertFalse(self.panel.play.running)
        self.send.assert_not_called()

    def test_local_protocol_contains_only_one_action_and_guards(self):
        self.prepare()
        packet = bridge.encode(self.job["input"]["payload"], self.job["turn_plan"]["steps"][0])
        self.assertEqual(int.from_bytes(packet[:2], "little"), len(packet)-2)
        msg = json.loads(packet[2:])
        self.assertEqual((msg["card"], msg["target"], msg["enemy"]), ("打击", 0, "敌人"))
        self.assertEqual(set(msg), {"session", "batch", "offset", "energy", "start",
                                    "card", "upgraded", "cost", "target", "index", "enemy",
                                    "action", "issued", "turn", "count", "enemies", "alive"})

    def test_auto_scope_pins_session_models_and_expected_turn(self):
        self.prepare(3)
        turn = AutoTurn(full=True)
        turn.check(self.job, self.panel.result)
        turn.advance(Outcome(True, "", played=2))
        with self.assertRaisesRegex(ValueError, "重复出牌"):
            turn.check(self.job, self.panel.result)
        self.job = deepcopy(self.job)
        self.job["input"]["payload"]["hand"] = self.job["input"]["payload"]["hand"][2:]
        turn.check(self.job, self.panel.result)
        for field in ("turn", "run", "model"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                bad = deepcopy(self.job)
                if field == "turn":
                    bad["input"]["payload"]["turn"] += 1
                elif field == "run":
                    bad["run_id"] = "other"
                else:
                    bad["settings"]["model"] = "other"
                turn.check(bad, self.panel.result)
        turn.advance(Outcome(True, "", played=1, ended_turn=True))
        self.job["input"]["payload"]["turn"] += 1
        turn.check(self.job, self.panel.result)
        self.assertEqual((turn.count, turn.turns), (3, 1))


class BridgeTests(unittest.TestCase):
    def test_only_busy_is_polled_never_retry_uncertain(self):
        cancel = threading.Event()
        with patch.object(bridge, "_request", side_effect=[10, 0]) as send:
            self.assertEqual(bridge.send(None, None, {}, {"action": "play_card"}, cancel), "accepted")
            self.assertEqual(send.call_count, 2)
        for status in (8, 9, 1, TimeoutError("timeout")):
            with patch.object(bridge, "_request", side_effect=[status, 0]) as send:
                with self.assertRaises((RuntimeError, TimeoutError)):
                    bridge.send(None, None, {}, {"action": "end_turn"}, cancel)
                send.assert_called_once()

    def test_wait_for_turn_cancel_is_immediate(self):
        cancel = threading.Event()

        def busy(*args):
            cancel.set()
            return 10

        with patch.object(bridge, "_request", side_effect=busy) as send:
            with self.assertRaisesRegex(ValueError, "停止"):
                bridge.send(None, None, {}, {"action": "next_turn"}, cancel)
            send.assert_called_once()
