"""Synthetic STS2 geometry only. No images from the game or real inputs."""

import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from guanyi.core.errors import UnreadFrame
from guanyi.exec.sts2 import _slots, check_before, locate, wait_ready
from guanyi.vision.hand_geometry import gray_badge_centers, red_badge_centers


def battle(cards="abc", energy=3, *, glow=True):
    picture = Image.new("RGB", (1280, 720), "#191928")
    draw = ImageDraw.Draw(picture)
    draw.rectangle((1080, 560, 1198, 601), fill="#344e6e")
    for x in range(1100, 1170, 11):
        draw.rectangle((x, 570, x+5, 585), fill="white")
    draw.rectangle((80, 564, 80+energy*10, 604), fill="white")
    for i, card in enumerate(cards):
        x, y = 575+(2*i-len(cards)+1)*58, 580
        if card == "_":
            continue
        draw.ellipse((x-15, y-15, x+15, y+15), fill="red")
        draw.rectangle((x-2, y-7, x+2, y+7), fill="white")
        if glow:
            draw.line((x+15, y-8, x+72, y-8), fill="cyan", width=4)
        box = (x+27, y+39, x+73, y+86)
        if card == "a":
            draw.line(box, fill="white", width=6)
        elif card == "b":
            draw.ellipse(box, outline="white", width=4)
        else:
            draw.line((x+28, y+85, x+70, y+40), fill="white", width=6)
    return picture


class CombatControlTests(unittest.TestCase):
    def test_wide_fan_keeps_leftmost_badge_but_requires_all_seven(self):
        hand = [dict(name=c, cost=1) for c in "abcdefg"]
        def cropped(cards):
            return battle(cards).crop((40, 0, 1240, 720))
        self.assertEqual(list(_slots(cropped("abcdefg"), hand)), list(range(7)))
        with self.assertRaises(UnreadFrame):
            _slots(cropped("_bcdefg"), hand)

    def test_later_funded_play_does_not_require_a_pre_payment_glow(self):
        dark = battle(glow=False)
        payload = dict(self.payload, player=dict(energy=0))
        action = dict(self.action, target_index=None, cost=1)
        locate(dark, payload, action, after_play=True)
        with self.assertRaises(UnreadFrame):
            locate(dark, payload, action)
        with self.assertRaises(UnreadFrame):
            locate(dark, self.payload, action, after_play=True)
        with self.assertRaises(UnreadFrame):
            locate(battle("a_c", glow=False), payload, action, after_play=True)
        payload["hand"][1]["playable"] = False
        with self.assertRaises(UnreadFrame):
            locate(dark, payload, action, after_play=True)

    def setUp(self):
        self.picture = battle()
        self.action = dict(action="play_card", card_index=1, target_index=0)
        self.payload = dict(scene="combat", hand=[dict(name=c, cost=1) for c in "abc"],
                            enemies=[dict(name="甲", hp=10)], player=dict(energy=3))
        self.monster = dict(index=0, applied=True, span=[440, 550], anchor=[440, 225],
                            candidate=dict(name="甲"))
        self.reading = dict(observation=self.payload, image=dict(submitted_size=[640, 360]),
                            icon_gallery=dict(rows=[dict(owner="player", span=[70, 140], anchor=[70, 225]),
                                                    dict(self.monster, owner="enemy")]),
                            monster_gallery=dict(rows=[self.monster]))

    def test_slot_and_enemy_identity_even_with_dim_outline(self):
        check_before(self.picture, self.picture, recognition=self.reading)
        locate(self.picture, self.payload, self.action, recognition=self.reading)
        ImageDraw.Draw(self.picture).line((590, 572, 647, 572), fill="#188c85", width=4)
        locate(self.picture, self.payload, dict(self.action, target_index=None))

    def test_end_turn_checks_controls_not_an_affordable_card(self):
        action = dict(action="end_turn", card_index=None, target_index=None)
        locate(battle(glow=False), self.payload, action)
        locate(battle(""), dict(self.payload, hand=[]), action)
        with self.assertRaises(ValueError):
            locate(self.picture, dict(self.payload, hand=None), action)
        with self.assertRaises(ValueError):
            locate(Image.new("RGB", self.picture.size), self.payload, action)

    def test_unmarked_cards_cannot_shift_the_selected_slot(self):
        self.payload["hand"][1] = dict(name="无费用标", cost=None, playable=False)
        with self.assertRaises(ValueError):
            locate(battle("a_c"), self.payload, self.action, recognition=self.reading)
        action = dict(self.action, card_index=2, target_index=None)
        locate(battle("a_c"), self.payload, action)
        with self.assertRaises(ValueError):
            locate(battle("ac"), self.payload, action)

    def test_only_one_price_between_permanently_unplayable_cards(self):
        for i in range(3):
            hand = [dict(name="藏宝图", cost=None), dict(name="晕眩", cost=None)]
            hand.insert(i, dict(name="打击", cost=1))
            payload = dict(self.payload, hand=hand)
            action = dict(self.action, card_index=i)
            cards = "_"*i + "a" + "_"*(2-i)
            with self.subTest(slot=i):
                locate(battle(cards), payload, action, recognition=self.reading)
                for bad in (battle("___"), battle(cards[::-1] if i != 1 else "a__"),
                            battle("abc"), battle(cards, glow=False)):
                    with self.assertRaises(UnreadFrame):
                        locate(bad, payload, action, recognition=self.reading)
                with self.assertRaises(UnreadFrame):
                    locate(battle(cards), payload, dict(action, card_index=(i+1)%3), recognition=self.reading)
                for unknown in (dict(name="打击", cost=None, playable=False),
                                dict(name="打击", cost=None, cost_marked=False),
                                dict(name="未知", cost=None)):
                    hand[(i+1)%3] = unknown
                    with self.assertRaises(UnreadFrame):
                        locate(battle(cards), payload, action, recognition=self.reading)

    def test_applied_single_enemy_identity_must_match_the_same_bar(self):
        hit = dict(name="甲", id="A", identity_only=True)
        row = dict(self.monster, candidate=None, post_candidate=hit)
        gallery = dict(aligned_rows=True, rows=[row])
        r = dict(self.reading, monster_gallery=gallery)
        locate(self.picture, self.payload, self.action, recognition=r)
        for change in (dict(applied=False), dict(conflict=True), dict(anchor=[440, 200]),
                       dict(span=[441, 550]), dict(post_candidate=dict(hit, name="乙")),
                       dict(post_candidate=dict(hit, identity_only=False)), dict(post_candidate=None)):
            with self.subTest(change=change), self.assertRaises(UnreadFrame):
                gallery["rows"] = [dict(row, **change)]
                locate(self.picture, self.payload, self.action, recognition=r)
        gallery["rows"] = [row]
        with self.assertRaises(UnreadFrame):
            locate(self.picture, self.payload, self.action, recognition=dict(r, icon_gallery={}))
        with self.assertRaises(UnreadFrame):
            locate(self.picture, dict(self.payload, enemies=[dict(name=None, hp=10)]),
                   self.action, recognition=r)
        self.payload["enemies"].append(dict(name="乙", hp=10))
        another = dict(row, index=1, anchor=[560, 225], span=[560, 630], candidate=dict(name="乙"))
        gallery["rows"].append(another)
        r["icon_gallery"]["rows"].append(dict(another, owner="enemy"))
        with self.assertRaises(UnreadFrame):
            locate(self.picture, self.payload, self.action, recognition=r)

    def test_extra_gray_price_invalidates_a_single_red_price(self):
        picture = battle("_a_")
        hand = [dict(name="晕眩", cost=None), dict(name="打击", cost=1), dict(name="藏宝图", cost=None)]
        draw = ImageDraw.Draw(picture)
        draw.ellipse((446, 567, 472, 593), fill="#989898")
        draw.rectangle((455, 573, 463, 587), fill="#5c5440")
        draw.rectangle((458, 575, 460, 585), fill="#fff6e2")
        self.assertEqual(gray_badge_centers(picture), [(459, 580)])
        with self.assertRaises(UnreadFrame):
            _slots(picture, hand)

    def test_unplayable_banner_without_price_does_not_hide_neighbour_badge(self):
        action = dict(self.action, card_index=2, target_index=None)
        for cost in (None, 1):
            self.payload["hand"][1] = dict(name="藏宝图", cost=cost)
            picture = battle("a_c")
            ImageDraw.Draw(picture).rectangle((595, 574, 676, 586), fill="#ff994e")
            self.assertEqual(len(red_badge_centers(picture, allow_orange=True)), 1)
            locate(picture, self.payload, action)
            with self.assertRaises(UnreadFrame):
                locate(picture, self.payload, dict(action, card_index=1))
        self.payload["hand"][1] = dict(name="打击", cost=None)
        with self.assertRaises(UnreadFrame):
            locate(picture, self.payload, action)

    def test_bar_ends_may_touch_only_with_distinct_verified_rows(self):
        self.payload["enemies"].append(dict(name="乙", hp=9))
        right = dict(index=1, applied=True, span=[549, 650], anchor=[549, 198], candidate=dict(name="乙"))
        self.reading["monster_gallery"]["rows"].append(right)
        self.reading["icon_gallery"]["rows"].append(dict(right, owner="enemy"))
        locate(self.picture, self.payload, self.action, recognition=self.reading)
        for change in (dict(anchor=[549, 225]), dict(anchor=None), dict(span=[525, 650]),
                       dict(applied=False), dict(conflict=True), dict(span=[550, 650])):
            with self.subTest(change=change):
                self.reading["monster_gallery"]["rows"][1] = dict(right, **change)
                with self.assertRaises(UnreadFrame):
                    locate(self.picture, self.payload, self.action, recognition=self.reading)

    def test_overlay_and_bar_failures_have_different_diagnostics(self):
        self.payload["tooltips"] = [{"owner":"unknown"}]
        with self.assertRaisesRegex(UnreadFrame, "外部面板"):
            check_before(self.picture, self.picture, recognition=self.reading)

    def test_mixed_gray_and_red_badges_preserve_the_original_slots(self):
        for slot in range(3):
            picture = battle()
            x = 575 + (slot-1)*116
            draw = ImageDraw.Draw(picture)
            draw.ellipse((x-15, 565, x+15, 595), fill="#191928")
            draw.ellipse((x-13, 567, x+13, 593), fill="#989898")
            draw.rectangle((x-4, 573, x+4, 587), fill="#5c5440")
            draw.rectangle((x-1, 575, x+1, 585), fill="#fff6e2")
            self.assertEqual(gray_badge_centers(picture), [(x, 580)])
            self.assertEqual(len(red_badge_centers(picture)), 2)
            for index in range(3):
                locate(picture, self.payload, dict(self.action, card_index=index), recognition=self.reading)
            draw.line((x+15, 572, x+72, 572), fill="#191928", width=5)
            with self.assertRaisesRegex(UnreadFrame, "亮边"):
                locate(picture, self.payload, dict(self.action, card_index=slot), recognition=self.reading)

    def test_gap_gray_scenery_or_off_center_badge_never_substitute_for_a_slot(self):
        for x, digit, outline in [(575, None, True), (575, "white", True), (575, "#fff6e2", False),
                                  (605, "#fff6e2", True)]:
            picture = battle("a_c")
            draw = ImageDraw.Draw(picture)
            draw.ellipse((x-13, 567, x+13, 593), fill="#989898")
            if outline:
                draw.rectangle((x-4, 573, x+4, 587), fill="#5c5440")
            if digit:
                draw.rectangle((x-1, 575, x+1, 585), fill=digit)
            with self.assertRaises(ValueError):
                locate(picture, self.payload, dict(self.action, card_index=2), recognition=self.reading)

    def test_missing_glow_wrong_action_or_overlay_refuses_play(self):
        for image, payload, action in [
            (battle(glow=False), self.payload, self.action),
            (battle(), dict(self.payload, tooltips=[{}]), self.action),
            (battle(), self.payload, dict(self.action, card_index=True)),
            (battle(), self.payload, dict(self.action, action="end_turn")),
            (battle(), self.payload, dict(self.action, target_index=-1)),
            (battle("ac"), self.payload, self.action),
        ]:
            with self.assertRaises(ValueError):
                locate(image, payload, action, recognition=self.reading)

    def test_ambiguous_or_unmatched_enemy_has_no_default_target(self):
        for overrides in [dict(index=1), dict(conflict=True), dict(candidate=None),
                          dict(applied=False), dict(candidate=dict(name="乙"))]:
            row = dict(self.monster, **overrides)
            reading = dict(self.reading, monster_gallery=dict(rows=[row]))
            with self.assertRaises(UnreadFrame):
                locate(self.picture, self.payload, self.action, recognition=reading)
        self.reading["image"]["submitted_size"] = [400, 360]
        with self.assertRaises(ValueError):
            check_before(self.picture, self.picture, recognition=self.reading)

    def test_second_enemy_requires_disjoint_ordered_bars(self):
        self.payload["enemies"].append(dict(name="乙", hp=9))
        right = dict(index=1, applied=True, span=[555, 629], candidate=dict(name="乙"))
        self.reading["monster_gallery"]["rows"].append(right)
        action = dict(self.action, target_index=1)
        locate(self.picture, self.payload, action, recognition=self.reading)
        right["span"][0] = 535
        with self.assertRaises(ValueError):
            locate(self.picture, self.payload, action, recognition=self.reading)

    def test_before_requires_unchanged_hud_hand_and_energy(self):
        for other in [battle("bac"), battle(energy=2), battle().resize((1290, 720))]:
            with self.assertRaises(ValueError):
                check_before(self.picture, other, recognition=self.reading)
        for x, y in [(1100, 570), (145, 450), (930, 454)]:
            changed = battle()
            ImageDraw.Draw(changed).rectangle((x, y, x+8, y+8), fill="black" if y > 500 else "white")
            with self.assertRaises(ValueError):
                check_before(self.picture, changed, recognition=self.reading)

    def test_cyan_end_turn_pulse_does_not_change_the_turn_number(self):
        after = battle()
        ImageDraw.Draw(after).rectangle((1082, 562, 1196, 598), outline="cyan", width=5)
        check_before(self.picture, after, recognition=self.reading)


class ReadyTests(unittest.TestCase):
    def setUp(self):
        self.cancel = Mock()
        self.cancel.wait.return_value = self.cancel.is_set.return_value = False
        self.image = battle()

    def test_new_turn_needs_no_enemy_frame_or_button_change(self):
        capture = Mock(return_value=self.image)
        self.assertEqual(wait_ready(capture, self.image, self.cancel, next_turn=True), "ready")
        self.assertEqual(capture.call_count, 3)

    def test_deal_animation_and_transient_prompt_reset_the_quiet_intervals(self):
        after = battle("bc", 2)
        prompt = Image.new("RGB", self.image.size)
        capture = Mock(side_effect=[self.image, self.image, after, prompt, after, after, after])
        self.assertEqual(wait_ready(capture, self.image, self.cancel), "ready")
        self.assertEqual(capture.call_count, 7)

    def test_bar_changes_delay_readiness(self):
        after = self.image.copy()
        ImageDraw.Draw(after).rectangle((800, 470, 818, 490), fill="white")
        capture = Mock(side_effect=[self.image, self.image, after, after, after])
        with patch("guanyi.exec.sts2._bar_layout", return_value=[(600, 360, 680)]):
            self.assertEqual(wait_ready(capture, self.image, self.cancel), "ready")
        self.assertEqual(capture.call_count, 5)

    def test_only_explicit_end_signal_can_end_combat(self):
        self.assertEqual(wait_ready(lambda: "ended", self.image, self.cancel), "ended")
        with self.assertRaises(ValueError):
            wait_ready(lambda: None, self.image, self.cancel)
        with patch("guanyi.exec.sts2.time.monotonic", side_effect=[0, 1, 6]):
            with self.assertRaisesRegex(ValueError, "超时"):
                wait_ready(lambda: Image.new("RGB", self.image.size), self.image, self.cancel)

    def test_cancellation_before_or_during_capture(self):
        capture = Mock(return_value=self.image)
        self.cancel.wait.return_value = True
        self.assertEqual(wait_ready(capture, self.image, self.cancel), "cancelled")
        capture.assert_not_called()
        self.cancel.wait.return_value = False
        self.cancel.is_set.return_value = True
        self.assertEqual(wait_ready(capture, self.image, self.cancel), "cancelled")
        capture.assert_called_once()
