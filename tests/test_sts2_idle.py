"""Synthetic HUD shapes. No game assets, model calls, or live windows."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
from threading import Event

from PIL import Image, ImageDraw

from guanyi.app.window_vision_service import WindowVisionService
from guanyi.vision.sts2_idle import (bars_changed, choosing_card, combat_ready, covered_by_tooltip, dealing, hand_changed,
                                      raised_card, same_combat_view)
from test_window_capture import FakeBackend
from test_vision import valid_observation


def combat_image(offset=0):
    picture = Image.new("RGB", (1280, 720), "#152618")
    draw = ImageDraw.Draw(picture)
    draw.rectangle((823, 308+offset, 842, 324+offset), fill="#df3030")
    draw.rectangle((807, 320+offset, 811, 332+offset), fill="white")
    draw.rectangle((274+offset, 360, 283+offset, 389), fill="#986745")
    return picture


class Reader:
    def __init__(self):
        self.calls = 0

    def recognize(self, path, game):
        self.calls += 1
        return dict(ok=True, status="recognized", game_profile="sts2", backend="local",
                    image=dict(submitted_size=[1280, 720]), observation=valid_observation(),
                    icon_gallery={"rows":[dict(owner="player", anchor=[239, 481]),
                                          dict(owner="enemy", anchor=[815, 481], span=[815, 970])]},
                    monster_gallery={"rows":[dict(intent_source_box=[750, 260, 900, 370])]})


class IdleTests(unittest.TestCase):
    def setUp(self):
        self.picture = combat_image()
        self.reading = Reader().recognize(None, "sts2")

    def test_bobbing_intent_and_sprite_do_not_require_another_read(self):
        self.assertTrue(same_combat_view(self.picture, combat_image(8), self.reading))
        self.assertFalse(same_combat_view(self.picture, self.picture.resize((1200, 720)), self.reading))
        self.assertFalse(same_combat_view(self.picture, combat_image(8), dict(self.reading, icon_gallery={})))
        self.assertFalse(same_combat_view(self.picture, combat_image(8), dict(self.reading, game_profile="generic")))

    def test_fading_name_requires_unchanged_status_glyph_and_counter(self):
        row = self.reading["icon_gallery"]["rows"][1]
        row.update(span=[800, 1080], matches=[dict(center=[831, 502], applied=True, slot=0)])
        self.reading["observation"]["enemies"][0]["statuses"] = [dict(name="测试", amount=1)]
        before = self.picture.copy()
        draw = ImageDraw.Draw(before)
        draw.ellipse((823, 489, 839, 506), fill="#f3c830")
        draw.rectangle((844, 503, 846, 511), fill="#ff5311")
        after = before.copy()
        after.paste(before.crop((800, 486, 852, 514)).point(lambda x: round(.7*x)), (800, 486))
        draw = ImageDraw.Draw(after)
        for x in range(916, 960, 10):
            draw.rectangle((x, 490, x+6, 502), fill="#aba990")
        self.assertTrue(same_combat_view(before, after, self.reading))
        for x, y in [(844, 505), (828, 494), (929, 485), (872, 498), (916, 495)]:
            changed = after.copy()
            ImageDraw.Draw(changed).rectangle((x, y, x+4, y+5), fill="white")
            self.assertFalse(same_combat_view(before, changed, self.reading), (x, y))

    def test_small_hud_changes_are_not_averaged_away(self):
        for field, x, y in (("turn", 1170, 600), ("energy", 88, 593), ("card", 575, 616),
                            ("player", 244, 479), ("status", 860, 506), ("enemy", 832, 480),
                            ("intent number", 807, 328), ("top bar", 180, 68)):
            with self.subTest(field=field):
                changed = combat_image(8)
                ImageDraw.Draw(changed).rectangle((x, y, x+5, y+9), fill="black" if field=="intent number" else "white")
                self.assertFalse(same_combat_view(self.picture, changed, self.reading))
        changed = combat_image()
        ImageDraw.Draw(changed).rectangle((823, 308, 842, 324), fill="blue")
        self.assertFalse(same_combat_view(self.picture, changed, self.reading))

    def test_coloured_intent_without_digit_can_bob_but_must_not_change_colour(self):
        def glyph(offset, colour):
            image = combat_image(offset)
            draw = ImageDraw.Draw(image)
            draw.rectangle((805, 320+offset, 814, 332+offset), fill="#152618")
            draw.rectangle((823, 308+offset, 842, 324+offset), fill=colour)
            return image
        before = glyph(0, "red")
        self.assertTrue(same_combat_view(before, glyph(-5, "red"), self.reading))
        self.assertFalse(same_combat_view(before, glyph(-5, "blue"), self.reading))

    def test_stacked_tooltip_only_defers_with_stable_player_hud(self):
        changed = combat_image(6)
        for y in (360, 436, 460, 548):
            ImageDraw.Draw(changed).line((850, y, 1070, y), fill="white", width=2)
        self.assertTrue(covered_by_tooltip(self.picture, changed))
        ImageDraw.Draw(changed).rectangle((84, 570, 88, 580), fill="white")
        self.assertFalse(covered_by_tooltip(self.picture, changed))

    def test_button_may_bob_but_turn_number_and_pile_counts_must_still_match(self):
        def picture(dy):
            im = combat_image()
            d = ImageDraw.Draw(im)
            d.rectangle((1070, 559+dy, 1190, 615+dy), fill="#415573")
            for x in range(1090, 1180, 11):
                d.rectangle((x, 575+dy, x+4, 588+dy), fill="white")
            return im
        before, after = picture(0), picture(5)
        self.assertTrue(same_combat_view(before, after, self.reading))
        for x, y in ((1134, 580), (1240, 665), (660, 604)):
            changed = after.copy()
            ImageDraw.Draw(changed).rectangle((x, y, x+4, y+9), fill="black" if x==1134 else "white")
            self.assertFalse(same_combat_view(before, changed, self.reading))

    def test_deal_uses_only_settled_frame_and_never_merges_hands(self):
        window, reader = FakeBackend(), Reader()
        opened = self.picture.copy()
        ImageDraw.Draw(opened).rectangle((683, 562, 748, 654), fill="white")
        self.assertTrue(hand_changed(self.picture, opened))
        self.assertFalse(hand_changed(self.picture, combat_image(7)))
        with tempfile.TemporaryDirectory() as root:
            service = WindowVisionService(reader, window, root)
            def captures(images):
                return Mock(side_effect=[(im, window.window) for im in images])
            window.capture = captures([self.picture, opened, opened])
            result = service.run_once(window.window, stabilize=True)
            self.assertEqual((result["stability_checks"], reader.calls), (2, 1))
            with Image.open(result["capture_path"]) as saved:
                self.assertEqual(saved.tobytes(), opened.tobytes())
            window.capture = captures([self.picture, opened] * 3)
            result = service.run_once(window.window, stabilize=True)
            self.assertEqual(result["status"], "settling")
            self.assertEqual(result["stability_signals"], ["hand"] * 4)
            self.assertIsNone(result["capture_path"])
            self.assertEqual(reader.calls, 1)
            cancel = Event()
            def capture(_):
                cancel.set()
                return opened, window.window
            window.capture = capture
            self.assertEqual(service.run_once(window.window, cancel=cancel, stabilize=True)["status"], "stopped")
            self.assertEqual(reader.calls, 1)

    def test_random_hits_wait_for_two_stable_intervals_and_recheck_before_display(self):
        window, reader = FakeBackend(), Reader()
        paid = self.picture.copy()
        ImageDraw.Draw(paid).rectangle((84, 570, 98, 590), fill="white")
        hit = paid.copy()
        ImageDraw.Draw(hit).rectangle((838, 478, 842, 486), fill="white")
        self.assertFalse(hand_changed(paid, hit))
        hover = hit.copy()
        ImageDraw.Draw(hover).rectangle((837, 495, 905, 513), fill="white")
        self.assertFalse(bars_changed(hit, hover, self.reading))
        self.assertTrue(bars_changed(paid, hit, self.reading))
        with tempfile.TemporaryDirectory() as root:
            service = WindowVisionService(reader, window, root)
            window.picture = self.picture
            before = service.run_once(window.window)
            options = dict(wait_for_effect=True, stabilize=True, previous_hash=before["capture_hash"])
            self.assertEqual(service.run_once(window.window, **options)["status"], "unchanged")
            def captures(*images):
                return Mock(side_effect=[(im, window.window) for im in images])
            window.capture = captures(paid, hit, paid, hit, hit)
            moving = service.run_once(window.window, **options)
            self.assertEqual(moving["status"], "settling")
            self.assertIsNone(moving["capture_path"])
            self.assertEqual(reader.calls, 1)
            window.capture = captures(paid, paid, hit, hit, hit, hit, paid)
            ready = service.run_once(window.window, **options)
            self.assertEqual((ready["stability_checks"], reader.calls), (4, 2))
            with Image.open(ready["capture_path"]) as saved:
                self.assertEqual(saved.tobytes(), hit.tobytes())
            self.assertTrue(service.check_hand(window.window, ready["capture_hash"]))
            self.assertFalse(service.check_hand(window.window, ready["capture_hash"]))

    def test_recheck_transient_motion_only_against_original_frame(self):
        window, reader = FakeBackend(), Reader()
        window.picture = self.picture
        moving = self.picture.copy()
        ImageDraw.Draw(moving).rectangle((505, 568, 621, 670), fill="white")
        with tempfile.TemporaryDirectory() as root:
            service = WindowVisionService(reader, window, root)
            original = service.run_once(window.window)
            window.capture = Mock(side_effect=[(picture, window.window)
                                               for picture in (moving, self.picture, moving, moving)])
            self.assertTrue(service.check_hand(window.window, original["capture_hash"]))
            self.assertFalse(service.check_hand(window.window, original["capture_hash"]))
            self.assertEqual(reader.calls, 1)

    def test_selection_keeps_reference_until_both_dimmed_controls_return(self):
        before = self.picture.copy()
        d = ImageDraw.Draw(before)
        d.ellipse((80, 552, 120, 598), fill="orange")
        d.rectangle((1110, 563, 1180, 575), fill="white")
        selecting = self.picture.copy()
        self.assertFalse(choosing_card(before, selecting))
        d = ImageDraw.Draw(selecting)
        d.rectangle((565, 581, 760, 696), fill="orange")
        d.ellipse((530, 570, 560, 600), fill="#da3115")
        d.rectangle((543, 579, 547, 593), fill="white")
        self.assertTrue(choosing_card(before, selecting))
        window, reader = FakeBackend(), Reader()
        with tempfile.TemporaryDirectory() as root:
            service = WindowVisionService(reader, window, root)
            window.picture = before
            first = service.run_once(window.window)
            window.picture = selecting
            options = dict(previous_hash=first["capture_hash"], compare_combat=True)
            pending = service.run_once(window.window, **options)
            self.assertEqual(pending["status"], "settling")
            self.assertTrue(pending["choosing_card"])
            self.assertIsNone(pending["capture_path"])
            self.assertEqual(reader.calls, 1)
            d.rectangle((1110, 563, 1180, 575), fill="white")
            self.assertFalse(choosing_card(before, selecting))
            self.assertEqual(service.run_once(window.window, **options)["status"], "recognized")
            self.assertEqual(reader.calls, 2)

    def test_raised_card_without_tooltip_requires_both_outline_and_badge(self):
        d = ImageDraw.Draw(self.picture)
        d.line([(500, 463), (500, 425), (663, 425), (663, 463)], fill="#26e9dc", width=4)
        self.assertFalse(raised_card(self.picture))
        d.ellipse((486, 428, 515, 456), fill="#d4421e")
        self.assertTrue(raised_card(self.picture))
        window, reader = FakeBackend(), Reader()
        window.picture = self.picture
        with tempfile.TemporaryDirectory() as root:
            service = WindowVisionService(reader, window, root)
            result = service.run_once(window.window, stabilize=True)
            self.assertEqual(result["status"], "occluded")
            self.assertEqual(reader.calls, 0)

    def test_moving_status_card_trim_keeps_digits_and_card_art_sensitive(self):
        def frame(offset):
            image = self.picture.copy()
            draw = ImageDraw.Draw(image)
            for x in (380, 650, 770):
                # A long, gold strand shifts a few pixels along a stationary card.
                draw.rectangle((x+offset, 569, x+offset+8, 682), fill="#d1ab69")
                draw.rectangle((x+offset, 567, x+98+offset, 573), fill="#aa902b")
            draw.ellipse((475, 586, 505, 616), fill="#da3115")
            draw.rectangle((488, 594, 492, 608), fill="white")
            return image

        original, moved = frame(0), frame(4)
        self.assertFalse(hand_changed(original, moved))
        self.assertFalse(hand_changed(moved, original))
        for box in [(399, 597, 435, 642), (691, 580, 708, 592), (489, 592, 493, 606),
                    (87, 584, 93, 599), (930, 566, 945, 673)]:
            other = moved.copy()
            ImageDraw.Draw(other).rectangle(box, fill="black" if box[0] == 489 else "#d1ab69")
            with self.subTest(box=box):
                self.assertTrue(hand_changed(original, other))
        window, reader = FakeBackend(), Reader()
        window.capture = Mock(side_effect=[(im, window.window) for im in (original, moved, original)])
        with tempfile.TemporaryDirectory() as root:
            service = WindowVisionService(reader, window, root)
            result = service.run_once(window.window, stabilize=True)
            self.assertEqual((result["stability_checks"], reader.calls), (1, 1))
            self.assertTrue(service.check_hand(window.window, result["capture_hash"]))

    def test_energy_or_card_digit_change_invalidates_a_stable_hand(self):
        d = ImageDraw.Draw(self.picture)
        d.ellipse((475, 586, 505, 616), fill="#da3115")
        d.rectangle((488, 594, 492, 608), fill="white")
        for x, y in ((90, 590), (490, 600)):
            other = self.picture.copy()
            ImageDraw.Draw(other).rectangle((x-2, y-5, x+2, y+5), fill="white" if x==90 else "black")
            self.assertTrue(hand_changed(self.picture, other))

    def test_between_battles_is_local_and_uses_visible_signals_to_resume(self):
        window, reader = FakeBackend(), Reader()
        window.picture = self.picture
        self.assertFalse(combat_ready(window.picture))
        with tempfile.TemporaryDirectory() as root:
            service = WindowVisionService(reader, window, root)
            result = service.run_once(window.window, waiting_for_battle=True)
            self.assertEqual(result["status"], "between")
            self.assertIsNone(result["capture_path"])
            self.assertEqual(reader.calls, 0)
            for x in (490, 610):
                d = ImageDraw.Draw(window.picture)
                d.ellipse((x-15, 586, x+15, 616), fill="#da3115")
                d.rectangle((x-2, 594, x+2, 608), fill="white")
            self.assertTrue(combat_ready(window.picture))
            self.assertTrue(dealing(window.picture))
            result = service.run_once(window.window, stabilize=True, wait_for_turn=True)
            self.assertEqual(result["status"], "settling")
            self.assertEqual(reader.calls, 0)
            d.rectangle((1070, 559, 1190, 615), fill="#415573")
            self.assertFalse(dealing(window.picture))
            service.run_once(window.window, waiting_for_battle=True)
            self.assertEqual(reader.calls, 1)

    def test_only_opted_in_continuous_cycle_uses_reference_and_never_chains_drift(self):
        window, reader = FakeBackend(), Reader()
        with tempfile.TemporaryDirectory() as root:
            service = WindowVisionService(reader, window, Path(root))
            window.picture = self.picture
            first = service.run_once(window.window, backend="local")
            ref = first["capture_hash"]
            window.picture = combat_image(8)
            second = service.run_once(window.window, backend="local", previous_hash=ref, compare_combat=True)
            self.assertEqual(second["comparison"], "sts2_hud")
            self.assertIsNone(second["capture_path"])
            self.assertEqual(second["reference_hash"], ref)
            self.assertNotEqual(second["capture_hash"], ref)
            self.assertEqual(reader.calls, 1)
            window.picture = combat_image(10)
            service.run_once(window.window, backend="local", previous_hash=second["capture_hash"], compare_combat=True)
            self.assertEqual(reader.calls, 2)
            service.run_once(window.window, backend="local")
            self.assertEqual(reader.calls, 3)
            window.picture = self.picture
            service.run_once(window.window, backend="local", previous_hash=ref, compare_combat=False)
            self.assertEqual(reader.calls, 3)  # exact same digest still uses the generic path
            window.picture = combat_image(8)
            service.run_once(window.window, backend="local", previous_hash=ref)
            self.assertEqual(reader.calls, 4)
