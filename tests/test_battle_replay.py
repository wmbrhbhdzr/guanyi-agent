"""Keep confirmation events separate from ground truth in sequence evaluation."""

import json
from pathlib import Path
import tempfile
import unittest

from scripts.eval_battle_memory import replay
from scripts.eval_hybrid import sha
from test_battle_memory import HIDDEN, KNOWN, WINDOW, reading


def frame(n, enemy=HIDDEN, name="甲", identity="a", battle="first"):
    return dict(type="frame", id=str(n), at_s=n, result=reading(n, enemy),
                truth=dict(names=[name], identities=[identity], battle=battle))


def confirm(n, **options):
    return dict(type="confirm", frame=str(n), at_s=n+.1, **options)


class ReplayTests(unittest.TestCase):
    def test_only_prior_confirmations_can_help(self):
        events = [frame(1, KNOWN), frame(2), confirm(2, edits=[[["enemies", 0, "name"], "甲"]]),
                  frame(3), confirm(3, adopt=[0]), frame(4, name=None),
                  dict(type="reopen", at_s=4.1, frame="2"), frame(5),
                  dict(type="reset", at_s=5.1), frame(6, battle="second")]
        report = replay(events)
        self.assertEqual(report["memory"], dict(correct=1, wrong=0, missing=4, abstained=3,
                                                 unlabelled=1, unlabelled_candidates=1,
                                                 identity_mismatches=0, cross_battle=0))
        self.assertEqual(report["precision"], 1)
        self.assertEqual(report["coverage"], .25)
        self.assertEqual(report["extra_model_calls"], 0)
        self.assertIsNone(report["archived_capture"])
        self.assertEqual(report["frames"][3]["memory"]["rows"][0]["verified_frame_seq"], 2)
        self.assertEqual(report["frames"][3]["memory"]["rows"][0]["source_revision"], 2)

    def test_scoring_never_provides_current_names_or_boundaries(self):
        events = [frame(1, KNOWN), confirm(1), frame(2, identity="b"), frame(3, name="乙", battle="next")]
        report = replay(events)
        # Deliberately indistinguishable inputs, no visible boundary or explicit reset.
        self.assertEqual(report["memory"]["identity_mismatches"], 1)
        self.assertEqual(report["memory"]["cross_battle"], 1)
        self.assertEqual(report["memory"]["correct"], 1)
        self.assertEqual(report["memory"]["wrong"], 1)
        self.assertEqual(report["precision"], .5)
        self.assertEqual(report["coverage"], .5)

    def test_reject_future_events_duplicate_frames_and_time_reversal(self):
        for events in ([confirm(1)], [frame(1), frame(1)], [frame(2), frame(1)]):
            with self.assertRaises(ValueError):
                replay(events)

    def test_frozen_window_record_scored_once_with_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"window.json"
            result = reading(1, KNOWN)
            result.update(attempts=2, capture_elapsed_ms=3200, battle_memory={"fake": "do not use"})
            path.write_text(json.dumps(result), encoding="utf-8")
            event = dict(type="frame", id="1", file=path.name, at_s=0,
                         sha256=sha(path.read_bytes()), truth=dict(payload=result["observation"]))
            failure = dict(type="frame", id="2", at_s=1, window=WINDOW,
                           result=dict(ok=False, status="failed"))
            report = replay([event, failure], Path(folder))
            self.assertEqual(report["single_frame"]["exact"], 1)
            self.assertEqual(report["intent_groups"]["total"], 1)
            self.assertEqual(report["fusion"]["n"], 1)
            self.assertEqual(report["archived_capture"]["over_3s"], 1)
            self.assertEqual((report["retries"], report["failures"]), (1, 1))
            self.assertIsNone(report["precision"])
            self.assertIsNone(report["coverage"])
            path.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                replay([event], Path(folder))
