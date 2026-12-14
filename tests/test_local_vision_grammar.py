"""The local vision client must preserve schema bounds while reducing JSON whitespace."""

import json
import unittest
from unittest.mock import patch

from guanyi.ai.llamacpp import LlamaCppVisionClient
from guanyi.vision.schema import ObservationError, observation_response_format, parse_observation
from test_vision import valid_observation


class LocalVisionGrammarTests(unittest.TestCase):
    def request(self, response_format):
        with patch("guanyi.ai.llamacpp._local_chat") as send:
            LlamaCppVisionClient().chat([], timeout=2, max_tokens=100, response_format=response_format)
        return send.call_args.args[0]

    def test_observation_preserves_bounds_and_allows_unindented_lines(self):
        fmt = observation_response_format()
        grammar = self.request(fmt)["grammar"]
        for limit in (120, 150, 500):
            self.assertIn(f"json-char{{0,{limit}}}", grammar)
        self.assertIn(r'"," (" " | "\n")?', grammar)
        self.assertNotIn("grammar", fmt)

        obs = valid_observation()
        obs["hand"][0]["name"] = "牌" * 120
        self.assertEqual(parse_observation(json.dumps(obs))["hand"], obs["hand"])
        obs["hand"][0]["name"] += "牌"
        with self.assertRaises(ObservationError):
            parse_observation(json.dumps(obs))

    def test_compact_observation_only_changes_whitespace(self):
        fmt = observation_response_format()
        normal = self.request(fmt)["grammar"]
        fmt["json_schema"]["name"] = "compact_observation"
        compact = self.request(fmt)["grammar"]
        self.assertEqual(normal.replace(r'(" " | "\n")?', '" "?').replace(r'"\n"?', ''), compact)

    def test_row_layout_only_tightens_nested_objects(self):
        fmt = observation_response_format()
        original = self.request(fmt)["grammar"]
        fmt["json_schema"]["name"] = "row_observation"
        rows = self.request(fmt)["grammar"]
        # Same root, array boundaries, field order, optional fields and bounds.
        expected = []
        for line in original.splitlines():
            if '::= "{"' in line and r'"\"scene\""' not in line:
                line = line.replace(r'"," (" " | "\n")?', '","')
                line = line.replace(r'"\n"?', '').replace(r'":" " "?', '":"')
            expected.append(line)
        self.assertNotEqual(rows, original)
        self.assertEqual(rows.splitlines(), expected)
        self.assertIn(r'"," (" " | "\n")?', rows)
        fmt["json_schema"]["schema"]["properties"]["scene"]["pattern"] = "combat"
        self.assertEqual(self.request(fmt)["response_format"], fmt)

    def test_counters_are_single_line_and_allow_signed_readings(self):
        fmt = {"type": "json_schema", "json_schema": {"name": "visible_counters", "strict": True,
               "schema": {"type": "object", "required": ["A", "B"], "additionalProperties": False,
                          "properties": dict.fromkeys(["A", "B"], {"anyOf": [
                              {"type": "integer", "minimum": -1000000, "maximum": 1000000},
                              {"type": "null"}]})}}}
        grammar = self.request(fmt)["grammar"]
        self.assertIn('"," " "?', grammar)
        self.assertNotIn(r'"\n"?', grammar)
        self.assertIn('"-"?', grammar)

    def test_inline_edges_only_change_nested_object_boundaries(self):
        fmt = observation_response_format()
        baseline = self.request(fmt)["grammar"]
        fmt["json_schema"]["name"] = "inline_observation"
        inline = self.request(fmt)["grammar"]
        expected = []
        for line in baseline.splitlines():
            if '::= "{"' in line and r'"\"scene\""' not in line:
                line = line.replace(r'"{" "\n"?', '"{" ').replace(r'"\n"? "}"', ' "}"')
            expected.append(line)
        self.assertNotEqual(inline, baseline)
        self.assertEqual(inline.splitlines(), expected)
        fmt["json_schema"]["schema"]["properties"]["turn"]["multipleOf"] = 2
        self.assertEqual(self.request(fmt)["response_format"], fmt)

    def test_player_layout_shares_only_player_and_card_braces_with_inline(self):
        fmt = observation_response_format()

        def rules(name):
            fmt["json_schema"]["name"] = name
            return self.request(fmt)["grammar"].splitlines()

        standard = rules("observation")
        inline = rules("inline_observation")
        player = rules("player_observation")
        changed = [i for i, line in enumerate(standard) if r'"\"energy\""' in line or r'"\"cost\""' in line]
        self.assertEqual(len(changed), 2)
        self.assertNotEqual(player, standard)
        self.assertNotEqual(player, inline)
        self.assertEqual(player, [inline[i] if i in changed else line for i, line in enumerate(standard)])

    def test_native_format_for_upgrade_and_unknown_constraint(self):
        fmt = observation_response_format()
        fmt["json_schema"]["name"] = "card_upgrade_check"
        self.assertEqual(self.request(fmt)["response_format"], fmt)
        fmt["json_schema"]["name"] = "observation"
        fmt["json_schema"]["schema"]["properties"]["scene"]["pattern"] = "combat"
        self.assertEqual(self.request(fmt)["response_format"], fmt)
