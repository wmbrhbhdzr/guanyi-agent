"""Compact GBNF for the JSON Schema subset used by local vision requests."""

import json


# Each repetition consumes one decoded JSON character, including an escaped surrogate pair.
_JSON_CHAR = r'[^"\\\x00-\x1f] | "\\" (["\\/bfnrt] | "u" ([0-9a-cA-Ce-fE-F] hex{3} | [dD] [0-7] hex{2} | [dD] [89aAbB] hex{2} "\\u" [dD] [c-fC-F] hex{2}))'
_INTEGER = {
    (0, 1_000_000): '("0" | [1-9] [0-9]{0,5} | "1000000")',
    (1, 1_000_000): '([1-9] [0-9]{0,5} | "1000000")',
    (-1_000_000, 1_000_000): '("0" | "-"? ([1-9] [0-9]{0,5} | "1000000"))',
}


def _literal(value):
    # Encode the JSON value, then quote those exact characters as a GBNF terminal.
    return json.dumps(json.dumps(value, ensure_ascii=False), ensure_ascii=False)


_MULTILINE = {"observation", "row_observation", "inline_observation", "player_observation"}
_SUPPORTED = _MULTILINE | {"compact_observation", "enemy_intent_check", "visible_counters", "hand_slot_check"}


class _Grammar:
    def __init__(self, layout):
        self.layout = layout
        multiline = layout in _MULTILINE
        self.edge = r'"\n"?' if multiline else ""
        self.comma = r'"," (" " | "\n")?' if multiline else '"," " "?'
        self.rules = {}

    def rule(self, expression):
        if expression not in self.rules:
            self.rules[expression] = f"value-{len(self.rules)}"
        return self.rules[expression]

    def value(self, schema, *, root=False):
        if set(schema) == {"const"}:
            return _literal(schema["const"])
        if "enum" in schema and schema.keys() <= {"type", "enum"}:
            return self.rule(" | ".join(map(_literal, schema["enum"])))
        if set(schema) == {"anyOf"}:
            return self.rule(" | ".join(self.value(s) for s in schema["anyOf"]))

        kind = schema.get("type")
        if isinstance(kind, list):
            alternatives = [self.value(dict(schema, type=t)) for t in kind]
            return self.rule(" | ".join(alternatives))
        if kind == "null":
            return '"null"'
        if schema == {"type": "boolean"}:
            return '("true" | "false")'
        if kind == "integer" and schema.keys() == {"type", "minimum", "maximum"}:
            return _INTEGER[schema["minimum"], schema["maximum"]]
        if kind == "string" and schema.keys() <= {"type", "minLength", "maxLength"}:
            low = schema.get("minLength", 0)
            high = schema.get("maxLength", "")
            return self.rule(r'"\"" json-char' + f"{{{low},{high}}}" + r' "\""')
        if kind == "array" and schema.keys() <= {"type", "items", "prefixItems", "minItems", "maxItems"}:
            return self.array(schema)
        if kind == "object" and schema.keys() == {"type", "properties", "required", "additionalProperties"}:
            return self.object(schema, root=root)
        raise ValueError("Unsupported compact vision schema")

    def array(self, schema):
        prefix = [self.value(item) for item in schema.get("prefixItems", [])]
        low, high = schema.get("minItems", 0), schema["maxItems"]
        if low != len(prefix) or high < low:
            raise ValueError("Unsupported compact array bounds")
        if high == 0:
            return '"[]"'
        if prefix:
            body = f" {self.comma} ".join(prefix)
            if high > low:
                tail = self.value(schema["items"])
                body += f" ({self.comma} {tail}){{0,{high - low}}}"
            content = f"{self.edge} {body} {self.edge}"
        else:
            item = self.value(schema["items"])
            tail = f" ({self.comma} {item}){{0,{high - 1}}}" if high > 1 else ""
            content = f"({self.edge} {item}{tail} {self.edge})?"
        return self.rule(f'"[" {content} "]"')

    def object(self, schema, *, root):
        properties = schema["properties"]
        required = schema["required"]
        if (schema["additionalProperties"] is not False or not required
                or list(properties)[:len(required)] != required):
            raise ValueError("Expected required fields followed by optional fields")
        # Keep line breaks between array entries and top-level sections. Only
        # remove structural whitespace inside records, never inside strings.
        tight = self.layout == "row_observation" and not root
        colon = '":"' if tight else '":" " "?'
        comma = '","' if tight else self.comma
        # Share the player and card layout across fights, but keep the
        # original braces for enemies and status items in player-only mode.
        player_row = self.layout == "player_observation" and (
            "max_energy" in properties or "upgraded" in properties
        )
        inline = not root and (tight or player_row or self.layout == "inline_observation")
        edge = "" if inline else self.edge
        fields = []
        for index, (key, child) in enumerate(properties.items()):
            field = f'{_literal(key)} {colon} {self.value(child)}'
            if index:
                field = f"{comma} {field}"
            if index >= len(required):
                field = f"({field})?"
            fields.append(field)
        return self.rule(f'"{{" {edge} {" ".join(fields)} {edge} "}}"')


def vision_output_format(response_format):
    """Keep native schema constraints for other requests or an unhandled schema revision."""
    spec = response_format.get("json_schema", {})
    name = spec.get("name")
    if response_format.get("type") == "json_schema" and name in _SUPPORTED:
        grammar = _Grammar(name)
        try:
            root = grammar.value(spec["schema"], root=True)
        except (KeyError, ValueError):
            return {"response_format": response_format}
        lines = [f"root ::= {root}", "hex ::= [0-9a-fA-F]", f"json-char ::= {_JSON_CHAR}"]
        lines.extend(f"{name} ::= {expr}" for expr, name in grammar.rules.items())
        return {"grammar": "\n".join(lines) + "\n"}
    return {"response_format": response_format}
