"""The question's fixed reply format as the hosted model gets it (docs/plans/simple-hosted-key.md §3.5), written out by hand: the front's
``grammar/interpret.json`` without the keywords the provider refuses. The key order is part of it."""

_USE_CASES = ["impact", "root-cause", "security", "code-review", "test-coverage", "tests-for-change", "test-map", "review"]
_DIRECTIONS = ["impact", "depends-on", None]
_SPAN = {
    "type": "object", "additionalProperties": False, "required": ["text", "kindHint"],
    "properties": {"text": {"type": "string"}, "kindHint": {"enum": ["symbol", "file", "line", "route", "tool", "server", "other"]}},
}
_GROUP = {
    "type": "object", "additionalProperties": False, "required": ["spans"],
    "properties": {"spans": {"type": "array", "minItems": 1, "items": _SPAN}},
}
_READING = {
    "type": "object", "additionalProperties": False, "required": ["useCase", "direction"],
    "properties": {"useCase": {"enum": _USE_CASES}, "direction": {"enum": _DIRECTIONS}},
}
OUTPUT_CONFIG = {"format": {"type": "json_schema", "schema": {
    "title": "InterpretDraft", "type": "object", "additionalProperties": False,
    "required": ["useCase", "direction", "anchors", "scope", "readings"],
    "properties": {
        "useCase": {"enum": _USE_CASES}, "direction": {"enum": _DIRECTIONS},
        "anchors": {"type": "array", "minItems": 1, "items": _GROUP},
        "scope": {"type": ["string", "null"]},
        "readings": {"type": "array", "items": _READING},
    },
}}}
