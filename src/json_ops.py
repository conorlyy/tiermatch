"""Strict JSON Lines for records exchanged by the preparation and scoring tools."""

import json
from pathlib import Path


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate field {key!r}")
        result[key] = value
    return result


def _invalid_number(value):
    raise ValueError(f"Invalid JSON number {value}")


def load_jsonl(path):
    path = Path(path)
    rows = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=_unique_fields,
                                 parse_constant=_invalid_number)
                if not isinstance(row, dict):
                    raise ValueError("Expected a JSON object")
            except ValueError as exc:
                raise ValueError(f"{path.name}, line {number}: {exc}") from exc
            rows.append(row)
    if not rows:
        raise ValueError(f"No records in {path.name}")
    return rows


def dump_jsonl(path, rows):
    with Path(path).open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
