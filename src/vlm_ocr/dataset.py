"""Dataset IO helpers; data discovery is intentionally left for later."""

import json
from pathlib import Path
from typing import Any


def load_golden_samples(path: str | Path = "data/golden_samples") -> list[dict[str, Any]]:
    """Load JSON/JSONL golden samples from a directory (TODO: define official format)."""
    sample_path = Path(path)
    if sample_path.is_file():
        return load_jsonl(sample_path)
    return [sample for file_path in sorted(sample_path.glob("*.jsonl")) for sample in load_jsonl(file_path)]


def save_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    """Save records as compact UTF-8 JSON Lines."""
    with Path(path).open("w", encoding="utf-8") as output_file:
        for row in rows:
            output_file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load UTF-8 JSON Lines records."""
    with Path(path).open(encoding="utf-8") as input_file:
        return [json.loads(line) for line in input_file if line.strip()]
