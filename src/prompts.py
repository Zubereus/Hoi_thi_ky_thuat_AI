"""Prompt configuration and conversation helpers."""

import json
from pathlib import Path
from typing import Any


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a JSON submission configuration."""
    with Path(path).open(encoding="utf-8") as config_file:
        return json.load(config_file)


def build_prompt_messages(config: dict[str, Any], part: int, schema: dict[str, Any] | None = None) -> list[dict[str, str]]:
    """Build chat messages from the configured training/submission prompt."""
    if part == 1:
        prompt_config = config["prompts"]["part1_schema_guided"]
        template = prompt_config["user_prompt_template"]
        if "{schema}" not in template:
            raise ValueError("Part 1 user_prompt_template must contain {schema}.")
        if schema is None:
            raise ValueError("Part 1 prompts require a JSON schema.")
        prompt = template.replace("{schema}", json.dumps(schema, ensure_ascii=False, separators=(",", ":")))
    elif part == 2:
        prompt_config = config["prompts"]["part2_schema_induction"]
        prompt = prompt_config["user_prompt_template"]
    else:
        raise ValueError("part must be 1 or 2")
    return [
        {"role": "system", "content": prompt_config["system_prompt"]},
        {"role": "user", "content": prompt},
    ]


def to_conversation(messages: list[dict[str, str]], image_path: str | None = None) -> list[dict[str, Any]]:
    """Convert plain messages into a simple image/text conversation record."""
    content: list[dict[str, str]] = []
    if image_path is not None:
        content.append({"type": "image", "image": image_path})
    content.extend({"type": "text", "text": message["content"]} for message in messages)
    return [{"role": "user", "content": content}]
