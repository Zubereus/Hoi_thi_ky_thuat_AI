import pytest

from vlm_ocr.prompts import build_prompt_messages


def test_part1_template_includes_schema():
    config = {"prompts": {"part1_schema_guided": {"system_prompt": "system", "user_prompt_template": "Extract using schema {schema}"}, "part2_schema_induction": {"system_prompt": "system", "user_prompt_template": "Read this image"}}}
    messages = build_prompt_messages(config, 1, {"type": "object"})
    assert '"type":"object"' in messages[1]["content"]


def test_part2_does_not_require_schema_placeholder():
    config = {"prompts": {"part1_schema_guided": {"system_prompt": "system", "user_prompt_template": "Extract {schema}"}, "part2_schema_induction": {"system_prompt": "system", "user_prompt_template": "Read this image"}}}
    assert build_prompt_messages(config, 2)[1]["content"] == "Read this image"


def test_part1_rejects_template_without_schema():
    config = {"prompts": {"part1_schema_guided": {"system_prompt": "system", "user_prompt_template": "Extract fields"}, "part2_schema_induction": {"system_prompt": "system", "user_prompt_template": "Read this image"}}}
    with pytest.raises(ValueError):
        build_prompt_messages(config, 1, {})
