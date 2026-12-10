import json
import torch
from unsloth import FastVisionModel
from src.dataset import build_prompt_messages
from src.metrics import parse_model_output, score_part1_sample, score_part2_sample, evaluate_predictions


def run_evaluation(model, tokenizer, dataset, config: dict, max_new_tokens: int = 1024):
    FastVisionModel.for_inference(model)
    records = []
    for sample in dataset:
        msgs = build_prompt_messages(sample, config=config, include_image_obj=False)
        input_text = tokenizer.apply_chat_template(msgs, add_generation_prompt=True)
        inputs = tokenizer(
            sample["image"].convert("RGB"),
            input_text,
            add_special_tokens=False,
            return_tensors="pt",
        ).to("cuda")

        with torch.inference_mode():
            out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)

        raw_out = tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        pred_dict, valid = parse_model_output(raw_out)
        gt_dict = json.loads(sample["ground_truth_json"])

        if sample["task"] == "part1_schema_guided":
            m = score_part1_sample(pred_dict, gt_dict)
        else:
            m = score_part2_sample(pred_dict, gt_dict)

        records.append({
            "sample_id": sample["sample_id"],
            "task": sample["task"],
            "valid_json": valid,
            "metrics": m,
        })
    return evaluate_predictions(records), records