import json
import os
import torch
from unsloth import FastVisionModel
from src.dataset import build_prompt_messages
from src.metrics import (
    parse_model_output,
    score_part1_sample,
    score_part2_sample,
    evaluate_predictions,
    _align_flatten,
    values_match,
)


def _diagnose_sample_errors(pred_dict: dict, gt_dict: dict, valid_json: bool) -> dict:
    """Phân tích chi tiết các loại lỗi trên 1 mẫu để dễ trace."""
    if not valid_json:
        return {"error_type": "INVALID_JSON", "missing_keys": [], "hallucinated_keys": [], "wrong_values": []}

    pf, gf = _align_flatten(pred_dict if isinstance(pred_dict, dict) else {}, gt_dict)
    missing_keys = []
    hallucinated_keys = []
    wrong_values = []

    for k, gv in gf.items():
        if gv is None:
            # Lỗi bịa giá trị cho ô trống (False Positive)
            if k in pf and pf[k] is not None:
                hallucinated_keys.append({"key": k, "pred": pf[k], "gt": None})
        elif k not in pf or pf[k] is None:
            # Lỗi bỏ sót trường có dữ liệu (False Negative)
            missing_keys.append({"key": k, "gt": gv})
        elif not values_match(pf[k], gv):
            # Đúng key nhưng đọc sai ký tự / sai giá trị
            wrong_values.append({"key": k, "pred": pf[k], "gt": gv})

    for k, pv in pf.items():
        if k not in gf and pv is not None:
            hallucinated_keys.append({"key": k, "pred": pv, "gt": None})

    return {
        "error_type": "OK" if not (missing_keys or hallucinated_keys or wrong_values) else "FIELD_MISMATCH",
        "missing_keys": missing_keys,
        "hallucinated_keys": hallucinated_keys,
        "wrong_values": wrong_values,
    }


def run_evaluation(
    model,
    tokenizer,
    dataset,
    config: dict,
    max_new_tokens: int = 1024,
    log_path: str = None,
):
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

        diagnosis = _diagnose_sample_errors(pred_dict, gt_dict, valid)

        records.append({
            "sample_id": sample["sample_id"],
            "task": sample["task"],
            "difficulty": sample.get("difficulty", "unknown"),
            "valid_json": valid,
            "score": m["score"],
            "metrics": m,
            "diagnosis": diagnosis,
            "raw_output": raw_out,
            "pred_json": pred_dict,
            "gt_json": gt_dict,
        })

    summary = evaluate_predictions(records)

    # Xuất log chi tiết ra file nếu có truyền log_path
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        # Sắp xếp mẫu điểm thấp nhất lên đầu để ưu tiên kiểm tra
        sorted_records = sorted(records, key=lambda x: x["score"])

        with open(log_path, "w", encoding="utf-8") as f:
            for r in sorted_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        # In bảng tóm tắt lỗi ra màn hình console
        invalid_cnt = sum(1 for r in records if not r["valid_json"])
        hallucinate_cnt = sum(len(r["diagnosis"]["hallucinated_keys"]) for r in records)
        missing_cnt = sum(len(r["diagnosis"]["missing_keys"]) for r in records)
        wrong_val_cnt = sum(len(r["diagnosis"]["wrong_values"]) for r in records)

        print(f"\n--- BÁO CÁO PHÂN TÍCH LỖI ({log_path}) ---")
        print(f"• Tỷ lệ JSON hợp lệ : {len(records) - invalid_cnt}/{len(records)} ({(1 - invalid_cnt/max(len(records),1))*100:.1f}%)")
        print(f"• Lỗi bịa key/null  : {hallucinate_cnt} trường (False Positive)")
        print(f"• Lỗi bỏ sót trường : {missing_cnt} trường (False Negative)")
        print(f"• Lỗi đọc sai chữ/số: {wrong_val_cnt} trường (OCR / Levenshtein < 0.9)")
        print("• Top 3 mẫu điểm thấp nhất:")
        for r in sorted_records[:3]:
            print(f"   - [{r['sample_id']}] ({r['task']}) | Score: {r['score']:.4f} | Lỗi: {r['diagnosis']['error_type']}")

    return summary, records