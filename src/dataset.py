import json
import os
from PIL import Image
from datasets import Dataset, load_dataset


def load_custom_dataset(data_source: str, val_ratio: float = 0.1, seed: int = 42):
    if os.path.isdir(data_source):
            jsonl_path = os.path.join(data_source, "data.jsonl")
            records = []
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    item = json.loads(line)
                    img_path = os.path.join(data_source, item["image_path"])
                    item["image"] = Image.open(img_path).convert("RGB")
                    records.append(item)
            full_ds = Dataset.from_list(records)

            if len(full_ds) <= 20:
                return full_ds, full_ds
            split_ds = full_ds.train_test_split(test_size=val_ratio, seed=seed)
            return split_ds["train"], split_ds["test"]
    ds_dict = load_dataset(data_source)
    if "train" in ds_dict and "validation" in ds_dict:
        print(f"Load from {data_source} train and validation")
        return ds_dict["train"], ds_dict["validation"]
        full_ds = ds_dict["train"]
    if len(full_ds) <= 20:
        return full_ds, full_ds

    split_ds = full_ds.train_test_split(test_size=val_ratio, seed=seed)
    return split_ds["train"], split_ds["test"]


def build_prompt_messages(sample: dict, config: dict, include_image_obj: bool = True):
    task = sample["task"]
    if task == "part1_schema_guided":
        p_cfg = config["prompts"]["part1_schema_guided"]
        user_text = p_cfg["user_prompt_template"].replace("{schema}", sample["schema_json"])
    else:
        p_cfg = config["prompts"]["part2_schema_induction"]
        user_text = p_cfg["user_prompt_template"]

    user_content = [{"type": "image", "image": sample["image"]}] if include_image_obj else [{"type": "image"}]
    user_content.append({"type": "text", "text": user_text})
    return [
        {"role": "system", "content": p_cfg["system_prompt"]},
        {"role": "user", "content": user_content},
    ]


def convert_to_conversation(sample: dict, config: dict):
    msgs = build_prompt_messages(sample, config=config, include_image_obj=True)
    msgs.append({"role": "assistant", "content": [{"type": "text", "text": sample["ground_truth_json"]}]})
    return {"messages": msgs}

    