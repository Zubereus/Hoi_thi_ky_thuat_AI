import argparse
import json
import os
import torch
from unsloth import FastVisionModel
from unsloth.trainer import UnslothVisionDataCollator
from trl import SFTTrainer, SFTConfig

from src.dataset import load_custom_dataset, convert_to_conversation
from src.evaluator import run_evaluation

def parse_args():
    parser = argparse.ArgumentParser(description="Train Qwen2-VL-2B for VLM OCR 2026")
    parser.add_argument("--data_source", type=str, default="danny2507/HoiThiKyThuatAI2026_VLM_OCR_golden_samples")
    parser.add_argument("--config_path", type=str, default="configs/submission_config.json")
    parser.add_argument("--output_dir", type=str, default="outputs_qwen2vl_ocr")
    parser.add_argument("--save_lora_dir", type=str, default="qwen2_vl_2b_ocr_lora")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--finetune_vision", action="store_true", help="Bật train cả Vision Encoder (ViT)")
    parser.add_argument("--hf_repo", type=str, default="", help="Tên repo HuggingFace để push LoRA lên")
    parser.add_argument("--hf_token", type=str, default="", help="Token HuggingFace quyền Write")
    parser.add_argument("--load_in_4bit", action="store_true", help="Bật quantize 4-bit nếu VRAM < 24GB")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    print(f"1. Đang tải dữ liệu từ: {args.data_source}")
    train_ds, eval_ds = load_custom_dataset(args.data_source)
    converted_train = [convert_to_conversation(s, config) for s in train_ds]
    print(f"Số mẫu train: {len(converted_train)} | Số mẫu eval: {len(eval_ds)}")

    print("2. Đang tải model và khởi tạo LoRA...")
    load_in_4bit = False
    
    model, tokenizer = FastVisionModel.from_pretrained(
        "unsloth/Qwen2-VL-2B-Instruct",
        load_in_4bit=load_in_4bit,
        max_seq_length=4096,
        use_gradient_checkpointing="unsloth",
    )

    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=args.finetune_vision,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.lora_r,
        lora_alpha=args.lora_r,
        lora_dropout=0,
        bias="none",
        random_state=3407,
    )

    # print("3. Đánh giá Baseline trước khi train...")
    # before_summary, _ = run_evaluation(model, tokenizer, eval_ds, config)
    # print("Before:", json.dumps(before_summary, ensure_ascii=False, indent=2))

    print("4. Bắt đầu Fine-tune...")
    FastVisionModel.for_training(model)
    is_demo = len(converted_train) <= 20
    use_bf16 = torch.cuda.is_bf16_supported()
    collator = UnslothVisionDataCollator(model, tokenizer, resize="max", max_seq_length=4096)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=collator,
        train_dataset=converted_train,
        args=SFTConfig(
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            warmup_ratio=0.05,
            max_steps=30 if is_demo else -1,
            num_train_epochs=1 if is_demo else args.epochs,
            learning_rate=args.lr,
            logging_steps=5,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            bf16=use_bf16,
            fp16=not use_bf16,
            seed=3407,
            output_dir=args.output_dir,
            report_to="none",
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            max_length=4096,
        ),
    )
    trainer.train()

    print("5. Đánh giá sau khi train...")
    
    after_log = os.path.join(args.output_dir, "eval_after.jsonl")
    after_summary, _ = run_evaluation(model, tokenizer, eval_ds, config, log_path=after_log)
    print("After:", json.dumps(after_summary, ensure_ascii=False, indent=2))
    #print(f"Cải thiện Final Score: {before_summary['final_score']:.4f} -> {after_summary['final_score']:.4f}")


    print(f"6. Lưu LoRA adapter tại '{args.save_lora_dir}'...")
    model.save_pretrained(args.save_lora_dir)
    tokenizer.save_pretrained(args.save_lora_dir)

    if args.hf_repo and args.hf_token:
        print(f"Đang đẩy LoRA lên HuggingFace: {args.hf_repo}")
        model.push_to_hub(args.hf_repo, token=args.hf_token)
        tokenizer.push_to_hub(args.hf_repo, token=args.hf_token)
        config["lora_path"] = args.hf_repo

    os.makedirs(args.save_lora_dir, exist_ok=True)
    with open(os.path.join(args.save_lora_dir, "submission_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    print("Hoàn tất!")


if __name__ == "__main__":
    main()