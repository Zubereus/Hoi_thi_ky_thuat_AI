# Hội thi Kỹ thuật AI 2026 — Document OCR VLM

Scaffold for fine-tuning Qwen2-VL-2B-Instruct with LoRA to read Vietnamese document images and return one JSON object. This repository does not include model weights, training data, or credentials.

## Quickstart

```bash
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
pytest
```

Install GPU training dependencies separately on Colab or Kaggle with `pip install -r requirements-train.txt`. Training is intentionally not run by this scaffold.

## Repo map

vlm-ocr-2026/
├── configs/
│   └── submission_config.json   # Cấu hình model, prompt, sampling params
├── data/                        # (Thêm vào .gitignore nếu data nặng)
│   └── ...                      # Dữ liệu bạn của bạn đã gen
├── src/
│   ├── __init__.py
│   ├── metrics.py               # Hàm normalize_key và bộ chấm điểm BTC
│   ├── dataset.py               # Hàm đọc data và format hội thoại
│   └── evaluator.py             # Hàm chạy inference và chấm điểm model
├── train.py                     # Script chính để chạy fine-tune
├── evaluate.py                  # Script chạy đánh giá độc lập
├── requirements.txt             # Danh sách thư viện cần cài
└── .gitignore                   # Bỏ qua file rác, checkpoints, data nặng

## Experiment workflow

Use only the six golden samples as the dev set. Synthetic examples must follow the BTC rulebook exactly. Record one changed variable per run in `experiments/log.md`; do not exceed ten submissions. Training prompts must exactly match `configs/submission_config.json`.

Keep ground-truth JSON compact (no indentation) to save decode tokens. The tutorial uses `max_length=2048`, but one image may already take roughly 1,900–2,800 tokens (`(H/28)*(W/28)`), before prompt and JSON. Keep `max_length` configurable and add a truncation check before training.

Never commit weights, data, tokens, or checkpoints. The semifinal package is a LoRA adapter plus config; finalists later submit a merged 16-bit model.

## Source material notes

The official tutorial and contest deck are included in `notebooks/` and `docs/`. The notebook's `normalize_key`, output parser, scoring functions, prompt text, and submission settings are copied into the package/config. Some surrounding data, augmentation, evaluation, and packaging workflows remain TODOs.
