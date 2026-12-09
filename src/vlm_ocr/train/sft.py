"""SFT entry point placeholder; no model is loaded by this scaffold."""

from pathlib import Path

import yaml


def main(config_path: str = "configs/train_sft.yaml") -> None:
    """Read training settings; TODO: implement after selecting the training runtime."""
    with Path(config_path).open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    print(f"Loaded SFT config for {config['model_name']}. Training is not implemented.")


if __name__ == "__main__":
    main()
