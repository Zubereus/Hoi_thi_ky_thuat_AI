"""Evaluation CLI placeholder."""

import argparse


def main() -> None:
    """Parse evaluation paths; TODO: connect model inference and dataset scoring."""
    parser = argparse.ArgumentParser(description="Evaluate a model or adapter on a dataset")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--dataset", required=True)
    parser.parse_args()
    parser.error("Evaluation inference is a TODO")


if __name__ == "__main__":
    main()
