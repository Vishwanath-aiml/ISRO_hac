"""Minimal command-line inference entry point for milestone 1."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Road segmentation inference entry point")
    parser.add_argument("--image", help="Input image path (model wiring is deferred)")
    args = parser.parse_args()
    if args.image:
        raise RuntimeError("No model is configured yet; training and model selection are deferred.")
    parser.print_help()


if __name__ == "__main__":
    main()
