"""Export the v2.1 G1 policy and check CPU parity before publishing files."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
        help="Released flow5.pt or v2.1 training checkpoint",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="New directory for the verified ONNX and reports",
    )
    args = parser.parse_args()
    from holomotion.src.deploy.export.flow import export_flow5

    export_flow5(args.checkpoint, args.output_dir)


if __name__ == "__main__":
    main()
