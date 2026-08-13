from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--base", type=Path, required=True)
    args = parser.parse_args()
    YOLO(str(args.base)).train(
        data=str(args.data), project=str(args.output.parent), name=args.output.name,
        epochs=args.epochs, imgsz=320, batch=16, device="cpu", workers=4,
        seed=87, deterministic=True, patience=3, optimizer="AdamW",
        lr0=0.001, fliplr=0.0, flipud=0.0, mosaic=0.0,
        translate=0.03, scale=0.05, hsv_h=0.0, hsv_s=0.05, hsv_v=0.05,
    )


if __name__ == "__main__":
    main()
