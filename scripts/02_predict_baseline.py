from __future__ import annotations

import argparse
import sys

from ultralytics import YOLO

from common import ensure_dir, list_images


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baseline YOLO prediction on AI2-THOR images.")
    parser.add_argument("--model", type=str, default="yolo11n.pt")
    parser.add_argument("--source", type=str, default="data/ai2thor_images")
    parser.add_argument("--output", type=str, default="outputs/baseline_pred")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    return parser.parse_args()


def load_yolo_with_fallback(model_name: str) -> YOLO:
    try:
        print(f"[INFO] Loading YOLO model: {model_name}")
        return YOLO(model_name)
    except Exception as exc:
        if model_name == "yolov8n.pt":
            raise
        print(f"[WARN] Failed to load {model_name}: {repr(exc)}")
        print("[INFO] Falling back to yolov8n.pt")
        return YOLO("yolov8n.pt")


def main() -> int:
    args = parse_args()
    images = list_images(args.source)
    if not images:
        print(f"[ERROR] No images found in {args.source}. 请先运行 scripts/01_collect_ai2thor.py。")
        return 1

    output = ensure_dir(args.output)
    model = load_yolo_with_fallback(args.model)
    print(f"[INFO] Running detection on {len(images)} images...")
    model.predict(
        source=[str(p) for p in images],
        imgsz=args.imgsz,
        conf=args.conf,
        device="cpu",
        save=True,
        project=str(output.parent),
        name=output.name,
        exist_ok=True,
        verbose=False,
    )
    print(f"[INFO] Baseline visualizations saved to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
