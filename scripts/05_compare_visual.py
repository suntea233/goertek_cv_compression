from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from common import ensure_dir, list_images, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare PyTorch FP32 vs compressed model visual detections.")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--source", type=str, default="data/ai2thor_images")
    parser.add_argument("--output", type=str, default="outputs/compare_visual")
    return parser.parse_args()


def load_pt_model() -> tuple[YOLO, str]:
    for name in ["yolo11n.pt", "yolov8n.pt"]:
        try:
            print(f"[INFO] Loading PyTorch FP32 model: {name}")
            return YOLO(name), name
        except Exception as exc:
            print(f"[WARN] Failed to load {name}: {repr(exc)}")
    raise RuntimeError("Could not load yolo11n.pt or yolov8n.pt")


def find_openvino_model() -> tuple[Path | None, str]:
    models_dir = resolve_path("models")
    if not models_dir.exists():
        return None, "OpenVINO"

    openvino_dirs = [p for p in sorted(models_dir.iterdir()) if p.is_dir() and any(x.suffix == ".xml" for x in p.rglob("*.xml"))]
    pruned_int8_dirs = [p for p in openvino_dirs if "pruned" in p.name.lower() and "int8" in p.name.lower()]
    if pruned_int8_dirs:
        return pruned_int8_dirs[0], "Pruned + OpenVINO INT8"

    int8_dirs = [p for p in openvino_dirs if "int8" in p.name.lower()]
    if int8_dirs:
        return int8_dirs[0], "OpenVINO INT8"

    pruned_fp32_dirs = [p for p in openvino_dirs if "pruned" in p.name.lower()]
    if pruned_fp32_dirs:
        print("[INFO] INT8 model not found. Comparing PyTorch FP32 with pruned OpenVINO FP32.")
        return pruned_fp32_dirs[0], "Pruned OpenVINO FP32"

    fp32_dirs = [p for p in openvino_dirs if "int8" not in p.name.lower()]
    if fp32_dirs:
        print("[INFO] INT8 model not found. Comparing PyTorch FP32 with OpenVINO FP32.")
        return fp32_dirs[0], "OpenVINO FP32"
    return None, "OpenVINO"


def predict_plot(model: YOLO, image_path: Path) -> np.ndarray:
    result = model.predict(source=str(image_path), imgsz=640, conf=0.25, device="cpu", save=False, verbose=False)[0]
    return result.plot()


def put_label(img: np.ndarray, label: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (260, 36), (0, 0, 0), thickness=-1)
    cv2.putText(out, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main() -> int:
    args = parse_args()
    images = list_images(args.source)
    if not images:
        print(f"[ERROR] No images found in {args.source}. 请先运行 scripts/01_collect_ai2thor.py。")
        return 1

    output = ensure_dir(args.output)
    pt_model, pt_name = load_pt_model()
    compressed_path, compressed_label = find_openvino_model()
    if compressed_path is None:
        print("[ERROR] No OpenVINO model found in models/. 请先运行 scripts/03_export_compress.py。")
        return 1

    compressed_model = YOLO(str(compressed_path))
    samples = random.sample(images, k=min(args.num_samples, len(images)))
    print(f"[INFO] Comparing {pt_name} with {compressed_label}: {compressed_path}")

    for idx, image_path in enumerate(samples):
        left = put_label(predict_plot(pt_model, image_path), "PyTorch FP32")
        right = put_label(predict_plot(compressed_model, image_path), compressed_label)
        if left.shape[0] != right.shape[0]:
            right = cv2.resize(right, (right.shape[1], left.shape[0]))
        pair = np.concatenate([left, right], axis=1)
        out_path = output / f"compare_{idx:02d}_{image_path.stem}.jpg"
        cv2.imwrite(str(out_path), pair)
        print(f"[INFO] Saved {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
