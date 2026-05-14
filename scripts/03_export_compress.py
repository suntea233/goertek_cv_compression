from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

from common import PROJECT_ROOT, copy_to_models, ensure_dir, list_images, resolve_path


COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export YOLO to ONNX/OpenVINO and try INT8 compression.")
    parser.add_argument("--model", type=str, default="yolo11n.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--data", type=str, default="data/ai2thor_calib.yaml")
    return parser.parse_args()


def write_calib_yaml(data_path: Path) -> None:
    images_dir = resolve_path("data/ai2thor_images")
    data_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"path: {resolve_path('data').as_posix()}",
        f"train: {images_dir.as_posix()}",
        f"val: {images_dir.as_posix()}",
        "nc: 80",
        "names:",
    ]
    lines.extend([f"  {idx}: {name}" for idx, name in enumerate(COCO_NAMES)])
    data_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[INFO] Calibration yaml generated: {data_path}")


def load_yolo_with_fallback(model_name: str) -> tuple[YOLO, str]:
    try:
        print(f"[INFO] Loading YOLO model: {model_name}")
        return YOLO(model_name), model_name
    except Exception as exc:
        if model_name == "yolov8n.pt":
            raise
        print(f"[WARN] Failed to load {model_name}: {repr(exc)}")
        print("[INFO] Falling back to yolov8n.pt")
        return YOLO("yolov8n.pt"), "yolov8n.pt"


def export_and_copy(model: YOLO, fmt: str, imgsz: int, **kwargs) -> Path:
    print(f"[INFO] Exporting format={fmt}, options={kwargs}")
    exported = model.export(format=fmt, imgsz=imgsz, device="cpu", **kwargs)
    exported_path = resolve_path(exported)
    copied = copy_to_models(exported_path)
    print(f"[INFO] Exported: {exported_path}")
    print(f"[INFO] Copied to: {copied}")
    return copied


def main() -> int:
    args = parse_args()
    ensure_dir("models")
    data_path = resolve_path(args.data)
    write_calib_yaml(data_path)

    if not list_images("data/ai2thor_images"):
        print("[WARN] data/ai2thor_images is empty. INT8 calibration may fail; please run 01_collect_ai2thor.py first.")

    try:
        model, model_name = load_yolo_with_fallback(args.model)
    except Exception as exc:
        print(f"[ERROR] Could not load YOLO model {args.model} or fallback yolov8n.pt: {repr(exc)}")
        return 1

    print(f"[INFO] Using model: {model_name}")
    exported_paths: list[Path] = []

    try:
        exported_paths.append(export_and_copy(model, "onnx", args.imgsz))
    except Exception as exc:
        print(f"[ERROR] ONNX FP32 export failed: {repr(exc)}")
        return 1

    try:
        exported_paths.append(export_and_copy(model, "openvino", args.imgsz))
    except Exception as exc:
        print(f"[ERROR] OpenVINO FP32 export failed: {repr(exc)}")
        return 1

    try:
        exported_paths.append(export_and_copy(model, "openvino", args.imgsz, int8=True, data=str(data_path)))
    except Exception as exc:
        print(f"[WARN] OpenVINO INT8 export failed: {repr(exc)}")
        print("[WARN] Demo will continue. You can compare PyTorch FP32 / ONNX FP32 / OpenVINO FP32 first.")

    print("[INFO] Export summary:")
    for path in exported_paths:
        print(f"  - {path}")
    print(f"[INFO] Models directory: {PROJECT_ROOT / 'models'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
