from __future__ import annotations

from pathlib import Path

from common import resolve_path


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


def write_calib_yaml_if_needed(data_path: Path) -> None:
    data_path = resolve_path(data_path)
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
    print(f"[INFO] Calibration yaml ready: {data_path}")
