from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

from common import dir_size_mb, ensure_dir, list_images, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark YOLO model formats on AI2-THOR images.")
    parser.add_argument("--source", type=str, default="data/ai2thor_images")
    parser.add_argument("--output", type=str, default="outputs/benchmark.csv")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    return parser.parse_args()


def load_yolo_with_fallback() -> tuple[YOLO, str]:
    for model_name in ["yolo11n.pt", "yolov8n.pt"]:
        try:
            print(f"[INFO] Loading PyTorch model: {model_name}")
            return YOLO(model_name, task="detect"), model_name
        except Exception as exc:
            print(f"[WARN] Failed to load {model_name}: {repr(exc)}")
    raise RuntimeError("Could not load yolo11n.pt or yolov8n.pt")


def find_openvino_dirs() -> list[Path]:
    models_dir = resolve_path("models")
    if not models_dir.exists():
        return []
    dirs = []
    for path in sorted(models_dir.iterdir()):
        if not path.is_dir():
            continue
        has_xml = any(p.suffix == ".xml" for p in path.rglob("*.xml"))
        if not has_xml:
            continue
        dirs.append(path)
    return dirs


def readable_label(path: Path, suffix_label: str) -> str:
    name = path.stem if path.is_file() else path.name
    lower = name.lower()
    parts = []
    if "pruned" in lower:
        parts.append("Pruned")
    if "int8" in lower:
        parts.append("INT8")
    elif "openvino" in lower:
        parts.append("FP32")
    if not parts:
        parts.append(suffix_label)
    return f"{path.name} ({' '.join(parts)})"


def find_candidates(pt_name: str) -> list[tuple[str, str]]:
    candidates: list[tuple[str, str]] = [("PyTorch FP32", pt_name)]

    pruned_pt = sorted(resolve_path("models").glob("*pruned*.pt"))
    for path in pruned_pt:
        candidates.append((readable_label(path, "PyTorch Pruned"), str(path)))

    onnx_files = sorted(resolve_path("models").glob("*.onnx"))
    if onnx_files:
        for path in onnx_files:
            candidates.append((readable_label(path, "ONNX FP32"), str(path)))
    else:
        print("[INFO] No ONNX model found in models/, skip ONNX benchmark.")

    ov_dirs = find_openvino_dirs()
    if ov_dirs:
        for path in ov_dirs:
            candidates.append((readable_label(path, "OpenVINO"), str(path)))
    else:
        print("[INFO] No OpenVINO model folder found in models/, skip OpenVINO benchmark.")

    return candidates


def model_size_mb(label: str, model_path: str, model: YOLO | None) -> float:
    path = Path(model_path)
    if path.exists():
        return dir_size_mb(path)
    if label.startswith("PyTorch") and model is not None:
        ckpt_path = getattr(model, "ckpt_path", None)
        if ckpt_path and Path(ckpt_path).exists():
            return dir_size_mb(ckpt_path)
    return 0.0


def benchmark_one(label: str, model_path: str, images: list[Path], imgsz: int, conf: float, preloaded: YOLO | None = None) -> dict:
    print(f"[INFO] Benchmarking {label}: {model_path}")
    model = preloaded if preloaded is not None else YOLO(model_path, task="detect")
    image_paths = [str(p) for p in images]

    warmup = image_paths[: min(3, len(image_paths))]
    model.predict(source=warmup, imgsz=imgsz, conf=conf, device="cpu", batch=1, save=False, verbose=False)

    start = time.perf_counter()
    model.predict(source=image_paths, imgsz=imgsz, conf=conf, device="cpu", batch=1, save=False, verbose=False)
    total = time.perf_counter() - start

    latency_ms = total * 1000.0 / len(images)
    fps = len(images) / total if total > 0 else 0.0
    return {
        "model_name": label,
        "model_path": model_path,
        "model_size_MB": round(model_size_mb(label, model_path, model), 3),
        "num_images": len(images),
        "total_time_sec": round(total, 4),
        "latency_ms_per_image": round(latency_ms, 3),
        "fps": round(fps, 3),
    }


def main() -> int:
    args = parse_args()
    images = list_images(args.source)
    if not images:
        print(f"[ERROR] No images found in {args.source}. 请先运行 scripts/01_collect_ai2thor.py。")
        return 1

    try:
        pt_model, pt_name = load_yolo_with_fallback()
    except Exception as exc:
        print(f"[ERROR] PyTorch model load failed: {repr(exc)}")
        return 1

    rows = []
    for label, model_path in find_candidates(pt_name):
        try:
            preloaded = pt_model if label == "PyTorch FP32" else None
            rows.append(benchmark_one(label, model_path, images, args.imgsz, args.conf, preloaded))
        except Exception as exc:
            print(f"[WARN] Skip {label} because benchmark failed: {repr(exc)}")

    output = resolve_path(args.output)
    ensure_dir(output.parent)
    df = pd.DataFrame(rows)
    df.to_csv(output, index=False)
    print(df.to_string(index=False) if not df.empty else "[WARN] No benchmark result generated.")
    print(f"[INFO] Benchmark saved to {output}")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
