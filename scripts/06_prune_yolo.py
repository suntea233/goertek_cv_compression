from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from ultralytics import YOLO

from common import copy_to_models, ensure_dir, resolve_path
from scripts_compat import write_calib_yaml_if_needed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply quick magnitude pruning to a YOLO model.")
    parser.add_argument("--model", type=str, default="yolo11n.pt")
    parser.add_argument("--amount", type=float, default=0.3, help="Global unstructured pruning ratio, e.g. 0.3 means 30%.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--data", type=str, default="data/ai2thor_calib.yaml")
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--no-export", action="store_true", help="Only save pruned PyTorch model, skip ONNX/OpenVINO exports.")
    return parser.parse_args()


def load_yolo_with_fallback(model_name: str) -> tuple[YOLO, str]:
    try:
        print(f"[INFO] Loading YOLO model: {model_name}")
        return YOLO(model_name, task="detect"), model_name
    except Exception as exc:
        if model_name == "yolov8n.pt":
            raise
        print(f"[WARN] Failed to load {model_name}: {repr(exc)}")
        print("[INFO] Falling back to yolov8n.pt")
        return YOLO("yolov8n.pt", task="detect"), "yolov8n.pt"


def prune_targets(model: nn.Module) -> list[tuple[nn.Module, str]]:
    targets: list[tuple[nn.Module, str]] = []
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)) and module.weight is not None:
            targets.append((module, "weight"))
    return targets


def tensor_sparsity(model: nn.Module) -> tuple[int, int, float]:
    total = 0
    zeros = 0
    for parameter in model.parameters():
        total += parameter.numel()
        zeros += int(torch.count_nonzero(parameter == 0).item())
    sparsity = zeros / total if total else 0.0
    return zeros, total, sparsity


def save_report(path: Path, amount: float, zeros: int, total: int, sparsity: float, model_path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model_path", "target_prune_amount", "zero_params", "total_params", "actual_sparsity"])
        writer.writeheader()
        writer.writerow(
            {
                "model_path": model_path.as_posix(),
                "target_prune_amount": amount,
                "zero_params": zeros,
                "total_params": total,
                "actual_sparsity": round(sparsity, 6),
            }
        )


def export_pruned_model(model: YOLO, imgsz: int, data: Path) -> None:
    for fmt, kwargs in [
        ("onnx", {}),
        ("openvino", {}),
        ("openvino", {"int8": True, "data": str(data)}),
    ]:
        try:
            print(f"[INFO] Exporting pruned model format={fmt}, options={kwargs}")
            exported = model.export(format=fmt, imgsz=imgsz, device="cpu", **kwargs)
            exported_path = resolve_path(exported)
            copied = copy_to_models(exported_path)
            print(f"[INFO] Exported pruned model: {copied}")
        except Exception as exc:
            print(f"[WARN] Pruned model export skipped for format={fmt}, options={kwargs}: {repr(exc)}")


def main() -> int:
    args = parse_args()
    if not 0.0 <= args.amount < 1.0:
        print("[ERROR] --amount must be in [0, 1).")
        return 1

    ensure_dir("models")
    ensure_dir("outputs")
    data_path = resolve_path(args.data)
    write_calib_yaml_if_needed(data_path)

    try:
        yolo, model_name = load_yolo_with_fallback(args.model)
    except Exception as exc:
        print(f"[ERROR] Could not load YOLO model: {repr(exc)}")
        return 1

    targets = prune_targets(yolo.model)
    if not targets:
        print("[ERROR] No Conv2d/Linear weights found for pruning.")
        return 1

    print(f"[INFO] Applying global L1 magnitude pruning to {len(targets)} layers, amount={args.amount}")
    prune.global_unstructured(targets, pruning_method=prune.L1Unstructured, amount=args.amount)
    for module, name in targets:
        prune.remove(module, name)

    zeros, total, sparsity = tensor_sparsity(yolo.model)
    print(f"[INFO] Actual parameter sparsity: {sparsity:.2%} ({zeros}/{total})")

    base_name = Path(model_name).stem
    default_name = f"{base_name}_pruned_s{int(args.amount * 100)}.pt"
    output_path = resolve_path(args.output) if args.output else resolve_path("models") / default_name
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        yolo.save(str(output_path))
    except Exception as exc:
        print(f"[ERROR] Failed to save pruned YOLO model: {repr(exc)}")
        return 1

    report_path = resolve_path("outputs/pruning_report.csv")
    save_report(report_path, args.amount, zeros, total, sparsity, output_path)
    print(f"[INFO] Pruned model saved to: {output_path}")
    print(f"[INFO] Pruning report saved to: {report_path}")

    if args.no_export:
        print("[INFO] --no-export set, skip pruned ONNX/OpenVINO exports.")
        return 0

    reloaded = YOLO(str(output_path), task="detect")
    export_pruned_model(reloaded, args.imgsz, data_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
