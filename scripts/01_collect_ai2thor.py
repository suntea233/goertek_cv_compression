from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2

from common import ensure_dir, resolve_path


SCENES = [
    "FloorPlan1",
    "FloorPlan2",
    "FloorPlan3",
    "FloorPlan201",
    "FloorPlan202",
    "FloorPlan301",
    "FloorPlan302",
    "FloorPlan401",
    "FloorPlan402",
]
Actions = ["MoveAhead", "RotateLeft", "RotateRight", "LookUp", "LookDown"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect first-person RGB images from AI2-THOR.")
    parser.add_argument("--num-images", type=int, default=300)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--output-dir", type=str, default="data/ai2thor_images")
    return parser.parse_args()


def create_controller(width: int, height: int):
    from ai2thor.controller import Controller
    from ai2thor.platform import CloudRendering

    return Controller(
        platform=CloudRendering,
        width=width,
        height=height,
        renderDepthImage=False,
        renderInstanceSegmentation=False,
        renderSemanticSegmentation=False,
    )


def main() -> int:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)
    calib_path = resolve_path("data/calib.txt")
    calib_path.parent.mkdir(parents=True, exist_ok=True)

    controller = None
    saved_paths: list[Path] = []

    try:
        print("[INFO] Initializing AI2-THOR with CloudRendering...")
        controller = create_controller(args.width, args.height)
        print("[INFO] AI2-THOR initialized.")

        image_idx = 0
        scene_cycle = SCENES.copy()
        random.shuffle(scene_cycle)

        while image_idx < args.num_images:
            for scene in scene_cycle:
                if image_idx >= args.num_images:
                    break

                print(f"[INFO] Reset scene: {scene}")
                event = controller.reset(scene=scene)
                if event.frame is not None:
                    out_path = output_dir / f"{image_idx:06d}.jpg"
                    cv2.imwrite(str(out_path), cv2.cvtColor(event.frame, cv2.COLOR_RGB2BGR))
                    saved_paths.append(out_path)
                    image_idx += 1

                steps_this_scene = max(1, args.num_images // len(SCENES))
                for _ in range(steps_this_scene):
                    if image_idx >= args.num_images:
                        break
                    action = random.choice(Actions)
                    event = controller.step(action=action)
                    if not event.metadata.get("lastActionSuccess", False):
                        reason = event.metadata.get("errorMessage", "unknown reason")
                        print(f"[WARN] Action {action} failed in {scene}: {reason}")
                        continue
                    out_path = output_dir / f"{image_idx:06d}.jpg"
                    cv2.imwrite(str(out_path), cv2.cvtColor(event.frame, cv2.COLOR_RGB2BGR))
                    saved_paths.append(out_path)
                    image_idx += 1

            random.shuffle(scene_cycle)

    except Exception as exc:
        print("[ERROR] AI2-THOR CloudRendering 初始化或采集失败。")
        print(f"[ERROR] 原始错误: {repr(exc)}")
        print("[HINT] 可能原因包括：服务器缺少图形/运行时依赖、ai2thor 版本兼容问题、")
        print("[HINT] Unity build 下载失败或网络不可达、CloudRendering 在当前系统不可用。")
        print("[HINT] 可先检查网络、重装 ai2thor，或在有显示环境/容器图形依赖完整的机器上运行。")
        return 1
    finally:
        if controller is not None:
            print("[INFO] Stopping AI2-THOR controller...")
            controller.stop()

    with calib_path.open("w", encoding="utf-8") as f:
        for path in saved_paths:
            f.write(f"{path.as_posix()}\n")

    if not saved_paths:
        print("[ERROR] No images were collected. Please check AI2-THOR runtime logs.")
        return 1

    print(f"[INFO] Saved {len(saved_paths)} images to {output_dir}")
    print(f"[INFO] Wrote calibration list to {calib_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
