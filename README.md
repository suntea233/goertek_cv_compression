# goertek_cv_compression

面向歌尔 AR/AI 智能眼镜场景的图像模型压缩 demo。

## 项目背景

本项目面向歌尔 AR/AI 智能眼镜、VR/MR、可穿戴智能硬件中的端侧视觉感知需求，构建一个快速可运行的图像模型压缩评估 demo。

第一版优先追求快速跑通完整闭环，不追求正式训练和高精度 mAP。项目使用 AI2-THOR 采集室内第一视角图像，直接调用预训练 YOLO 小模型完成目标检测，然后导出 ONNX / OpenVINO，进行 INT8 量化压缩，并加入 magnitude pruning 剪枝 demo，最后对比模型大小、推理延迟、FPS、稀疏率和可视化检测效果。

## 技术路线

AI2-THOR 室内第一视角模拟环境
→ YOLO 目标检测
→ ONNX/OpenVINO 导出
→ INT8 量化压缩
→ L1 magnitude pruning 剪枝
→ 模型大小、延迟、FPS、稀疏率、可视化结果对比

## 安装

推荐使用 Python 3.10：

```bash
conda create -n goertek_cv python=3.10 -y
conda activate goertek_cv
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
```

如果网络环境较好，也可以直接：

```bash
pip install -r requirements.txt
```

## 一键运行

```bash
bash run_demo.sh
```

## 单步运行

```bash
python scripts/01_collect_ai2thor.py --num-images 300
python scripts/02_predict_baseline.py
python scripts/03_export_compress.py
python scripts/06_prune_yolo.py --amount 0.3
python scripts/04_benchmark.py
python scripts/05_compare_visual.py
```

## 输出结果

- `data/ai2thor_images`：模拟采集的第一视角图片
- `data/calib.txt`：量化校准图片路径列表
- `data/ai2thor_calib.yaml`：Ultralytics INT8 导出使用的 calibration data 配置
- `outputs/baseline_pred`：原始 YOLO 检测结果
- `models`：导出的 ONNX/OpenVINO/INT8 模型
- `outputs/benchmark.csv`：压缩前后模型大小、延迟、FPS 对比
- `outputs/compare_visual`：压缩前后检测效果对比图
- `outputs/pruning_report.csv`：剪枝模型的目标剪枝比例、实际参数稀疏率统计

## 压缩算法说明

当前项目包含两类压缩 demo：

1. INT8 PTQ 量化：`scripts/03_export_compress.py` 调用 Ultralytics/OpenVINO/NNCF，将 FP32 OpenVINO 模型尝试导出为 INT8 模型。该方法无需训练，适合快速评估模型体积和 CPU 推理速度收益。
2. L1 magnitude pruning 剪枝：`scripts/06_prune_yolo.py` 对 YOLO 中的 Conv2d/Linear 权重做全局 L1 非结构化剪枝，默认剪掉 30% 小幅值权重，保存 `models/*_pruned_s30.pt`，并尝试继续导出 pruned ONNX、pruned OpenVINO 和 pruned INT8 OpenVINO。

注意：当前剪枝是快速 demo 版本，重点展示“权重稀疏化 + 后续量化”的实验链路。非结构化剪枝不一定能直接带来 CPU 延迟下降，因为普通 CPU/OpenVINO 对零权重未必自动利用稀疏计算。若要稳定降低 FLOPs 和端侧延迟，下一步建议实现结构化通道剪枝，并配合少量 fine-tune 恢复精度。

## AI2-THOR 启动失败排查

`scripts/01_collect_ai2thor.py` 默认使用 `CloudRendering`，适合无显示器 Linux 服务器。如果初始化失败，脚本会打印原始异常和提示。常见排查方向：

- 服务器缺少图形相关依赖，例如 Unity 运行时需要的 OpenGL、X11、libGL、mesa 等库。
- 当前 `ai2thor` 版本与系统环境不兼容，可以尝试重新安装或换 Python/ai2thor 版本。
- 首次运行需要下载 AI2-THOR Unity build，国内或内网环境可能因为网络失败而无法启动。
- 容器环境可能缺少共享内存、图形库或必要系统包。

如果只是验证后续压缩链路，也可以临时把若干 `.jpg/.png` 图片放入 `data/ai2thor_images/`，然后从 `02_predict_baseline.py` 开始运行。

## 当前版本限制

- 当前版本使用预训练 YOLO，不进行 AI2-THOR 数据集微调。
- 当前版本主要评估模型大小和推理延迟，不正式计算 mAP。
- AI2-THOR 与 COCO 类别不完全一致，所以检测效果只作为 demo 可视化。
- INT8 导出依赖 Ultralytics/OpenVINO/NNCF 版本组合，如果导出失败，脚本会给出 warning，并继续保留 FP32/ONNX/OpenVINO 的比较链路。
- 剪枝脚本默认使用非结构化 magnitude pruning，主要用于快速跑通压缩实验流程，不等价于真正减少网络通道数的结构化剪枝。
- 后续可以扩展为：采集 bbox 标注、转换 YOLO 数据格式、fine-tune YOLO、正式计算 mAP。

## 与歌尔场景的关系

该 demo 可被解释为 AI/AR 智能眼镜第一视角视觉感知的端侧模型压缩验证场景。智能眼镜受限于算力、内存、功耗和散热，因此需要对视觉模型进行量化、剪枝或蒸馏等压缩，并评估压缩后是否仍满足实时检测需求。
