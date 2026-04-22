# DD-Barcode

基于模块化架构的高性能条码/二维码检测与解码框架。该项目将“检测 (Detect)”与“解码 (Decode)”解耦，支持独立的流程组合、多阶段图像预处理、实时摄像头流以及丰富的报表输出。

## 🌟 核心特性

- **三种运行模式**：支持 `detect_only`（仅 YOLO 检测）、`decode_only`（仅 ZXing 解码）、`detect_decode`（YOLO 定位 + ZXing 解码）。
- **多阶段预处理**：提供 `preprocess_detector` 和 `preprocess_decoder` 两个独立阶段，支持灰度化、CLAHE 对比度增强、高斯/中值降噪、Otsu/自适应二值化、形态学操作等。
- **丰富的输入源**：支持单张图片、批量文件夹，以及摄像头实时视频流输入（帧率控制、视频录制、结果叠加）。
- **模块化插件架构**：通过 `registry` 注册中心管理，轻松接入不同的检测器（如 OpenCV 传统检测）或解码器（如 ZBar）。
- **详尽的统计输出**：生成可视化结果图、`result.csv`（详细解码结果与耗时）、`yolo_detections.csv`（目标检测结果），以及多维度聚合的 `summary.txt`（包含解码率、按图片平均耗时、各阶段耗时、检测类别分布）。此外还支持保存**多阶段的预处理过程图**，方便深度调试。

## ⚙️ 环境依赖与安装

项目基于 Python >= 3.12，推荐使用 [uv](https://github.com/astral-sh/uv) 作为包管理工具以获得极速的安装体验。

### 1. 安装基础依赖

```bash
# 切换到项目目录
cd e:/my_workspace/dd_barcode

# 使用 uv 同步依赖（自动创建虚拟环境并安装 numpy, opencv, pyyaml, zxing-cpp, ultralytics 等）
uv sync
```

### 2. 配置 GPU 支持的 PyTorch (可选但强烈推荐)

`ultralytics` 默认会安装 PyTorch，但如果在 Windows 下需要确保使用 CUDA (GPU) 版本以获得最佳的 YOLO 推理速度，可以直接使用 uv 的 `--torch-backend=auto` 标志进行重装，让其自动匹配你本机的 GPU 环境：

```bash
uv pip install torch torchvision torchaudio --torch-backend=auto
```
*注：如果你更习惯手动指定版本，也可以通过 `--index-url https://download.pytorch.org/whl/cu121` 这样的方式进行安装。*

## 🚀 快速开始

所有参数均通过配置文件驱动，避免了冗长的命令行参数。项目中提供了主配置 `config.yaml` 和摄像头专属配置 `camera_config.yaml`。

### 运行图片/文件夹模式
确保 `config.yaml` 中 `camera.enabled: false`，配置好 `input.source`（可以是单张图片或文件夹），然后运行：

```bash
uv run dd-barcode --config config.yaml
```

### 运行摄像头模式
在 `config.yaml` 中设置 `camera.enabled: true`，并在 `camera_config.yaml` 中配置你需要的摄像头参数（帧率、保存视频等），然后运行：

```bash
uv run dd-barcode --config config.yaml
```

## 📁 项目结构

```text
dd_barcode/
├── config.yaml            # 主配置文件（运行模式、输入源、预处理参数、检测/解码参数）
├── camera_config.yaml     # 摄像头专用配置（显示参数、帧率控制、视频输出）
├── pyproject.toml         # 项目元数据与依赖定义
├── README.md              # 项目文档
└── src/dd_barcode/
    ├── core/              # 核心编排逻辑、实体定义与插件注册中心
    ├── config/            # 配置模型（dataclass）与 YAML 加载器
    ├── preprocess/        # 图像处理管道（灰度、二值化、CLAHE等）
    ├── detectors/         # 定位器实现（YOLO 封装）
    ├── decoders/          # 解码器实现（ZXing 封装）
    ├── output/            # 结果输出（可视化绘制、CSV、Summary 报表）
    └── cli.py             # 命令行入口
```

## 🛠 二次开发指南

项目采用松耦合架构，核心组件均有详细的中文类型提示与文档注释：
1. **添加新检测器**：继承 `Detector`，在 `src/dd_barcode/detectors/` 实现逻辑，并在 `cli.py` 中通过 `detector_registry.register` 注册。
2. **添加新解码器**：继承 `Decoder`，在 `src/dd_barcode/decoders/` 实现逻辑，通过 `decoder_registry.register` 注册。
3. **增加预处理方法**：在 `src/dd_barcode/preprocess/stages.py` 中扩展对应函数，并在 `config/schema.py` 补充配置项即可。

---
*Created by [handsome-boy_lingyao14] | 基于 Python & OpenCV & Ultralytics*
