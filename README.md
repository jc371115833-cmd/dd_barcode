# DD-Barcode

定位（YOLO）+解码（ZXing）的二阶段条码检测框架。支持单图、文件夹处理及摄像头实时读码。

## 1 功能简介

- **三种模式**：灵活切换 `detect_only`（定位）、`decode_only`（解码）与 `detect_decode`（定位+解码）
- **多种码制**：兼容 QRCode、DataMatrix，以及 Code128、Code39、EAN-13 等多种常见一维条码
- **输入多样**：单张图片识别、本地文件夹批量处理、摄像头进行实时视频流读码
- **配置简单**：通过 YAML 配置文件即可完成所有参数设置，包括图像预处理、检测器、解码器参数
- **易于扩展**：解耦设计，支持接入自定义检测器和解码器（如Zbar库）

## 快速开始

要求：Python >= 3.12（目前主要在 Windows 下验证）。

### 1. 安装 PyTorch

本项目不强制绑定特定版本的 PyTorch。请根据你的硬件自行安装：

**CPU 版（推荐无独立显卡设备）**

```bash
# uv 或 pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Anaconda
conda install pytorch torchvision cpuonly -c pytorch
```

**GPU 版（以 CUDA 12.4 为例）**

```bash
# uv 或 pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Anaconda
conda install pytorch torchvision pytorch-cuda=12.4 -c pytorch -c nvidia
```

### 2. 安装项目依赖

安装完 PyTorch 后，安装剩余依赖（推荐使用 `uv`）：

```bash
uv venv
uv pip install -r requirements.txt
uv pip install -e .
```

*(注：使用* *`uv pip install`* *避免覆盖刚刚手动安装的 PyTorch)*

使用传统 `pip`：

```bash
pip install -r requirements.txt
pip install -e .
```

## 快速开始

### 命令行运行

程序默认读取 `src/dd_barcode/config/default_configs/config.yaml`。你可以直接修改该文件中的 `task.source` 和 `task.mode`。

```bash
dd-barcode
# 或
python main.py
```

当 `output.save: true` 时，运行结果（图片、CSV 明细、Summary 报表）将保存在 `runs/predict*` 目录下。

### Python API 调用

```python
import cv2
from pathlib import Path
from dd_barcode.config import load_config
from dd_barcode.core import Orchestrator

# 1. 加载配置
config = load_config("src/dd_barcode/config/default_configs/config.yaml")

# 2. 初始化编排器
orchestrator = Orchestrator(config)

# 3. 读图并执行
image = cv2.imread("test1.jpg")
result = orchestrator.run(image=image, save_ctx={"image_name": "test1.jpg"})

print(result.decodes)
```

## 配置说明

配置文件分为主配置和摄像头专属配置。详见文件内的中文注释。

- **主配置** (`config.yaml`)：控制任务模式、输入源、检测器 (`detector`)、预处理 (`preprocess_decoder`)、解码器 (`decoder`)、组合策略 (`pipeline`) 及输出 (`output`)。
- **摄像头配置** (`camera.yaml`)：控制摄像头索引、目标 FPS、弹窗显示内容及录像保存策略。

## 二次开发

项目采用注册中心管理核心组件：

- **扩展检测器**：继承并在 `src/dd_barcode/detectors/` 实现新类，暴露 `detect` 方法，在 `cli.py` 中注册。
- **扩展解码器**：继承并在 `src/dd_barcode/decoders/` 实现新类，暴露 `decode` 方法，在 `cli.py` 中注册。
- **扩展预处理**：在 `src/dd_barcode/preprocess/stages.py` 添加新函数，并同步更新 `schema.py`。

