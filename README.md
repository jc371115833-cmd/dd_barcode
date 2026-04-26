# DD-Barcode

定位（YOLO）+解码（ZXing）的二阶段、多种类条码检测框架。支持单图、文件夹处理及摄像头实时读码。

作者：KingKing

## 1 功能简介

- **三种模式**：灵活切换 `detect_only`（定位）、`decode_only`（解码）与 `detect_decode`（定位+解码）
- **多种码制**：兼容 QRCode、DataMatrix，以及 Code128、Code39、EAN-13 等多种常见一维条码
- **输入多样**：单张图片识别、本地文件夹批量处理、摄像头进行实时视频流读码
- **配置简单**：通过 YAML 配置文件即可完成所有参数设置，包括图像预处理、检测器、解码器参数
- **易于扩展**：解耦设计，支持接入自定义检测器和解码器（如Zbar库）

## 2 快速开始

```Shell
git clone https://gitee.com/handsome-monkey/dd_barcode
cd dd_barcode
```

### 2.1 新建conda环境

```bash
conda create -n barcode python=3.10 -y
conda activate barcode
```

推荐使用 `uv` 安装依赖（极速安装、极简管理）

```Shell
pip install uv
```

### 2.2 安装 PyTorch（使用conda更兼容）

**CPU 版（推荐无独立显卡设备）**

```bash
conda install pytorch torchvision cpuonly -c pytorch
```

**GPU 版（根据实际选择，以 CUDA 12.4 为例）**

```bash
conda install pytorch torchvision pytorch-cuda=12.4 -c pytorch -c nvidia
# 注：在Jetson上问ai怎么安装就行
```

### 2.3 安装项目依赖

安装完 PyTorch 后，将项目以**可编辑模式**安装到当前 conda 环境：

```bash
uv pip install -e .
# 注：pytorch可能会被覆盖，要重新装一遍
```

- 执行后会自动安装 `pyproject.toml` 中列出的所有第三方依赖，同时注册 `dd-barcode` 命令行入口。

> 不要使用 `uv sync`，因为 `uv sync` 会无视当前的 conda 环境，强制在项目目录下创建一个新的 `.venv` 虚拟环境。
> 后续如果在开发过程中需要安装新的第三方库，同样使用 `uv pip install` 即可。

### 2.4 运行程序

```python
from dd_barcode import BarcodeScanner

scanner = BarcodeScanner(
    # 默认参数位于src\dd_barcode\config\default_configs\config.yaml
    mode="detect_decode",          # detect_decode | detect_only | decode_only 三种模式
    # source="camera",                # 摄像头："camera"
    source="test1.jpg",                        # 支持输入：图片 | 文件夹
)

result = scanner.scan()
```

### 2.5 命令行运行

程序默认读取 `src/dd_barcode/config/default_configs/config.yaml`。

```bash
dd-barcode
```

## 配置说明

配置文件分为主配置和摄像头专属配置。

- **主配置** (`config.yaml`)：控制任务模式、输入源、检测器 (`detector`)、预处理 (`preprocess_decoder`)、解码器 (`decoder`)、组合策略 (`pipeline`) 及输出 (`output`)。
- **摄像头配置** (`camera.yaml`)：控制摄像头索引、目标 FPS、弹窗显示内容及录像保存策略。

## 二次开发

项目采用注册中心管理核心组件：

- **扩展检测器**：继承并在 `src/dd_barcode/detectors/` 实现新类，暴露 `detect` 方法，在 `cli.py` 中注册。
- **扩展解码器**：继承并在 `src/dd_barcode/decoders/` 实现新类，暴露 `decode` 方法，在 `cli.py` 中注册。
- **扩展预处理**：在 `src/dd_barcode/preprocess/stages.py` 添加新函数，并同步更新 `schema.py`。

## 5 依赖与开源声明

本项目基于以下开源库构建

- [Ultralytics](https://github.com/ultralytics/ultralytics)（[AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE)）
- [ZXing-C++](https://github.com/zxing-cpp/zxing-cpp)（[Apache 2.0](https://github.com/zxing-cpp/zxing-cpp/blob/master/LICENSE)）

