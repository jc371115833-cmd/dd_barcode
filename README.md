# DD-Barcode

定位（YOLO）+解码（ZXing）的二阶段、多种类条码检测框架。支持单图、文件夹处理及摄像头实时读码。支持在Jetson上部署+TensorRT量化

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

### 2.2 安装 PyTorch（Jetson / 个人电脑）

> **⚠️ 重点注意 (Jetson Orin NX/Nano 用户)：**
>
> 在 ARM 架构的 Jetson 上，**绝对不能**通过 `pip install torch` 或 `conda install pytorch` 安装！否则将无法使用 GPU（无 CUDA 支持）。

**Jetson 专属安装步骤（以 Python 3.10 为例）**

在 Jetson 环境下，直接使用系统自带编译好的 PyTorch 和 Torchvision 是最稳定且不易卡死的方法（因为从源码编译通常会因为内存和环境问题失败）。

假设本机的 Python 3.10 系统环境中已经安装好了对应的 `torch` 和 `torchvision` (例如位于 `/usr/local/lib/python3.10/dist-packages/`)，我们可以直接将其复制到 Conda 环境中。

请在终端执行以下 Python 脚本，完成核心库的拷贝：

```python
# 终端直接运行 python，或者保存为脚本运行
import shutil, os

src_dirs = [
    '/usr/local/lib/python3.10/dist-packages/torch',
    '/usr/local/lib/python3.10/dist-packages/torchgen',
    '/usr/local/lib/python3.10/dist-packages/torchvision',
    '/usr/local/lib/python3.10/dist-packages/torch-2.5.0a0+872d972e41.nv24.8.dist-info',
    '/usr/local/lib/python3.10/dist-packages/torchvision-0.20.0a0+afc54f7.dist-info'
]

# 替换为你的 Conda 环境路径
dest_dir = '/home/jetson/anaconda3/envs/barcode/lib/python3.10/site-packages'

for src in src_dirs:
    if not os.path.exists(src): continue
    dest = os.path.join(dest_dir, os.path.basename(src))
    if os.path.exists(dest):
        shutil.rmtree(dest) if os.path.isdir(dest) else os.remove(dest)
    print(f"Copying {src} to {dest}")
    shutil.copytree(src, dest)
```

> **注意：** 也可以在创建 Conda 环境时，直接使用 `conda create -n barcode python=3.10 --system-site-packages` 来继承系统包，以避免手动拷贝。

**普通个人电脑（Windows / x86 Linux 用户）**

```bash
# GPU 版（以 CUDA 12.4 为例）
conda install pytorch torchvision pytorch-cuda=12.4 -c pytorch -c nvidia

# CPU 版（推荐无独立显卡设备）
conda install pytorch torchvision cpuonly -c pytorch
```

### 2.3 安装项目依赖

安装完你自己的 `PyTorch` / `Torchvision` 后，再安装项目依赖。

```bash
uv pip install -e .
uv pip install ultralytics --no-deps
```

- 第一条命令只安装项目基础依赖，不会自动安装 `PyTorch`。
- 第二条命令安装 `ultralytics`，并通过 `--no-deps` 明确禁止它覆盖你已经手动安装好的 `torch` / `torchvision`。
- 执行后会注册 `dd-barcode` 命令行入口。

> 不要使用 `uv sync`，因为 `uv sync` 会无视当前的 conda 环境，强制在项目目录下创建一个新的 `.venv` 虚拟环境。
> 后续如果需要升级 `ultralytics`，仍建议使用 `uv pip install ultralytics --no-deps`，避免误改 `torch` 相关依赖。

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

