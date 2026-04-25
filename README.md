# DD-Barcode

`DD-Barcode` 是一个面向工程落地的条码/二维码检测与解码项目，
采用“检测”和“解码”解耦的模块化架构，便于按业务需求替换模型、
扩展预处理链路以及接入不同的输出方式。

当前内置能力如下：

- `Detector` 负责定位目标区域，默认实现为 `YOLO`
- `Decoder` 负责读取条码内容，默认实现为 `zxing-cpp`
- `Orchestrator` 负责按运行模式组织完整处理流程

项目支持图片批处理与摄像头流处理，支持 `detect_only`、
`decode_only`、`detect_decode` 三种模式，并提供可视化结果、
CSV 明细和文本汇总报告。

## 项目简介

本项目适用于以下场景：

- 批量图片中的二维码、Data Matrix 与常见一维码识别
- 基于目标检测模型的条码区域定位
- 实时摄像头读码与视频结果留档
- 面向业务系统的可扩展读码组件开发

默认依赖为 CPU 版 `torch` 与 `torchvision`，开箱即可运行。
如需更高的 YOLO 推理性能，可自行切换为匹配环境的 GPU 版本。

## 功能特性

- 三种运行模式：`detect_only`、`decode_only`、`detect_decode`
- 单图、目录批处理和摄像头三类输入方式
- 解码前预处理链：灰度化、对比度增强、降噪、二值化、形态学、倾斜矫正
- 检测类别先验约束：可基于检测类别缩小解码候选类型
- `detect_decode` 模式支持 ROI 优先解码，并可配置失败后整图补扫
- 图片模式和摄像头模式均支持预读队列，降低 IO 对推理的阻塞
- 输出结果完整：可视化图片、`result.csv`、`yolo_detections.csv`、`summary.txt`
- 模块化注册中心：便于扩展自定义检测器、解码器和预处理流程

## 安装步骤

### 环境要求

- Python `>= 3.12`
- 推荐使用 [uv](https://github.com/astral-sh/uv) 管理依赖
- 当前主要在 Windows 环境下验证

### 安装依赖

在项目根目录执行：

```bash
uv sync
```

### 启动方式

安装完成后，可使用任一入口命令：

```bash
uv run dd-barcode
```

或：

```bash
uv run .\main.py
```

## 依赖清单

核心运行依赖如下：

- `pyyaml`
- `pydantic`
- `numpy`
- `opencv-python`
- `zxing-cpp`
- `ultralytics`
- `torch==2.6.0+cpu`
- `torchvision==0.21.0+cpu`

如需启用 GPU 推理，请自行替换为与本机 CUDA 环境匹配的
`torch` 与 `torchvision` 版本。

## 快速开始

### 默认配置文件

项目默认配置位于：

- `src/dd_barcode/config/default_configs/config.yaml`
- `src/dd_barcode/config/default_configs/camera.yaml`

命令行入口会默认读取这两份配置。

### 图片模式示例

主配置示例：

```yaml
task:
  mode: detect_decode
  source: test1.jpg
  camera_config_path: src/dd_barcode/config/default_configs/camera.yaml
```

执行命令：

```bash
uv run dd-barcode
```

当 `task.source` 指向目录时，程序会自动遍历目录下的支持图片文件。

### 摄像头模式示例

主配置示例：

```yaml
task:
  mode: detect_decode
  source: camera
  camera_config_path: src/dd_barcode/config/default_configs/camera.yaml
```

执行命令：

```bash
uv run dd-barcode
```

### Python 调用示例

除命令行外，也可以从 Python 代码中直接调用：

```python
from pathlib import Path

import cv2

from dd_barcode.config import load_config
from dd_barcode.core import Orchestrator

config = load_config("src/dd_barcode/config/default_configs/config.yaml")
orchestrator = Orchestrator(config)

image = cv2.imread(str(Path("test1.jpg")))
result = orchestrator.run(image=image, save_ctx={"image_name": "test1.jpg"})

print(result.decodes)
```

### 输出结果

当 `output.save: true` 时，程序会在 `runs/predict*` 目录生成以下文件：

- `visualization/`：可视化结果图
- `result.csv`：解码结果明细
- `yolo_detections.csv`：检测框明细
- `summary.txt`：综合汇总报告
- `summary_detect_only.txt`：仅检测模式汇总
- `preprocess_steps/`：预处理过程图像

## 配置说明

### 主配置结构

主配置包含以下部分：

- `task`：运行模式、输入源、摄像头配置路径
- `detector`：检测器名称及其私有参数
- `preprocess_decoder`：解码前预处理链配置
- `decoder`：解码器名称及其私有参数
- `pipeline`：检测与解码之间的组合策略
- `output`：可视化、保存、CSV 与汇总输出选项

### `pipeline` 关键选项

- `use_class_prior`：是否根据检测类别约束候选码制
- `full_image_fallback`：在 `detect_decode` 模式下，ROI 解码未命中时是否自动整图补扫
- `prior_min_conf`：类别先验生效的最小检测置信度
- `class_symbol_map`：检测类别到解码码制的映射关系

### 摄像头配置结构

摄像头配置采用扁平结构，主要字段包括：

- `camera_index`
- `target_fps`
- `max_frames`
- `show_window`
- `window_title`
- `quit_key`
- `show_overlay`
- `show_fps`
- `show_mode`
- `show_frame_index`
- `save_video`
- `video_name`
- `video_codec`
- `video_fps`
- `save_frames`

## API 说明

以下接口是当前版本最核心、最适合对外集成的 API。

### `dd_barcode.cli`

- `main() -> None`
  命令行入口，负责加载配置、注册内置插件并调度图片模式或摄像头模式。

### `dd_barcode.config`

- `load_config(path: str) -> AppConfig`
  加载主配置文件并返回结构化配置对象。
- `load_camera_config(path: str) -> CameraConfig`
  加载摄像头配置文件。
- `AppConfig`
  项目主配置模型。
- `CameraConfig`
  摄像头配置模型。

### `dd_barcode.core`

- `Orchestrator(config: AppConfig)`
  核心编排器，负责统一调度检测、预处理与解码流程。
- `Orchestrator.run(image, save_ctx) -> RunOutput`
  处理单张图像并返回标准化结果。
- `Detection`
  检测结果数据结构。
- `DecodeResult`
  解码结果数据结构。
- `RunOutput`
  单张图像处理结果容器。

### `dd_barcode.detectors`

- `YoloDetector(params)`
  基于 Ultralytics YOLO 的检测器实现。
- `YoloDetector.detect(image, context) -> list[Detection]`
  返回检测框列表。

### `dd_barcode.decoders`

- `ZxingDecoder(params)`
  基于 `zxing-cpp` 的解码器实现。
- `ZxingDecoder.decode(image, rois, context) -> list[DecodeResult]`
  返回解码结果列表。

### `dd_barcode.output`

- `Visualizer`
  负责可视化绘制、图片保存与 CSV 输出。
- `SummaryReporter`
  负责从 CSV 聚合生成汇总报告。

## 项目结构

```text
dd_barcode/
|-- main.py
|-- pyproject.toml
|-- README.md
`-- src/
    `-- dd_barcode/
        |-- __init__.py
        |-- cli.py
        |-- config/
        |   |-- __init__.py
        |   |-- loader.py
        |   |-- schema.py
        |   `-- default_configs/
        |       |-- camera.yaml
        |       `-- config.yaml
        |-- core/
        |   |-- __init__.py
        |   |-- contracts.py
        |   |-- entities.py
        |   |-- orchestrator.py
        |   `-- registry.py
        |-- decoders/
        |   |-- __init__.py
        |   `-- zxing_decoder.py
        |-- detectors/
        |   |-- __init__.py
        |   `-- yolo_detector.py
        |-- output/
        |   |-- __init__.py
        |   |-- summary.py
        |   `-- visualizer.py
        `-- preprocess/
            |-- __init__.py
            `-- stages.py
```

## 开发说明

### 扩展检测器

1. 在 `src/dd_barcode/detectors/` 中新增实现类。
2. 保持 `detect(image, context)` 的调用约定。
3. 在 `src/dd_barcode/cli.py` 中通过 `detector_registry.register()` 注册。

### 扩展解码器

1. 在 `src/dd_barcode/decoders/` 中新增实现类。
2. 保持 `decode(image, rois, context)` 的调用约定。
3. 在 `src/dd_barcode/cli.py` 中通过 `decoder_registry.register()` 注册。

### 扩展预处理链

1. 在 `src/dd_barcode/preprocess/stages.py` 中新增预处理函数。
2. 在 `src/dd_barcode/config/schema.py` 中补充配置字段。
3. 在 `run_decoder_preprocess()` 中组装新的调用链。

## 测试与校验

当前仓库尚未提供自动化测试。建议至少执行以下校验：

```bash
uv run python -m compileall src
uv run dd-barcode --help
```

如果用于公开发布，建议后续补充：

- `pytest` 单元测试
- 配置加载测试
- 检测器与解码器的最小集成测试
- README 示例命令的 CI 校验

## 已知限制

- 当前默认流程仍依赖本地模型权重与样例输入数据
- 自动化测试尚未补齐，回归验证仍以人工检查为主
- GPU 推理能力依赖调用者自行安装匹配版本的 `torch` 与 `torchvision`

## 发布建议

在公开发布到 GitHub 或其他代码托管平台前，建议补齐以下仓库元信息：

- `LICENSE`
- `CHANGELOG.md`
- CI 配置
- Issue Template 与 Pull Request Template
