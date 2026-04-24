"""
core 包
================================================================================
框架的核心骨架，定义了基础数据实体 (entities)、接口契约 (contracts)、
编排器 (orchestrator) 和组件注册中心 (registry)。

功能概述:
    - entities.py: 定义 Detection / DecodeResult / RunOutput 等核心数据结构
    - contracts.py: 定义 Detector / Decoder 抽象接口，约束检测器和解码器的实现规范
    - orchestrator.py: 核心编排器 Orchestrator，控制检测+解码流水线的执行流程
    - registry.py: 组件注册中心 (detector_registry / decoder_registry)，实现插件化架构

对外接口:
    Orchestrator       -> 核心编排器类
    Detection          -> 检测结果数据类
    DecodeResult       -> 解码结果数据类
    RunOutput          -> 最终输出数据类
    detector_registry  -> 检测器全局注册表
    decoder_registry   -> 解码器全局注册表

抽象接口 (由具体实现类继承):
    Detector(ABC)      -> 检测器基类，定义 detect() 抽象方法
    Decoder(ABC)       -> 解码器基类，定义 decode() 抽象方法

内部模块:
    entities.py     -> 数据实体
    contracts.py    -> 抽象接口
    orchestrator.py -> 核心编排逻辑
    registry.py     -> 组件注册中心
================================================================================
"""

from .entities import DecodeResult, Detection, RunOutput
from .orchestrator import Orchestrator
from .registry import decoder_registry, detector_registry

__all__ = [
    "Orchestrator",
    "Detection",
    "DecodeResult",
    "RunOutput",
    "detector_registry",
    "decoder_registry",
]
