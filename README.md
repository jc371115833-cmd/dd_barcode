
# yolozxing_modular

一个用于演示 `detect` 与 `decode` 解耦组合的参考框架。

## 特性
- 三种模式：`detect_only`、`decode_only`、`detect_decode`
- 两段预处理：`detector_preprocess` 与 `decoder_preprocess`
- 插件式注册：`detector` / `decoder` 可自由组合
- 统一配置：`config.yaml`

## 快速开始
```bash
uv sync
uv run yolozxing-modular --config config.yaml
```
