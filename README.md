# SpatialNet 原生接口 · Ascend 310P3

本分支单独交付 ONNX 直接转换为 MindIR 的版本。分支根目录只保留本功能、复现说明和项目约束。与 main 共享提交历史，请单独检出，不要把整棵目录覆盖回实验分支。

```bash
git clone --depth 1 --single-branch -b feature/lite-native-io https://github.com/ishin-kobayashi/vosa-voiceprint.git vosa-native
cd vosa-native
```

## 1. 编译安装

实测 Linux aarch64，CANN 9.2.1，MindSpore Lite 2.11.0 Ascend 版。需要 310P 开发工具链、msopgen、CMake、g++。先加载本机 CANN 环境，确保 ASCEND_HOME_PATH、ASCEND_OPP_PATH 指向同一套安装。转换期间建议至少提供 4 GiB 可用内存。

```bash
bash build.sh
bash build/build_out/custom_opp_*.run --quiet
ls "$ASCEND_OPP_PATH/vendors/vosanative"
```

build.sh 调用 msopgen 生成工程，注入 host.cpp、kernel/ 和 ONNX 注册。默认目录已存在时用 `bash build.sh build2` 并改用新目录中的安装包。安装需有 OPP 写权限，已有 vosanative 会被升级。该名称可与 vosar95 共存。

## 2. 导出

实测 Python 3.12、PyTorch 2.10.0+cpu、NumPy 1.26.4、ONNX 1.17.0。另备原模型依赖和可信权重，MODEL_ROOT 目录包含以下文件。

```text
logger.py
genonnx_infer/SpatialnetMaskProj_merged_without_net2_clean_v1.py
genonnx_infer/net/SpatialNet/{norm,non_linear,linear_group}.py
saved_model/CompressedoSpatialNetLSTMMappingBandSplit6CFB_pnr_v6v3v3_0422/epoch96_snapshot.tar
```

```bash
export MODEL_ROOT=/path/to/voiceprint_denoising
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# 可选，走原始全 FP32 导出
python3 export.py "$MODEL_ROOT" --batch-size 1 --output-dir original
# 单节点融合，batch 固定在 1–128 之间
python3 export.py "$MODEL_ROOT" --mega-kernel --batch-size 128
```

开关开启后调用原模型的 build_hfdual_model 加载权重。pack/ 仅在导出阶段整理固定权重与计算计划，生成 ONNX 的 int32 initializer。它不占运行时输入。请勿改动该常量的数据类型或对其量化。导出文件含真实权重，需自行保管。

## 3. 直接转换

```bash
export LITE=/path/to/unpacked-mindspore-lite-sdk
bash convert.sh models/vosa128.onnx
```

LITE 根目录应有 tools/converter 和 runtime。脚本临时编译 parser.cpp，在 Lite 注册 VosaNative 节点、输入输出端口和形状推导，通过 `converter_lite --fmk=ONNX --device=Ascend --saveType=MINDIR` 生成 models/vosa128.mindir。无需运行 ATC 或提供中间 OM 文件。Lite 在转换进程内调用 Ascend 后端编译。CANN 侧的 ONNX 注册本身无法替代 Lite 的节点解析器。转换完成后临时插件和配置自动清除。

2.11.0 实测会打印找不到内置 OpAdapter 的警告，随后仍可通过自定义算子路径完成转换。请以退出状态、CONVERT RESULT SUCCESS 和实际推理为准。不要额外指定 outputDataFormat，实测强制覆盖会使多输出形状推导失败。

## 4. 在卡 0 上直接推理

推理机准备匹配的驱动、CANN 运行环境、mindspore_lite 和 NumPy。单独使用 MindIR 即可调用标准 API。下面的示例把状态留在设备上。验证脚本另需 predict.py、smoke.py、abi.json。

```bash
python3 smoke.py models/vosa128.mindir
```

```python
import numpy as np
from predict import Stream

stream = Stream("models/vosa128.mindir")
rng = np.random.default_rng(42)
emb = rng.standard_normal((128, 128, 1, 1), dtype=np.float32)
frames = [rng.standard_normal((128, 2, 2, 257), dtype=np.float32) for _ in range(4)]
audio = stream.predict(*frames, emb)
assert audio.shape == (128, 2, 2, 256)
```

模型本身有 58 个输入和 54 个输出，均为独立 FP32 张量。abi.json 按顺序记录输入和输出名称以及去掉 batch 后的形状。四个频谱按原始 ONNX 位置 x_his12、x_his8、x_his4、x_cur 传入，然后是 emb 和 53 个独立状态。输出为 out1st 和 53 个更新状态。用自己的调度时，将上一轮 outputs[1:] 依次作为本轮 inputs[5:]，不要改变路的顺序。首轮初始化见 Stream.reset。预分配输出时将音频和状态都分配在卡上。仅需音频时只取回 out1st。Stream 是可选的 Python 示例，内部直接调用 model.predict，状态张量在两组缓冲中轮换。kernel/native_io.h 在同一次模型内核启动中处理内部布局转换。

## 验证结果

B=128、每路两帧。原始 ONNX 有 2286 个节点，融合后只有 VosaNative 一个节点。核对原始 ONNX、融合 ONNX 和 Lite 推理接口的名称、顺序及形状。两组真实权重测试各连续三轮，每轮逐路对照 CPU FP32 PyTorch。音频最大 MSE 7.491e-8 以内，最低余弦 0.99999069 以上。53 个状态逐项最大 MSE 1.184e-6 以内，最低余弦 0.99999817 以上。移走 vosanative 和 vosar95 后用全新 Python 进程验证了第二组输入和状态重置。

预热 5 批后实测 50 批，包括请求组批、传输、predict、同步和拆分音频返回，状态驻卡。移走算子包的测试中位数 32.91 ms，P95 33.32 ms，未达到 19.5 ms。smoke.py 只检查接口、有限值和状态重置，不代替精度与时延验收。

