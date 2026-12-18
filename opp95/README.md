# SpatialNet R95 · Ascend 310P3

只需取本目录，另备自己的原始模型目录和可信的 epoch96 权重。构建时用 msopgen 生成工程骨架，再写入算子实现、tiling、形状和类型推导、ONNX 插件注册。转换时走 ONNX → ATC → OM → converter_lite → MindIR。每个静态 batch 对应一个模型，ONNX 中只有一个 vosa::VosaReal95 节点。

## 构建和安装

实测 Linux aarch64、CANN 9.2.1（含 310P 算子包、msopgen、ATC）、MindSpore Lite 2.11.0 Ascend 版。先加载对应 CANN 环境，确认 ASCEND_HOME_PATH 和 ASCEND_OPP_PATH 指向同一安装。以下命令在 opp95 下执行。建议留出至少 4 GiB 可用内存供 ATC 使用。

```bash
bash build.sh
bash build/build_out/custom_opp_*.run --quiet
ls "$ASCEND_OPP_PATH/vendors/vosar95"
```

重复构建用 `bash build.sh build2` 指定新目录。安装需有 OPP 写权限，已有同名 vendor 会被升级。若 msopgen 版本或模板不同，检查生成的 framework/onnx_plugin 中 OriginOpType 为 `vosa::1::VosaReal95`，确保内核编译关闭自动同步。

## 导出与转换

导出使用 CPU，实测 Python 3.12、PyTorch 2.10.0+cpu、NumPy 1.26.4、ONNX 1.17.0。准备好原模型的 Python 依赖。MODEL_ROOT 下应有以下文件。

```text
logger.py
genonnx_infer/SpatialnetMaskProj_merged_without_net2_clean_v1.py
genonnx_infer/net/SpatialNet/{norm,non_linear,linear_group}.py
saved_model/CompressedoSpatialNetLSTMMappingBandSplit6CFB_pnr_v6v3v3_0422/epoch96_snapshot.tar
```

```bash
export MODEL_ROOT=/path/to/voiceprint_denoising
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# 可选，关闭融合，调用原模型的常规 FP32 ONNX 导出
python3 export.py "$MODEL_ROOT" --batch-size 1
# 开启融合，调用原模型的 build_hfdual_model 加载权重
python3 export.py "$MODEL_ROOT" --mega-kernel --batch-size 128
# LITE 指向解压后的 Lite SDK 根目录
export LITE=/path/to/mindspore-lite
export PATH="$LITE/tools/converter/converter:$PATH"
export LD_LIBRARY_PATH="$LITE/tools/converter/lib:$LITE/runtime/lib:$LD_LIBRARY_PATH"
bash convert.sh models/vosa128.onnx
```

batch 取 1–128。convert.sh 仅用于上述融合 ONNX。它读取静态 batch 并生成 Lite OM 解析需要的输入输出配置。权重以 int32 原始字打包进 initializer，禁止量化、改精度或换用其他模型的 plan。生成的 ONNX、OM、MindIR 都含私有权重，请妥善保管。

## Python 推理

推理机需要匹配的 Ascend 驱动、CANN 运行环境、NumPy 和 mindspore_lite。可只复制 `models/vosa128.mindir` 和示例 `predict.py`，无需原模型、OM、额外算子动态库、编译工程或专用可执行文件。predict.py 仅封装标准 Lite API，可直接内联。卡 0 示例可连续调用。

```python
import numpy as np
from predict import Stream, pack

stream = Stream("models/vosa128.mindir")
rng = np.random.default_rng(42)
for _ in range(3):
    spectra = [rng.standard_normal((128, 2, 2, 257), dtype=np.float32) for _ in range(4)]
    emb = rng.standard_normal((128, 128, 1, 1), dtype=np.float32)
    audio = stream.predict(pack(*spectra, emb))
    assert audio.shape == (128, 2, 2, 256) and np.isfinite(audio).all()
```

融合接口采用打包布局。按原导出 input_tuple 前五项的顺序传入四个频谱和声纹向量。每路每次两帧，frames 为 FP32 [B,4352]，audio 为 FP32 [B,1024]。原有缓存合并为 history 和 updated，均为 [B,799776] 的 FP32 存储，含内部混合精度数据，必须原样回传。初始化见 Stream.reset。保持各路槽位顺序固定，整批切换会话时调用 reset()。两个状态缓冲交替使用，B=128 共约 781 MiB。预分配输出时将 audio 和 updated 同时放在卡上，再把 audio 取回主机。

实测将 vosar95 移出 vendors 后在全新 Python 进程中加载 MindIR。卡 0、B=128、两组各三次连续推理，逐路对照 FP32 PyTorch，最大 MSE 7.491e-8 以内，最低余弦相似度 0.99999069 以上。预热后 50 批（含 pack、传输、predict 和拆分返回）中位数 20.23 ms，P95 20.48 ms，未满足 19.5 ms。结果仅适用于本次硬件和测试输入。
