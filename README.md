# SpatialNet 中间版 SpatialNetFusion

本分支从项目实验 v244_31 提取，独立使用 OPP vendor `spatialnetfusion`。ONNX 和 CANN 算子类型及直调内核名统一为 `SpatialNetFusion`，msopgen 工程入口为 `spatial_net_fusion`。切换时请重新安装 OPP、导出 ONNX 并转换 MindIR。旧模型保留原名称。与后续 160 路实验隔离。原始 58 个输入和 54 个输出均为 FP32。每路每次 2 帧，每个静态 batch 启动一次融合内核。5 个外部输入分别上传，53 个状态张量在设备双缓冲，音频返回主机。请求应固定绑定到同一槽位。新会话开始前调用 Stream.reset() 重置整批状态。

## 构建与导出

实测 Linux aarch64、310P3、CANN 9.2.1、MindSpore Lite 2.11.0 Ascend、Python 3.12、PyTorch CPU、NumPy 和 ONNX。先加载 CANN 环境，准备 msopgen、CMake、g++、bisheng，安装与 SDK 匹配的 mindspore_lite 及原模型依赖。转换建议预留至少 4 GiB 可用内存。以下命令在分支根目录执行。

```bash
bash build.sh
bash build/build_out/custom_opp_*.run --quiet
ls "$ASCEND_OPP_PATH/vendors/spatialnetfusion"
```

安装需要 OPP 写权限。已有同名 vendor 会升级。重复构建请指定空闲目录，如 `bash build.sh build2`，并使用对应目录下的安装包。原模型根目录应包含下列文件和模块。

```text
logger.py
genonnx_infer/SpatialnetMaskProj_merged_without_net2_clean_v1.py
genonnx_infer/net/SpatialNet/{norm,non_linear,linear_group}.py
saved_model/CompressedoSpatialNetLSTMMappingBandSplit6CFB_pnr_v6v3v3_0422/epoch96_snapshot.tar
```

```bash
export MODEL_ROOT=/path/to/voiceprint_denoising
export LITE=/path/to/unpacked-mindspore-lite-sdk
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for b in 144 160; do
  python3 export.py "$MODEL_ROOT" --mega-kernel --batch-size "$b"
  bash convert.sh "models/vosa$b.onnx"
  python3 smoke.py "models/vosa$b.mindir"
done
# 关闭融合，调用原脚本的 FP32 导出
python3 export.py "$MODEL_ROOT" --batch-size 1 --output-dir original
```

开启融合时从原模型 build_hfdual_model 加载可信权重。ONNX 的 plan 是含权重和计算计划的 INT32 常量，不能量化。模型和 plan.bin 含权重，须自行保管。转换脚本临时编译 Lite 解析插件，启用掩码优化并隔离缓存，直接调用 converter_lite 从 ONNX 生成 MindIR。无需单独执行 ATC。推理使用 predict.py 中的 mindspore_lite.Model.predict，运行时无需加载转换插件或另行编译直调程序。

## 复验

```bash
# 生成两个 128 路、各三步的参考集，约 2 GiB
python3 reference.py "$MODEL_ROOT" refs
for b in 144 160; do
  taskset -c 0 python3 benchmark.py "models/vosa$b.mindir" --windows 300 --refs refs/real128 refs/hold128
  bash direct.sh "$b" "models/vosa$b.onnx" refs/real128 refs/hold128
done
```

taskset 指定主机 CPU，NPU 始终使用卡 0。直调脚本从对应 ONNX 取出常量，替换同源内核的 tiling 入口，独立编译并串行测试。默认 1,000 个窗口，可设置 WINDOWS。Lite 省略 --refs 时仅用固定随机请求测速。参考数据由真实权重、固定随机声谱与声纹生成，不代表生产录音。取第一组 128 路和第二组前 16 或 32 路，Lite 还会交换两组顺序。精度逐路逐张量对照原生 PyTorch FP32，连续 3 步，要求 MSE < 1e-5 且余弦 > 0.99999。计时阶段循环输入并持续更新状态，未做千步精度对照。

计时从请求组批到全部音频结果交付，含 H2D、执行、同步、D2H 及状态交换。不含网络、初始化、文件读取和离线精度计算。直调返回锁页内存视图，下一窗口开始前须消费完毕。Lite 返回主机音频副本。直调预热 8 次，Lite 预热 16 次。

## 卡 0 实测

以下为端到端毫秒数。直调默认按 8 + 80 + 剩余路数组批，Lite 单次调用整批 MindIR。两条路径独立计时。

|路径|路数|中位数|P99|最大|19.5 ms 内完成|
|---|---:|---:|---:|---:|---:|
|直调|144|18.1800|18.6809|19.6314|997/1000|
|直调，两组参考集交换|144|18.2067|22.1389|24.2589|939/1000|
|直调|160|20.1840|25.9348|28.4738|0/1000|
|Lite Python|144|20.4924|23.3811|25.6747|0/300|
|Lite Python|160|22.8717|28.2702|29.4582|0/300|

Lite 两个 batch 的音频最大 MSE 为 7.80e-8，最低余弦 0.9999923595。状态最大 MSE 为 3.36e-7（向上取整），最低余弦 0.99999918（向下取整）。精度均通过。

144 路直调首轮 P99 低于预算，仍有长尾。直调固定主机 CPU 1 时为 953/1000，固定 CPU 0 且切为 8+136 时为 912/1000。Lite 双线程 16+128 试验使用随机请求，中位数 20.09 ms，未采用。请勿将直调成绩套用到 Lite，或将单次测试视为逐窗口时延保证。
