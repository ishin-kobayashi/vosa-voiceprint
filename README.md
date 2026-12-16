# 声纹降噪整网单 Kernel 1207r35

卡 0 交付版，服务器工作目录 /workspace/voice/phase2/v1207r35。128 路精度、逐轮时延及验收口径见 ITERATION35.md。原始 1201、1202 及试验目录保留。仅使用用户提供的主入口和种子 42 的未训练权重，忽略插件。测试覆盖固定的两帧谱输入和 53 份流式状态，不能据此判断实际降噪音质。

## 交付文件

[验收报告](ITERATION35.md) · [性能汇总](summary.csv) · [精度汇总](accuracy.csv) · [原始记录](results/) · [下载完整压缩包](dist/voice-mega-310p-v1207r35.zip)

仅复核归档结果可在仓库根目录执行 `python validate35.py`。已测试动态库为 `mega.so`，重新编译会替换该文件。

## 复现

新格式 1207 需要运行本版 prepare.py，它会调用 fold35.py 折叠指数近似参数。旧版 1206 打包文件不能混用。

在 voice-mega-310p 容器加载 CANN 环境。仓库已包含 model.py 和 voice_static_seed42.pt。公开副本将插件安装注释中的绝对路径改为相对路径，将独立 ONNX 导出函数的默认目录改为 ./onnx_output/，并隐去测试服务器地址。推理入口和权重未变。仅使用 /dev/davinci0，编译和验收与其他分支共用锁。

```bash
cd /workspace/voice/phase2/v1207r35
sha256sum -c SHA256SUMS
flock ../../lock bash build.sh
flock ../../lock python prepare.py run128 --checkpoint voice_static_seed42.pt --users 128 --frames 3
flock ../../lock env EDGE=8 CHECK_FRAMES=3 LATENCY_CSV=run128.csv ./membench run128 128 56 2 8 0 1000 5 ./mega.so
python summarize.py results
```

prepare.py 需要新目录。改用 EDGE=0 后可将路数换成 88，使用微批 16、流数 2，或将微批改为总路数、流数改为 1。后续参数依次为计算核数、每流临时区字节数（0 自动）、正式轮次、预热轮次、动态库。每个微批仅启动一次内核。返回值 2 表示精度不通过，3 表示超时。使用 DUMP_RESULTS=1 时可用 python audit.py run128 3 独立复核。

计时从各路已到达的输入拷入锁页内存开始，包含 H2D、推理、D2H、同步和输出按用户分发。输入为四组两帧 STFT 与声纹。模型加载、初始状态上传及验收用的额外状态读回和对照不计时。每轮在设备上交换状态缓冲区。前三轮是不同输入的 PyTorch 对照，正式压测复用最后一轮输入，状态继续演进，每轮检查主输出有限性。首次和后续对照轮时间单列，汇总 CSV 为预热后的统计。另有两路连续 64 次不同输入的精度记录。


## 实测

详见 summary.csv、accuracy.csv 和 ITERATION35.md。运行 python verify7.py 检查每步精度和超时统计。96、104 和 112 路取自 128 路输入的前若干路。使用 1207 权重格式，驱动新增布局校验。experiments 中保存本轮筛选记录与部分开发脚本，脚本以服务器 phase2 为工作目录，复现推理无需运行。

## 静态调度

内核以固定表中的每个地址和算子参数生成调用。更换权重后若去重改变了权重偏移，需要重新生成调度并编译。实际执行前驱动检查动态库导出的 accepts_plan，要求文件长度以及全部 2232 个表头和指令字段逐个相等。该检查不检验权重数值。guard.log 记录正确表、缩短长度、修改第 24 个整数的检查结果，预期依次为 1、0、0。复核方法为 python check_plan.py run128/w.bin。请使用同包驱动，旧版没有该检查。

## 实现细节

- FP16 Cube 输入、FP32 累加，FP32 循环状态，设备端 h 和 c 采用 NZ 分块布局，初始化和读回时转换。频域卷积保留 21→23→21 的 UB 跳连，三组 132 行频域窗口复用，分块门偏置预置到 L0C，成对的 BandSplit 共用一次矩阵乘。
- 直接从各个 48 通道输入组收集到 L1，避免拼接后写回 GM 再读。打包器检查静态图的分组、偏移和尺寸。调整 LSTM 和动态矩阵乘的跨流水同步，使用行标准差的 FP32 除法结果。
- 门参数预乘 -1 或 -2。采用恒等式 tanh(g)·sigmoid(i) = (1−exp(−2g))/((1+exp(−2g))·(1+exp(−i)))，本版对 LSTM 指数、输出 tanh 和两类倒数采用近似计算，具体公式见 ITERATION35.md。浮点重排会改变舍入。在极端负输入下存在指数及分母乘积溢出风险，其他权重或输入需重新验证。
- 本版使用 affine.py 将归一化的缩放和偏置折入后续矩阵，同时处理频率卷积两端补零处的偏置修正。折叠基于 FP16 打包后的矩阵，存在额外舍入。不同权重需重新对齐。

本次打包的实验目录为 gate35。运行 python slice10.py run128 run96 96 可生成对照子集。独立验收的完整日志与逐轮样本均在 results。

EDGE=8 时将首尾微批分成各 8 路，中间按设定的微批上限划分。128 路运行 EDGE=8 CHECK_FRAMES=3 LATENCY_CSV=edges.csv ./membench run128 128 56 2 8 0 1000 5 ./mega.so，分成 8、56、56、8。96 路默认使用微批 24。默认 EDGE=0。
