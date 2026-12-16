"""
这个文件是用来处理BandSplitSharing 方案的ONNX；然后两帧的结果都是用来 F-convFFN 部分两帧一起处理 只有LSTM部分是单独处理
257 频点和256频点相差很大
这里我们用CFB模块  取代了最后的SpatialLayer  训练会好一点
"""

import torch
from typing import Callable, Iterable, List, Optional, Tuple, Union

_TENSOR_REPR = torch.Tensor.__repr__

def _dim_repr(self):
    dtype_str = str(self.dtype).replace("torch.", "")
    return f"{tuple(self.shape)}"

torch.Tensor.__repr__ = _dim_repr
torch.Tensor.__str__ = _dim_repr
import numpy as np

from typing_extensions import Final
from torch import Tensor

NUM_FREQ_DOWN = 128
HID_DIM = 48

# ============ 自定义算子 LSTMCell3Fusion 接入开关 ============
# True  : LSTMCell3 前向走 custom_plugin.LSTMCell3FusionFunction，
#         ONNX 导出为 Custom/LSTMCell3Fusion 节点（vendors 已安装
#         ./lstm_cell3_fusion_aarch64.run）。
# False : 走原有 torch.mm/sigmoid/tanh 分支（原样保留）。
# 权重参数名与形状两个分支完全一致，可直接复用同一份 checkpoint。
USE_LSTMCELL3_FUSION_OP = True

# fast-exp 开关（仅 USE_LSTMCELL3_FUSION_OP=True 时生效，随 high_precision
# 属性传入 Custom/LSTMCell3Fusion 节点；参考 Stage2Custom.fast_exp_map）：
#   True  -> high_precision=0：kernel 内 sigmoid/tanh 用 Schraudolph fast-exp
#            位技巧，省硬件 Exp 指令（直调实测 -h 0 约 -52us/次）
#   False -> high_precision=1：kernel 内走硬件 Exp 精确路径
# 注意：torch 侧 LSTMCell3FusionFunction.forward 始终是精确参考实现，
# 与该开关无关；开关只影响导出后 NPU 上 kernel 的执行路径。
# ⚠️ 已知限制：MindSpore ACLOP 路径不透传 prim attr，GE 侧恒用算子
# 注册默认值 high_precision=1 —— ONNX->MindIR 转换路径同样受此约束，
# fast-exp 生效与否以目标部署框架的属性透传行为为准。
LSTMCELL3_FAST_EXP = False

# ============ 自定义算子 LayerNormVosa 接入开关 ============
# True  : 归一化宽度 ∈ {48, 256, 12288} 的 LayerNorm 前向走
#         custom_plugin.LayerNormVosaFunction，ONNX 导出为
#         Custom/LayerNormVosa 节点（vendors 已安装
#         ./layer_norm_vosa_aarch64.run）。
# False : 走原有 ReduceMean/Sub/.../Mul/Add 分支（原样保留）。
# 覆盖位置（宽度来源）：
#   LayerNormBC2 / LayerNormBC22 : C = HID_DIM = 48
#   LayerNormBC (norm_mhsa/tconvffn): [B*F, H*T] 的 dim=1（T=1 时 = 48）
#   LayerNorm_Last : 最后一维 f（CFBOPT4 f_LN: f=256）
#   LayerNorm_BCTF -> LayerNorm_Last(c*f)：CFBOPT4 c=48, f=256 -> 12288
# 其余宽度不匹配的调用点自动回退参考实现（算子只支持 48/256/12288）。
# epsilon 两分支均为 1e-5（算子 OPTIONAL attr 默认值一致）。
USE_LAYERNORM_VOSA_OP = False

if USE_LSTMCELL3_FUSION_OP:
    from custom_plugin import LSTMCell3FusionFunction

import math
import torch.nn as nn


if USE_LAYERNORM_VOSA_OP:
    from custom_plugin import LayerNormVosaFunction


def _ln_vosa_or_ref(x2d, weight, bias):
    """2D LayerNorm 分发器：宽度受支持时走 Custom/LayerNormVosa。

    x2d: [rows, W]；weight/bias: [1, W] 参数（op 契约要求 [W]，故 reshape）。
    宽度不在 {48, 256, 12288} 时回退参考实现（含 3D+ 广播场景不可达：
    调用方均已 reshape 到 2D）。数学与原路径逐位等价（fp32 累加 + eps 1e-5）。
    """
    W = x2d.shape[1]
    # wide(12288) 污染已定案为 converter kernel cache 陈旧（12-09 修复收口，
    # 清缓存重转后 30 轮验收全 PASS），wide 路径无缺陷，恢复纳入 Custom。
    if W in (48, 256, 12288):
        # apply 返回 (y, mean, rstd)；mean/rstd 为 op 契约的 REQUIRED 输出，
        # torch 侧是 dummy，这里只取 y。
        return LayerNormVosaFunction.apply(x2d, weight.reshape(-1),
                                           bias.reshape(-1))[0]
    mean = torch.mean(x2d, dim=1, keepdim=True)
    z = x2d - mean
    var = torch.mean(z ** 2, dim=1, keepdim=True) + 1e-5
    out = z / torch.sqrt(var)
    return out * weight + bias


class PReLU_Safe(nn.Module):
    """等价于 nn.PReLU，但拆分为基础算子以兼容 MindSpore FP16 ONNX 转换。

    标准 nn.PReLU -> ONNX PRelu 节点 -> MindSpore converter 无法解析 float16 slope (memcpy_s)
    PReLU_Safe   -> ONNX Greater + Mul + Where -> 基础算子，FP16 完全兼容

    数学等价: PRelu(x, w) = where(x > 0, x, x * w)
    """

    def __init__(self, num_parameters=1, init=0.25):
        super().__init__()
        self.num_parameters = num_parameters
        self.weight = nn.Parameter(torch.empty(num_parameters).fill_(init))

    def forward(self, x):
        shape = [1] * x.ndim
        shape[1] = -1
        w = self.weight.view(*shape)
        y = x * w
        mask = (x > 0).to(x.dtype)
        return y + (x - y) * mask  # 等价于 mask*x + (1-mask)*y

# ========== FROM FILE: gen_onnx_spnet_mask_120ms_20160324.py ==========


class LSTMCell3(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(LSTMCell3, self).__init__()
        """
        self.input_gate = nn.Sequential(
            # (batch_size, hidden_size)
            nn.Linear(input_size + hidden_size, hidden_size),
            # (batch_size, input_size+hidden_size)
            nn.Sigmoid()
        )

        self.forget_gate = nn.Sequential(
            # (batch_size, hidden_size)
            nn.Linear(input_size + hidden_size, hidden_size),
            # (batch_size, input_size+hidden_size)
            nn.Sigmoid()
        )

        self.output_gate = nn.Sequential(
            # (batch_size, hidden_size)
            nn.Linear(input_size + hidden_size, hidden_size),
            # (batch_size, input_size+hidden_size)
            nn.Sigmoid()
        )

        self.c_hat = nn.Sequential(
            # (batch_size, hidden_size)
            nn.Linear(input_size + hidden_size, hidden_size),
            # (batch_size, input_size+hidden_size)
            nn.Tanh()
        )
        """
        self.hidden_size = hidden_size


        self.all_gate_weight = nn.Parameter(torch.empty((input_size + hidden_size,hidden_size*4, )))
        self.all_gate_bias = nn.Parameter(torch.empty(hidden_size*4))

        self.out_weight = nn.Parameter(torch.empty((hidden_size,input_size )))
        self.out_bias = nn.Parameter(torch.empty(input_size))

    def forward(self, x_t, h_t_1, c_t_1):

        if USE_LSTMCELL3_FUSION_OP:
            # 自定义算子分支：导出为 Custom/LSTMCell3Fusion（310P vendors 单 kernel 融合）。
            # forward() 为参考数学实现（torch 侧可验证数值），symbolic() 走 Custom 节点。
            # LSTMCELL3_FAST_EXP 开关控制算子内 Exp 实现（参考 Stage2Custom.fast_exp_map）：
            #   True  -> high_precision=0，Schraudolph 位技巧 fast-exp（快 ~30%）
            #   False -> high_precision=1，硬件 Exp 精确路径
            #
            # 权重排布：算子契约要求 host 预排布的 NZ 权重（i/f/o 取负、g ×2、
            # bias 折入第 144 行、pad 到 160；w_out 纯 NZ；b_gate 为 ones 分形）。
            # 这里在每次 forward 时从逻辑权重现排（权重是 Parameter，导出时会
            # 被 constant-fold 成常量；训练场景下每次前向重排也保持正确）。
            from custom_plugin import prepack_lstm_weights
            w_gate_nz, b_gate_ones, w_out_nz = prepack_lstm_weights(
                self.all_gate_weight, self.all_gate_bias, self.out_weight)
            return LSTMCell3FusionFunction.apply(
                x_t, h_t_1, c_t_1,
                w_gate_nz, b_gate_ones, w_out_nz, self.out_bias,
                0 if LSTMCELL3_FAST_EXP else 1,
            )

        xh = torch.cat((x_t, h_t_1), dim=1)
        gate_out = torch.mm(xh,self.all_gate_weight) + self.all_gate_bias
        i_t,f_t,c_hat,o_t = torch.split(gate_out,self.hidden_size,dim=1)
        i_t = torch.sigmoid(i_t)
        f_t = torch.sigmoid(f_t)
        o_t = torch.sigmoid(o_t)
        c_hat = torch.tanh(c_hat)

        c_t = f_t * c_t_1 + i_t * c_hat
        h_t = o_t * torch.tanh(c_t)

        out = torch.mm(h_t,self.out_weight) + self.out_bias
        return out, h_t, c_t



class LSTMCell3_Conv_T2(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        # 使用 Conv2d(1x1) 替代 Conv1d，天然支持 [B, C, T, F]
        self.all_gate = nn.Conv2d(
            in_channels=input_size + hidden_size,
            out_channels=4 * hidden_size,
            kernel_size=(1, 1),
            bias=True,
        )
        # 激活函数实例化（保持与原始代码一致）
        self.hard_sigmoid = nn.Sigmoid()
        self.hard_tanh = nn.Tanh()

    def forward(self, x_t, h1, c1):
        # Args:
        #    x_t: [B, input_size, T=2, F]
        #    hc_t_1: (h, c), each [B, hidden_size, 1, F]
        # Returns:
        #    y_t: [B, hidden_size, 2, F]
        #    h_t: [B, hidden_size, 1, F]  # 最后一步状态
        #    c_t: [B, hidden_size, 1, F]

        B, _, T, F = x_t.shape
        assert T == 2, "Only T=2 is supported"
        h_prev, c_prev = h1, c1  # [B, H, 1, F]

        # --- Step 0 ---
        x0 = x_t[:, :, 0:1, :]  # [B, Cin, 1, F]
        xh0 = torch.cat([x0, h_prev], dim=1)  # [B, Cin+H, 1, F]
        gate0 = self.all_gate(xh0)  # [B, 4*H, 1, F]
        i0, f0, g0, o0 = torch.split(gate0, self.hidden_size, dim=1)

        i0 = self.hard_sigmoid(i0)
        f0 = self.hard_sigmoid(f0)
        o0 = self.hard_sigmoid(o0)
        g0 = self.hard_tanh(g0)

        c0 = f0 * c_prev + i0 * g0
        h0 = o0 * self.hard_tanh(c0)

        # --- Step 1 ---
        x1 = x_t[:, :, 1:2, :]  # [B, Cin, 1, F]
        xh1 = torch.cat([x1, h0], dim=1)  # [B, Cin+H, 1, F]
        gate1 = self.all_gate(xh1)  # [B, 4*H, 1, F]
        i1, f1, g1, o1 = torch.split(gate1, self.hidden_size, dim=1)

        i1 = self.hard_sigmoid(i1)
        f1 = self.hard_sigmoid(f1)
        o1 = self.hard_sigmoid(o1)
        g1 = self.hard_tanh(g1)

        c1 = f1 * c0 + i1 * g1
        h1 = o1 * self.hard_tanh(c1)

        # 合并输出
        y_t = torch.cat([h0, h1], dim=2)  # [B, H, 2, F]

        return y_t, h1, c1


from net.SpatialNet.norm import *
from net.SpatialNet.non_linear import *
from net.SpatialNet.linear_group import LinearGroup
from torch import Tensor
from torch.nn import MultiheadAttention

class LayerNormBC(nn.Module):

    def __init__(self, dim) -> None:
        """
        Arg s:
            seq_last (bool): whether the sequence dim is the last dim
        """
        super().__init__()
        self.weight = nn.Parameter(torch.randn(1,dim), requires_grad=True)
        self.bias = nn.Parameter(torch.randn(1,dim), requires_grad=True)

    def forward(self, input: Tensor) -> Tensor:

        if USE_LAYERNORM_VOSA_OP and input.dim() == 2:
            # 调用点输入恒为 2D [B*F, H*T]，dim=1 即最后一维（宽度 48）。
            # 直接分发到 Custom/LayerNormVosa（宽度不受支持时内部回退）。
            return _ln_vosa_or_ref(input, self.weight, self.bias)

        mean = torch.mean(input,dim=1,keepdim=True)
        z = (input-mean)
        var = torch.mean(z**2,dim=1,keepdim=True) + 1e-5

        out = z  / torch.sqrt(var)

        out = out * self.weight + self.bias

        return out

# 修改^V^
class LayerNormBC2(nn.Module):
    def __init__(self, dim) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(1, dim), requires_grad=True)
        self.bias = nn.Parameter(torch.randn(1, dim), requires_grad=True)

    def forward(self, input: Tensor) -> Tensor:
        # 输入形状：[B, C, 1, F]  (C = HID_DIM, F = NUM_FREQ_DOWN)
        # 输入形状：[B, C, 1, F]  (C = HID_DIM, F = NUM_FREQ_DOWN)
        B, C, T, F = input.shape
        # 将 T=1 和 F 合并，C 作为特征维
        x = input.permute(0, 2, 3, 1)          # [B, T, F, C]
        x = x.reshape(B * T * F, C)             # [B, T*F, C]

        out = _ln_vosa_or_ref(x, self.weight, self.bias) if USE_LAYERNORM_VOSA_OP else None
        if out is None:
            mean = x.mean(dim=1, keepdim=True)
            z = x - mean
            var = torch.mean(z**2, dim=1, keepdim=True) + 1e-5
            out = z / torch.sqrt(var)
            out = out * self.weight + self.bias

        out = out.reshape(B, T, F, C)          # [B, T, F, C]
        out = out.permute(0, 3, 1, 2)          # [B, C, T, F]
        return out

# ^V^
class LayerNormBC22(nn.Module):
    def __init__(self, dim) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(1, dim), requires_grad=True)
        self.bias = nn.Parameter(torch.randn(1, dim), requires_grad=True)

    def forward(self, input: Tensor) -> Tensor:
        # print(f"input = {input[0,:,:,:]} , input shape = {input.shape}")
        # 输入形状：[B, C, T, F]，其中 C = HID_DIM, T = 2, F = NUM_FREQ_DOWN
        B, C, T, F = input.shape
        # 将 T 和 F 合并为序列长度，C 作为特征维度
        x = input.permute(0, 2, 3, 1)          # [B, T, F, C]
        x = x.reshape(B * T * F, C)             # [B, T*F, C]

        out = _ln_vosa_or_ref(x, self.weight, self.bias) if USE_LAYERNORM_VOSA_OP else None
        if out is None:
            # 在特征维（dim=2）上计算均值和方差
            mean = x.mean(dim=1, keepdim=True)               # [B, T*F, 1]
            z = x - mean
            var = torch.mean(z**2, dim=1, keepdim=True) + 1e-5  # [B, T*F, 1]
            out = z / torch.sqrt(var)               # [B, T*F, C]

            # 应用可学习的缩放和偏置（广播）
            out = out * self.weight + self.bias              # (1, C) 广播到 [B, T*F, C]

        # 恢复原始形状
        out = out.reshape(B, T, F, C)                    # [B, T, F, C]
        out = out.permute(0, 3, 1, 2)                    # [B, C, T, F]
        return out

class LayerNormBC2222(nn.Module):

    def __init__(self, dim) -> None:
        """
        Arg s:
            seq_last (bool): whether the sequence dim is the last dim
        """
        super().__init__()
        self.weight = nn.Parameter(torch.randn(1, dim), requires_grad=True)
        self.bias = nn.Parameter(torch.randn(1, dim), requires_grad=True)

    def forward(self, input: Tensor) -> Tensor:

        input = input.reshape(HID_DIM,2*256)
        input = input.permute(1,0)

        mean = torch.mean(input, dim=1, keepdim=True)
        z = (input - mean)
        var = torch.mean(z ** 2, dim=1, keepdim=True) + 1e-5
        # var = torch.var(input, dim=1, keepdim=True,unbiased=False) + 1e-5

        out = z / torch.sqrt(var)

        out = out * self.weight + self.bias

        out = out.permute(1,0)

        out = out.reshape(1,HID_DIM,2,256)

        return out

class Conv1d2(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 is_causal=False,
                 **kwargs):
        super().__init__()

        self.is_causal = is_causal
        self.conv = nn.Conv2d(in_channels=in_channels,
                              out_channels=out_channels,
                              kernel_size=(kernel_size,1),
                              **kwargs)

    def forward(self, x):


        x = self.conv(x)

        return x

class Conv2d(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 groups,
                 padding,
                 padding_mode):
        super().__init__()

        self.conv = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size,
                              groups=groups,
                              padding=padding, padding_mode=padding_mode)


    def forward(self, x):
        x = self.conv(x)

        return x
import math

class LinearGroup2(nn.Module):

    def __init__(self, in_features: int, out_features: int, num_groups: int, bias: bool = True) -> None:
        super(LinearGroup2, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_groups = num_groups
        self.weight = Parameter(torch.empty((num_groups, out_features, in_features)))
        if bias:
            self.bias = Parameter(torch.empty(num_groups, out_features,1))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # same as linear
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            init.uniform_(self.bias, -bound, bound)
# AI修改优化 ^V^
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, G, 1, F)  其中 G = 8, F = self.in_features
        weight_t = self.weight.permute(0, 2, 1)  # (G, F, O)
        out = torch.matmul(x, weight_t)  # (B, G, 1, O)

        if self.bias is not None:
            # bias 形状应为 (G, O)，扩展为 (1, G, 1, O) 用于广播
            out = out + self.bias.permute(0,2,1).unsqueeze(0)

        return out

    def extra_repr(self) -> str:
        return f"{self.in_features}, {self.out_features}, num_groups={self.num_groups}, bias={True if self.bias is not None else False}"

# # AI修改优化 ^V^
class LinearGroup22(nn.Module):
    def __init__(self, in_features: int, out_features: int, num_groups: int, bias: bool = True) -> None:
        super(LinearGroup22, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_groups = num_groups
        self.weight = Parameter(torch.empty((num_groups, out_features, in_features)))
        if bias:
            self.bias = Parameter(torch.empty(num_groups, 1, out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, G, 1, F)  其中 G = 8, F = self.in_features
        weight_t = self.weight.permute(0, 2, 1)  # (G, F, O)
        out = torch.matmul(x, weight_t)  # (B, G, 1, O)

        if self.bias is not None:
            # bias 形状应为 (G, O)，扩展为 (1, G, 1, O) 用于广播
            out = out + self.bias.unsqueeze(0)

        return out

class SpatialNetLayer(nn.Module):

    def __init__(
            self,
            dim_hidden: int,
            dim_ffn: int,
            dim_squeeze: int,
            num_freqs: int,
            num_heads: int,
            dropout: Tuple[float, float, float] = (0, 0, 0),
            kernel_size: Tuple[int, int] = (5, 3),
            conv_groups: Tuple[int, int] = (8, 8),
            norms: List[str] = ("LN", "LN", "GN", "LN", "LN", "LN"),
            padding: str = 'zeros',
            full: nn.Module = None,
            is_causal: bool = False
    ) -> None:
        super().__init__()
        f_conv_groups = conv_groups[0]
        t_conv_groups = conv_groups[1]
        f_kernel_size = kernel_size[0]
        t_kernel_size = kernel_size[1]


        #  input   1,96,1,128
        # cross-band block
        # frequency-convolutional module
        self.fconv1 = nn.ModuleList([
            LayerNormBC2(dim_hidden),

            Conv2d(in_channels=dim_hidden, out_channels=dim_hidden, kernel_size=(1,f_kernel_size),
                   groups=f_conv_groups,
                   padding=(0,f_kernel_size // 2), padding_mode=padding),
            PReLU_Safe(dim_hidden),


        ])
        # full-band linear module
        # self.norm_full = new_norm(norms[5], dim_hidden, seq_last=False, group_size=None, num_groups=f_conv_groups)
        self.norm_full = LayerNormBC2(dim_hidden)
        self.full_share = False if full == None else True
        self.squeeze = nn.Sequential(nn.Conv2d(in_channels=dim_hidden, out_channels=dim_squeeze, kernel_size=1),
                                     nn.SiLU())
        self.dropout_full = nn.Dropout2d(dropout[2]) if dropout[2] > 0 else None
        self.full = LinearGroup2(num_freqs, num_freqs, num_groups=dim_squeeze) if full == None else full  # should modi
        self.unsqueeze = nn.Sequential(nn.Conv2d(in_channels=dim_squeeze, out_channels=dim_hidden, kernel_size=1),
                                       nn.SiLU())
        # frequency-convolutional module
        self.fconv2 = nn.ModuleList([
            # new_norm(norms[4], dim_hidden, seq_last=True, group_size=None, num_groups=f_conv_groups),
            LayerNormBC2(dim_hidden),

            Conv2d(in_channels=dim_hidden, out_channels=dim_hidden, kernel_size=(1,f_kernel_size),
                   groups=f_conv_groups,
                   padding=(0,f_kernel_size // 2), padding_mode=padding),
            PReLU_Safe(dim_hidden),

        ])

        # narrow-band block
        # MHSA module
        # self.norm_mhsa = new_norm(norms[0], dim_hidden, seq_last=False, group_size=None, num_groups=t_conv_groups)
        self.norm_mhsa = LayerNormBC(dim_hidden)

        # self.mhsa = MultiheadAttention(embed_dim=dim_hidden, num_heads=num_heads, batch_first=True)
        self.mhsa = LSTMCell3(input_size=dim_hidden,hidden_size=dim_hidden*2)
        self.dropout_mhsa = nn.Dropout(dropout[0])
        # T-ConvFFN module
        # self.norm_tconvffn  = new_norm(norms[1], dim_hidden, seq_last=True, group_size=None, num_groups=t_conv_groups)
        self.norm_tconvffn  =    LayerNormBC(dim_hidden)
        self.tconvffn  = LSTMCell3(input_size=dim_hidden,hidden_size=dim_hidden*2)
    # ^V^
    def forward(self, x: Tensor, conv_state, ssm_state, conv_state1, ssm_state1,
                att_mask: Optional[Tensor] = None):
        """
        向量化版本（默认），支持任意 batch size。
        debug=True 时运行循环版并对比，打印余弦相似度。
        """
        # ---------- 公共前处理（与原来一致） ----------
        x = x + self._fconv(self.fconv1, x)
        x = x + self._full(x)
        x = x + self._fconv(self.fconv2, x)

        # ---------- 向量化前向（默认） ----------
        B, H, T, F = x.shape
        seq_len = H * T

        x_flat = x.permute(0, 3, 1, 2).reshape(B * F, seq_len)


        def expand_state(states):

            return states.reshape(B * F, -1)

        cs_exp = expand_state(conv_state)
        ss_exp = expand_state(ssm_state)
        cs1_exp = expand_state(conv_state1)
        ss1_exp = expand_state(ssm_state1)


        xt, cs_next, ss_next = self._tsa(x_flat, cs_exp, ss_exp)
        xt, cs1_next, ss1_next = self._tconvffn(xt, cs1_exp, ss1_exp)

        out_vec = xt.reshape(B, F, seq_len).permute(0, 2, 1)
        out_vec = out_vec.reshape(B, H, T, F)


        def contract_state(states):
            return states.reshape(B, F, -1)

        conv_state_next = contract_state(cs_next)
        ssm_state_next = contract_state(ss_next)
        conv_state1_next = contract_state(cs1_next)
        ssm_state1_next = contract_state(ss1_next)

        # 非调试模式直接返回
        return out_vec, conv_state_next, ssm_state_next, conv_state1_next, ssm_state1_next

    def _tsa(self, x: Tensor,conv_state,ssm_state) -> Tuple[Tensor, Tensor]:


        # B*F,H
        x1 = x

        x = self.norm_mhsa(x)


        x, conv_state_next, ssm_state_next = self.mhsa(x, conv_state, ssm_state)

        x = x + x1


        return self.dropout_mhsa(x), conv_state_next, ssm_state_next

    def _tconvffn(self, x: Tensor,conv_state, ssm_state) -> Tensor:
        # B*F,H
        x1 = x
        x = self.norm_tconvffn(x)



        x, conv_state_next, ssm_state_next = self.tconvffn(x, conv_state, ssm_state)

        x = x + x1


        return x, conv_state_next, ssm_state_next

    def _fconv(self, ml: nn.ModuleList, x: Tensor) -> Tensor:

        for m in ml:
            x = m(x)

        return x

    def _full(self, x: Tensor) -> Tensor:
        # B H T F

        x = self.norm_full(x)

        x = self.squeeze(x)


        x = self.full(x)
        x = self.unsqueeze(x)

        return x

    def extra_repr(self) -> str:
        return f"full_share={self.full_share}"

class SpatialNetLayer22222(nn.Module):

    def __init__(
            self,
            dim_hidden: int,
            dim_ffn: int,
            dim_squeeze: int,
            num_freqs: int,
            num_heads: int,
            dropout: Tuple[float, float, float] = (0, 0, 0),
            kernel_size: Tuple[int, int] = (5, 3),
            conv_groups: Tuple[int, int] = (8, 8),
            norms: List[str] = ("LN", "LN", "GN", "LN", "LN", "LN"),
            padding: str = 'zeros',
            full: nn.Module = None,
            is_causal: bool = False
    ) -> None:
        super().__init__()
        f_conv_groups = conv_groups[0]
        t_conv_groups = conv_groups[1]
        f_kernel_size = kernel_size[0]
        t_kernel_size = kernel_size[1]


        #  input   1,96,2,128
        # cross-band block
        # frequency-convolutional module
        self.fconv1 = nn.ModuleList([
            # new_norm(norms[3], dim_hidden, seq_last=True, group_size=None, num_groups=f_conv_groups),
            LayerNormBC22(dim_hidden),

            Conv2d(in_channels=dim_hidden, out_channels=dim_hidden, kernel_size=(1,f_kernel_size),
                   groups=f_conv_groups,
                   padding=(0,f_kernel_size // 2), padding_mode=padding),
            PReLU_Safe(dim_hidden),


        ])
        # full-band linear module
        # self.norm_full = new_norm(norms[5], dim_hidden, seq_last=False, group_size=None, num_groups=f_conv_groups)
        self.norm_full = LayerNormBC22(dim_hidden)
        self.full_share = False if full == None else True
        self.squeeze = nn.Sequential(nn.Conv2d(in_channels=dim_hidden, out_channels=dim_squeeze, kernel_size=1),
                                     nn.SiLU())
        self.dropout_full = nn.Dropout2d(dropout[2]) if dropout[2] > 0 else None
        self.full = LinearGroup22(num_freqs, num_freqs, num_groups=dim_squeeze) if full == None else full  # should modi
        self.unsqueeze = nn.Sequential(nn.Conv2d(in_channels=dim_squeeze, out_channels=dim_hidden, kernel_size=1),
                                       nn.SiLU())
        # frequency-convolutional module
        self.fconv2 = nn.ModuleList([
            # new_norm(norms[4], dim_hidden, seq_last=True, group_size=None, num_groups=f_conv_groups),
            LayerNormBC22(dim_hidden),

            Conv2d(in_channels=dim_hidden, out_channels=dim_hidden, kernel_size=(1,f_kernel_size),
                   groups=f_conv_groups,
                   padding=(0,f_kernel_size // 2), padding_mode=padding),
            PReLU_Safe(dim_hidden),

        ])

        # narrow-band block
        # MHSA module
        # self.norm_mhsa = new_norm(norms[0], dim_hidden, seq_last=False, group_size=None, num_groups=t_conv_groups)
        self.norm_mhsa = LayerNormBC(dim_hidden)

        # self.mhsa = MultiheadAttention(embed_dim=dim_hidden, num_heads=num_heads, batch_first=True)
        self.mhsa = LSTMCell3(input_size=dim_hidden,hidden_size=dim_hidden*2)
        self.dropout_mhsa = nn.Dropout(dropout[0])
        # T-ConvFFN module
        # self.norm_tconvffn  = new_norm(norms[1], dim_hidden, seq_last=True, group_size=None, num_groups=t_conv_groups)
        self.norm_tconvffn  =    LayerNormBC(dim_hidden)
        self.tconvffn  = LSTMCell3(input_size=dim_hidden,hidden_size=dim_hidden*2)

    def forward(self, x: Tensor, conv_state, ssm_state, conv_state1, ssm_state1,
                att_mask: Optional[Tensor] = None):
        """
        向量化版本（默认），支持任意 batch size。
        debug=True 时运行循环版并对比，打印余弦相似度。
        """
        # ---------- 公共前处理（与原来一致） ----------
        x = x + self._fconv(self.fconv1, x)
        x = x + self._full(x)
        x = x + self._fconv(self.fconv2, x)

        # ---------- 向量化前向（默认） ----------
        B, H, T, F = x.shape  # [B, H, T, F] = [4, 48, 2, 128]

        # 原循环: x[b,:,:,:] -> reshape(F, T*H) -> permute(1,0) -> reshape(T, H, F)
        # 向量化: 将 x 重塑为 [B*F, H, T]，然后拆分为 x1, x2 (各 [B*F, H])
        x_reshaped = x.permute(0, 3, 1, 2)

        x_reshaped = x_reshaped.reshape(B * F, H, T)
        x1 = x_reshaped[:, :, 0]
        x2 = x_reshaped[:, :, 1]

        # 状态扩展：从 [B, F, hidden] -> [B*F, hidden]
        def expand_state(states):
            return states.reshape(B * F, -1)

        cs_exp = expand_state(conv_state)
        ss_exp = expand_state(ssm_state)
        cs1_exp = expand_state(conv_state1)
        ss1_exp = expand_state(ssm_state1)

        # ---------- 第一次 TSA ----------
        x11, cs_next, ss_next = self._tsa(x1, cs_exp, ss_exp)
        # ---------- 第二次 TSA（使用更新后的状态） ----------
        x22, cs_next2, ss_next2 = self._tsa(x2, cs_next, ss_next)

        # ---------- 第一次 T-ConvFFN ----------
        x11, cs1_next, ss1_next = self._tconvffn(x11, cs1_exp, ss1_exp)
        # ---------- 第二次 T-ConvFFN（使用更新后的状态） ----------
        x22, cs1_next2, ss1_next2 = self._tconvffn(x22, cs1_next, ss1_next)

        # 合并 x11 和 x22: [B*H, F] + [B*H, F] -> [B*H, 2*F]
        xf = torch.cat([x11, x22], dim=1)  # [B*H, 2*F]
        # 重塑为 [B, F, T, H]  （原循环: cat(dim=0) -> [2*H, F] -> permute(1,0) -> [F, 2*H] -> reshape(1, F, 2, H)）
        out_vec = xf.reshape(B, F, 2, H).permute(0, 3, 2, 1)  # [B, F, 2, H]

        # 状态收缩：从 [B*H, hidden] -> [B, H, hidden]
        def contract_state(states):
            return states.reshape(B, F, -1)

        conv_state_next = contract_state(cs_next2)
        ssm_state_next = contract_state(ss_next2)
        conv_state1_next = contract_state(cs1_next2)
        ssm_state1_next = contract_state(ss1_next2)


        return out_vec, conv_state_next, ssm_state_next, conv_state1_next, ssm_state1_next


    def _tsa(self, x: Tensor,conv_state,ssm_state) -> Tuple[Tensor, Tensor]:

        # x = torch.Size([128, 48]) B*F,H

        x1 = x


        x = self.norm_mhsa(x)


        x, conv_state_next, ssm_state_next = self.mhsa(x, conv_state, ssm_state)

        x = x + x1

        return self.dropout_mhsa(x), conv_state_next, ssm_state_next

    def _tconvffn(self, x: Tensor,conv_state, ssm_state) -> Tensor:
        x1 = x
        x = self.norm_tconvffn(x)



        x, conv_state_next, ssm_state_next = self.tconvffn(x, conv_state, ssm_state)

        x = x + x1




        return x, conv_state_next, ssm_state_next

    def _fconv(self, ml: nn.ModuleList, x: Tensor) -> Tensor:
        # B H ,T ,F
        cnt = 0
        for m in ml:
            x = m(x)

        return x

    def _full(self, x: Tensor) -> Tensor:

        x = self.norm_full(x)

        x = self.squeeze(x)


        x = self.full(x)
        x = self.unsqueeze(x)

        return x

    def extra_repr(self) -> str:
        return f"full_share={self.full_share}"

class TimeCompressionOnnx(nn.Module):
    """时间压缩模块. 注意: 本模块的输入输出均为因果的.
    输入:
        compress_in_dim: 压缩时输入维度
        compress_out_dim: 压缩时输出维度
        decompress_in_dim: 复原时输入维度
        decompress_out_dim: 复原时输出维度
        compress_rate: 压缩率
    """

    def __init__(self, compress_in_dim, compress_out_dim, compress_rate):
        super().__init__()
        self.compress_rate = compress_rate
        # 压缩和复原模块皆为1x1卷积，等价于线性映射
        self.compress = nn.Conv2d(compress_in_dim * self.compress_rate, compress_out_dim, 1,
                                  bias=False)  # 时间压缩时，compress_rate帧映射为1帧
        # self.decompress = nn.Conv2d(decompress_in_dim, decompress_out_dim, 1,
        #                             bias=False)  # 时间复原时，每帧先线性映射，再复制为compress_rate帧

    def forward(self, x):
        # 这里可以调整参数的顺序 从而将cat的维度前移
        # print(f"Timecompress x shape = {x.shape}")
        B = x.shape[0]
        x = x.reshape(B,HID_DIM*2,1,128)
        return self.compress(x)

class TimeDecompressionOnnx(nn.Module):
    """时间压缩模块. 注意: 本模块的输入输出均为因果的.
    输入:
        compress_in_dim: 压缩时输入维度
        compress_out_dim: 压缩时输出维度
        decompress_in_dim: 复原时输入维度
        decompress_out_dim: 复原时输出维度
        compress_rate: 压缩率
    """

    def __init__(self,  decompress_in_dim, decompress_out_dim, compress_rate):
        super().__init__()
        self.compress_rate = compress_rate
        # 压缩和复原模块皆为1x1卷积，等价于线性映射
        # self.compress = nn.Conv2d(compress_in_dim * self.compress_rate, compress_out_dim, 1,
        #                           bias=False)  # 时间压缩时，compress_rate帧映射为1帧
        self.decompress = nn.Conv2d(decompress_in_dim, decompress_out_dim, 1,
                                    bias=False)  # 时间复原时，每帧先线性映射，再复制为compress_rate帧

    def forward(self, x):

        B, C, T, F = x.shape
        x = self.decompress(x)
        x = torch.cat([x,x],dim=2)




        return x

class BandSplitSharing_delay120ms(nn.Module):
    def __init__(self, channels=128,in_dim = 2):
        super(BandSplitSharing_delay120ms, self).__init__()

        # 0 - 3K  1  3K - 5K  2
        self.band = [
            (1, 64),
            (2, 32),
            (3, 12),
            (4, 11),
            (5, 6),
            (6, 3),
        ]

        self.each_band = [  x[0]*x[1] for x  in self.band]




        for i in range(len(self.band)):
            #setattr(self, 'norm{}'.format(i + 1), nn.GroupNorm(1,int(self.band[i]*2)))
            setattr(self, 'fc{}'.format(i + 1), nn.Linear(int(self.band[i][0]*in_dim),channels))

    def forward(self, x):
        hz_band = 0
        # x b,c,t,f
        # x = x.transpose(1,2) # b t c f

        # print(f"concat time delay x.shape = {x.shape}")

        # 原本输入为x.shape = torch.Size([1, 8, 2, 256])

        x = x.permute(0, 2, 3, 1)  # -> [B, T, F, C]



        x_sub = torch.split(x,self.each_band,dim=2)

        for i in range(len(self.band)):
            x_band = x_sub[i]


            # print(x_band.shape)

            B,T,F,C = x_band.shape

            x_band = x_band.reshape(B,T,F//self.band[i][0],self.band[i][0]*C)

            # print(x_band.shape)
            out = getattr(self, 'fc{}'.format(i + 1))(x_band)
            # print(out.shape)
            # x_band = torch.reshape(x_band,[x_band.size(0),x_band.size(1),x_band.size(2)*x_band.size(3)]) # b t c*f
            # #out = getattr(self, 'norm{}'.format(i + 1))(x_band.transpose(1,2))
            # out = getattr(self, 'fc{}'.format(i + 1))(x_band)
            #
            if i == 0:
                z = out
            else:
                z = torch.cat((z,out),dim=2) # b t c f

        # print(z.shape)

        z = z.permute(0,1,3,2)

        return z

class BandMergeSharing(nn.Module):
    def __init__(self, channels=128,in_dim = 2):
        super(BandMergeSharing, self).__init__()

        # 0 - 3K  1  3K - 5K  2
        self.band = [
            (1, 64),
            (2, 32),
            (3, 12),
            (4, 11),
            (5, 6),
            (6, 3),
        ]

        self.each_band = [  x[0]*x[1] for x  in self.band]
        self.each_band2 = [  x[1] for x  in self.band]

        self.in_dim = in_dim




        for i in range(len(self.band)):
            #setattr(self, 'norm{}'.format(i + 1), nn.GroupNorm(1,int(self.band[i]*2)))
            setattr(self, 'fc1{}'.format(i + 1), nn.Linear(channels,2 * channels))
            setattr(self, 'act{}'.format(i + 1), nn.GELU())
            setattr(self, 'fc2{}'.format(i + 1), nn.Linear(2 * channels,in_dim*self.band[i][0]))

    def forward(self, x):

        # x torch.Size([1, 48, 2, 128])
        # print(f"BandMergeSharing x.shape = {x.shape}")
        # x = x.reshape(HID_DIM,256).permute(1,0).reshape(1,2,128,HID_DIM)
        x = x.permute(0, 2, 3, 1)  # -> [B, T, F, C]
        x_sub = torch.split(x,self.each_band2,dim=2)

        # x_sub = torch.split(x,self.each_band2,dim=-1)

        for i in range(len(self.band)):
            x_band = x_sub[i]  # b c t f

            B, T,F,C = x_band.shape
            # B, C, T, F = x_band.shape
            # x_band = x_band.permute(0,2,3,1) # b t f c

            out = getattr(self, 'fc1{}'.format(i + 1))(x_band)
            out = getattr(self, 'act{}'.format(i + 1))(out)
            out = getattr(self, 'fc2{}'.format(i + 1))(out)
            out = out.reshape(B,T,-1,self.in_dim)
            # print(x_band.shape)

            if i == 0:
                z = out
            else:
                z = torch.cat((z,out),dim=2) # b t c f

        z = z.permute(0,1,3,2)

        return z

class LayerNorm_Last(nn.Module):
    """替代 nn.LayerNorm(f)，手动实现以兼容 FP16 Ascend MindIR 转换。

    MindSpore Lite Converter 在 FP16 转换时会尝试将分解后的 LayerNorm
    算子模式（ReduceMean→Sub→...→Mul→Add）融合成原生 LayerNormalization 节点。
    如果 Mul/Add 操作在 N-D (N>2) 张量 + 广播的 weight/bias 上进行，
    融合过程可能错误 reshape weight/bias 导致形状不兼容。

    修复方案: 在归一化后将张量 reshape 到 2D [N, F]，在 2D 上做 Mul/Add，
    然后 reshape 回原始形状。这样 ONNX 图中 Mul/Add 前有 Reshape 节点阻断，
    MindSpore 不会将其误识别为 LayerNorm 的 gamma/beta 部分。

    数学等价: 对最后一维做归一化，与 nn.LayerNorm(f) 完全一致。
    """

    def __init__(self, f):
        super().__init__()
        self.eps = 1e-5
        self.f = f
        self.weight = nn.Parameter(torch.ones(1, f))
        self.bias = nn.Parameter(torch.zeros(1, f))

    def forward(self, x):
        # # x: [..., F], 对最后一维 F 归一化
        # mean = x.mean(dim=-1, keepdim=True)
        # var = x.var(dim=-1, keepdim=True, unbiased=False)
        # x_norm = (x - mean) / torch.sqrt(var + self.eps)
        # # 关键修复: reshape 到 2D 后应用 weight/bias，阻断 MindSpore
        # # converter 的 LayerNorm 模式匹配，避免错误融合导致的广播失败
        # orig_shape = x_norm.shape
        # x_flat = x_norm.reshape(-1, self.f)
        # out_flat = x_flat * self.weight + self.bias

        orig_shape = x.shape
        x_flat = x.reshape(-1, self.f)
        if USE_LAYERNORM_VOSA_OP:
            # 调用点宽度：CepsUnitHattn.f_LN f=256；LayerNorm_BCTF 内 c*f=12288，
            # 均受 Custom/LayerNormVosa 支持（不受支持时 _ln_vosa_or_ref 回退）。
            out_flat = _ln_vosa_or_ref(x_flat, self.weight, self.bias)
        else:
            mean = torch.mean(x_flat, dim=1, keepdim=True)
            z = (x_flat - mean)
            var = torch.mean(z**2, dim=1, keepdim=True) + 1e-5
            out_flat = z / torch.sqrt(var)
            out_flat = out_flat * self.weight + self.bias

        return out_flat.reshape(orig_shape)

class LayerNorm_BCTF(nn.Module):
    def __init__(self, c, f):
        super().__init__()
        self.LN = LayerNorm_Last(c * f)
        # self.w = nn.Parameter(torch.ones(1, c, f, 1))
        # self.b = nn.Parameter(torch.rand(1, c, f, 1) * 1e-4)

    def forward(self, x):
        b, c, t, f = list(x.shape)

        # print("All shape",b,c,t,f)
        # mean = x.mean([1, 2], keepdim=True)
        # mean = x.reshape(b, -1, t).mean([1]).reshape(b, 1, 1, t)
        # std = x.std([1, 2], keepdim=True)
        # std = x.reshape(b, -1, t).std([1]).reshape(b, 1, 1, t)
        # x = (x - mean) / (std + 1e-8) * self.w + self.b
        x = x.transpose(1, 2).reshape(b, t, -1)
        x = self.LN(x).reshape(b, t, c, f).transpose(1, 2)
        return x

class CepsUnitHattn(nn.Module):
    def __init__(self, ch, f, heads=1):
        super(CepsUnitHattn, self).__init__()
        self.ch = ch
        # self.conv = nn.Conv2d(in_channels=ch, out_channels=ch, kernel_size=(1, 3), stride=1,
        #                       padding=(0, 1), dilation=1, groups=1, bias=True)
        self.LN = LayerNorm_BCTF(ch, f=f)
        self.f_LN = LayerNorm_Last(f)
        self.k_conv = nn.Conv2d(ch, ch * heads, (1, 3), padding=(0, 1))
        self.v_conv = nn.Conv2d(ch, ch * heads, (1, 3), padding=(0, 1))
        self.h_conv = nn.Conv2d(ch * heads, ch * heads, (1, 3), padding=(0, 1))
        self.out_conv = nn.Conv2d(ch * heads, ch, (1, 1))
        self.conv_f = nn.Conv2d(in_channels=ch, out_channels=ch, kernel_size=(1, 3), stride=1,
                                padding=(0, 1), dilation=1, groups=1, bias=True)
        # self.conv_t_pad = nn.ConstantPad2d((2, 0, 0, 0), 0)
        self.conv_t = nn.Conv2d(in_channels=ch, out_channels=ch, kernel_size=(3, 1), stride=1,
                                padding=(0, 0), dilation=1, groups=1, bias=True)

        self.linear_Q1 = nn.Linear(f, f // 4, bias=False)
        # TODO: Input weight
        # self.linear_Q1 = nn.Parameter(torch.randn(1, ch, f, f // 4))
        self.split_conv = nn.Conv2d(ch * heads, ch * heads * 2, (1, 1))
        self.inter_conv = nn.Conv2d(ch * heads, ch * heads, (1, 1), groups=ch * heads)
        self.linear_Q2 = nn.Linear(f // 4, f, bias=False)
        # self.linear_Q2 = nn.Parameter(torch.randn(1, ch, f // 4, f))
        self.heads = heads
        self.f = f

    def forward(self, x0, state_tconv):
        K = self.k_conv(self.f_LN(x0*x0))

        # sig = self.linear_Q1(K)
        B, C, T, F = K.shape
        # 保持 batch 维度，reshape 为 [B*T*C, F]
        K_reshaped = K.reshape(B * T * C, F)
        sig = self.linear_Q1(K_reshaped)  # [B*T*C, F//4]
        sig = sig.reshape(B, C, T, -1)  # [B, C, T, F//4]

        # sig = K @ self.linear_Q1
        H = torch.softmax(sig, dim=-1)
        H = torch.nn.functional.gelu(self.split_conv(H))
        (H_left, H_right) = torch.split(H, self.ch, dim=1)
        H = H_left * self.inter_conv(H_right)
        # print("CFB",H.shape)
        H_reshape = H.reshape(B *T *C,-1)
        H = self.linear_Q2(H_reshape)
        H = H.reshape(B, C, T, F)
        # print("CFB",H.shape)
        # H = H @ self.linear_Q2
        V = self.v_conv(x0)
        hattn_out = V * self.h_conv(H)
        o = self.out_conv(hattn_out)

        states_tconv_out = nn.functional.leaky_relu(self.conv_f(self.LN(o)))

        # state_tconv = state_tconv.unsqueeze(0)
        # x = self.conv_t_pad(x)
        x = torch.cat([state_tconv, states_tconv_out], dim=2)
        x =  nn.functional.leaky_relu(self.conv_t(x))
        # x = F.leaky_relu(self.conv_t(self.conv_t_pad(x)))

        return x, states_tconv_out

class CFBOPT4(nn.Module):
    def __init__(self, in_channels=None, out_channels=None, freq_dim=257):
        super(CFBOPT4, self).__init__()
        self.conv_gate = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1))
        self.conv_input = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1))
        self.conv = nn.Conv2d(out_channels, out_channels, kernel_size=(1, 3), padding=(0, 1))

        self.ceps_unit = CepsUnitHattn(ch=out_channels, f=freq_dim)
        self.freq = freq_dim

        self.LN0 = LayerNorm_BCTF(in_channels, f=freq_dim)
        self.LN1 = LayerNorm_BCTF(out_channels, f=freq_dim)
        self.LN2 = LayerNorm_BCTF(out_channels, f=freq_dim)

    def forward(self, x, state_tconv):
        g = torch.sigmoid(self.conv_gate(self.LN0(x)))
        #print(f"[multi][CFBOPT4] after conv_gate, g mean: {g.mean().item():.6f}")

        x_input = self.conv_input(x)
        #print(f"[multi][CFBOPT4] after conv_input, x_input mean: {x_input.mean().item():.6f}")

        z1 = g * x_input
        z1 = self.LN1(z1)
        #print(f"[multi][CFBOPT4] after LN1, z1 mean: {z1.mean().item():.6f}")

        y = self.conv(z1)

        z2 = (1 - g) * x_input
        z2 = self.LN2(z2)
        #print(f"[multi][CFBOPT4] after LN2, z2 mean: {z2.mean().item():.6f}")

        o, state_tconv_out = self.ceps_unit(z2, state_tconv)
        #print(f"[multi][CFBOPT4] after ceps_unit, o mean: {o.mean().item():.6f}")

        y = y + o
        #print(f"[multi][CFBOPT4] final y mean: {y.mean().item():.6f}")

        return y, state_tconv_out

eps_norm = 1e-7
def df_features_8(
    spec_ori: Tensor,
    u_unit_norm: Optional[Tensor] = None,
    a: float = 0.99,
    eps_norm: float = 1e-8
) -> Tuple[Tensor, Optional[Tensor]]:
    """
    Args:
        spec_ori: [B, 8, T, F]，T 固定为 2（两帧）
        u_unit_norm: [B, 4, 1, F] 或 None，归一化状态的平滑值
        a: 平滑系数
        eps_norm: 防止除零的小常数
    Returns:
        spec_feat: 归一化后的复数谱 [B, 8, T, F]
        u_unit_norm: 更新后的归一化状态 [B, 4, 1, F]
    """
    # 提取实部和虚部（通道交替：实、虚、实、虚...）
    pri_real = spec_ori[:, 0:8:2, :, :]  # 明确从 0 到 8，步长 2
    pri_imag = spec_ori[:, 1:8:2, :, :]  # 明确从 1 到 8，步长 2

    # 幅度平方
    spec_amp = pri_real * pri_real + pri_imag * pri_imag  # [B, 4, T, F]

    # 默认返回原始谱（当未提供归一化状态时）
    spec_feat = spec_ori

    if u_unit_norm is not None:
        x_norm = torch.sqrt(spec_amp)  # [B, 4, T, F]

        # 分离两帧（T 必须为 2）
        x_norm0 = x_norm[:, :, 0:1, :]  # [B, 4, 1, F]
        x_norm1 = x_norm[:, :, 1:2, :]  # [B, 4, 1, F]

        # 指数移动平均更新
        u_unit_norm0 = a * u_unit_norm + (1 - a) * x_norm0
        u_unit_norm = a * u_unit_norm0 + (1 - a) * x_norm1  # 新状态

        # 拼接两帧 -> [B, 4, 2, F]
        u_unit_norm_2frame = torch.cat([u_unit_norm0, u_unit_norm], dim=2)

        # 每个麦克风的归一化值复制到对应的实部和虚部通道
        u_unit_norm_expanded = u_unit_norm_2frame.repeat_interleave(2, dim=1)  # [B, 8, 2, F]

        # 归一化复数谱
        spec_feat = spec_ori / (torch.sqrt(u_unit_norm_expanded) + eps_norm)

    return spec_feat, u_unit_norm

class CompressedoSpatialNetMappingOnnx_wounitnorm_ref(nn.Module):
    """
    华为难题方案模型,其结构与报告一致
    输入
        look_ahead: 系统时延
        in_dim: 输入维度
        hidden_dim: 隐层维度
        nfreq: 频率维度
        mid_out_dim: 中间输出维度
        freq_cmps_rate: 频率压缩率
        time_cmps_rate: 时间压缩率
        mid_layer: 中间层
        fconv_kernel: 频率卷积核大小
        mamba_state: Mamba模块的状态维度
        mamba_conv_kernel: Mamba模块的卷积核大小
        mamba_expand: Mamba模块的扩展系数
        fb_layer: FullBandMambaBlock的层数
        fb_mamba_expand: FullBandMambaBlock中Mamba模块的扩展系数
    """
    def __init__(
            self,
            lookahead: int = 0,
            in_dim: int = 2,
            hidden_dim: int = 32,
            nfreq: int = 257,
            out_dim: int = 2,
            freq_cmps_rate: int = 2,
            time_cmps_rate: int = 2,
            ngroup: int = 8,
            mid_layer: int = 6,
            fconv_kernel: int = 5,
            mamba_state: int = 16,
            mamba_conv_kernel: int = 4,
            mamba_expand: int = 2,
            fb_layer: int = 5,
            fb_mamba_expand: int = 1,
            sample_rate=16000):
        super().__init__()

        self.lookahead = lookahead

        self.freq_compress_ref = BandSplitSharing_delay120ms(channels=hidden_dim,in_dim=in_dim)


        self.time_compress_ref = TimeCompressionOnnx(compress_in_dim=HID_DIM, compress_out_dim=HID_DIM, compress_rate=2)
        # self.res_proj_ref = nn.Conv2d(hidden_dim * 2, hidden_dim, 1)
        self.oSpatialNet_freq_cmps_1_ref = SpatialNetLayer22222(
        dim_hidden=HID_DIM,
        dim_ffn=HID_DIM*2,
        dim_squeeze=8,
        num_freqs=128,
        num_heads=4,
        dropout= (0, 0, 0),
        kernel_size=(5, 3),
        conv_groups=(8, 8),
        norms=("LN", "LN", "LN", "LN", "LN", "LN"),
        padding='zeros',
        full= None,
        is_causal=True
        )
        self.encoder_1_ref = Conv1d2(in_channels=hidden_dim, out_channels=hidden_dim, kernel_size=fconv_kernel)

        self.oSpatialNetx6_v1_ref0 = nn.ModuleList()

        for i in range(2):
            self.oSpatialNetx6_v1_ref0.append(SpatialNetLayer(
        dim_hidden=HID_DIM,
        dim_ffn=HID_DIM*2,
        dim_squeeze=8,
        num_freqs=128,
        num_heads=4,
        dropout= (0, 0, 0),
        kernel_size=(5, 3),
        conv_groups=(8, 8),
        norms=("LN", "LN", "LN", "LN", "LN", "LN"),
        padding='zeros',
        full= None,
        is_causal=True
        ))




    def forward(self, stft: torch.Tensor, enc_state_in_1,
                conv_state0_in,ssm_state0_in,conv_state1_in,ssm_state1_in,
                conv_statex6_0_0_in, ssm_statex6_0_0_in, conv_statex6_0_1_in, ssm_statex6_0_1_in,
                conv_statex6_1_0_in, ssm_statex6_1_0_in, conv_statex6_1_1_in, ssm_statex6_1_1_in
                ) -> torch.Tensor:
        # 1. 处理前添加lookahead帧以保持输出延迟lookahead帧后，序列长度不变
        # stft_norm = stft[:,:,:,:256]
        #
        # print(stft.shape)
        # # 2. 频率压缩
        latent_freq_cmps = self.freq_compress_ref(stft).permute(0,2,1,3)  # B F C T

        # print("Debug",latent_freq_cmps.shape)

        # 3. oSpatialNet Block
        # print(conv_state0_in.shape,ssm_state0_in.shape,conv_state1_in.shape,ssm_state1_in.shape)
        #stft0_out,conv_state0_out,ssm_state0_out,conv_state1_out,ssm_state1_out = self.oSpatialNet_freq_cmps_1(stft0,conv_state0_in,ssm_state0_in,conv_state1_in,ssm_state1_in)
        latent_freq_cmps_1,Xconv_state0_out,Xssm_state0_out,Xconv_state1_out,Xssm_state1_out = self.oSpatialNet_freq_cmps_1_ref(latent_freq_cmps,conv_state0_in,ssm_state0_in,conv_state1_in,ssm_state1_in)

        # stft0_out, stft1_out = torch.split(latent_freq_cmps_1,1,dim=2)
        # latent_freq_cmps_1 = torch.cat([stft0_out,stft1_out],dim=2)

        compress_out = self.time_compress_ref(latent_freq_cmps_1)

        # print("enc_state_in.shape:", compress_out.shape)


        inputX = torch.cat([enc_state_in_1,compress_out],dim=2)
        enc_state_out_1 = inputX[:,:,1:]

        enc_out = self.encoder_1_ref(inputX)
        # print("enc_out.shape", enc_out.shape)

        #1, 96, 2, 128  sPLIT
        enc_x6_0_out, conv_statex6_0_0_out, ssm_statex6_0_0_out, conv_statex6_0_1_out, ssm_statex6_0_1_out = self.oSpatialNetx6_v1_ref0[0](
            enc_out, conv_statex6_0_0_in, ssm_statex6_0_0_in, conv_statex6_0_1_in, ssm_statex6_0_1_in)

        enc_x6_1_out, conv_statex6_1_0_out, ssm_statex6_1_0_out, conv_statex6_1_1_out, ssm_statex6_1_1_out = \
        self.oSpatialNetx6_v1_ref0[1](
            enc_x6_0_out, conv_statex6_1_0_in, ssm_statex6_1_0_in, conv_statex6_1_1_in, ssm_statex6_1_1_in)


        # print("enc_x6_1_out:", enc_x6_1_out.shape)
        enc_x6_1_out = enc_x6_1_out.permute(0, 3, 2, 1)
        # emb = self.proj(enc_x6_1_out)



        return enc_x6_1_out, enc_state_out_1,  \
               Xconv_state0_out,Xssm_state0_out,Xconv_state1_out,Xssm_state1_out, \
               conv_statex6_0_0_out, ssm_statex6_0_0_out, conv_statex6_0_1_out, ssm_statex6_0_1_out, \
               conv_statex6_1_0_out, ssm_statex6_1_0_out, conv_statex6_1_1_out, ssm_statex6_1_1_out

def conver_state_ref(state_stream,state_nonstream):
    state_new = {}
    for k in state_stream.keys():

        if k == 'oSpatialNet_freq_cmps_1_ref.fconv1.0.weight':
            state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1_ref.fconv1.0.weight'].unsqueeze(0)
        elif k == 'oSpatialNet_freq_cmps_1_ref.fconv1.0.bias':
            state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1_ref.fconv1.0.bias'].unsqueeze(0)


        # elif k == 'oSpatialNet_freq_cmps_1.fconv1.1.bias':
        #     state_new[k] = state_nonstream[]
        elif k == 'oSpatialNet_freq_cmps_1_ref.fconv1.1.conv.weight':
            state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1_ref.fconv1.1.weight'].unsqueeze(2)
        elif k == 'oSpatialNet_freq_cmps_1_ref.fconv1.1.conv.bias':
            state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1_ref.fconv1.1.bias']
        elif k == 'oSpatialNet_freq_cmps_1_ref.fconv1.2.weight':
            state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1_ref.fconv1.2.weight']
        elif k == 'oSpatialNet_freq_cmps_1_ref.norm_full.weight':
            state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1_ref.norm_full.weight'].unsqueeze(0)
        elif k == 'oSpatialNet_freq_cmps_1_ref.norm_full.bias':
            state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1_ref.norm_full.bias'].unsqueeze(0)
        elif k == 'oSpatialNet_freq_cmps_1_ref.squeeze.0.weight':
            state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1_ref.squeeze.0.weight'].unsqueeze(-1)
        elif k == 'oSpatialNet_freq_cmps_1_ref.squeeze.0.bias':
            state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1_ref.squeeze.0.bias']
        elif k == 'oSpatialNet_freq_cmps_1_ref.full.weight':
            state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1_ref.full.weight']
        elif k == 'oSpatialNet_freq_cmps_1_ref.full.bias':
            state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1_ref.full.bias'].unsqueeze(1)
        elif k == 'oSpatialNet_freq_cmps_1_ref.unsqueeze.0.weight':
            state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1_ref.unsqueeze.0.weight'].unsqueeze(-1)
        elif k == 'oSpatialNet_freq_cmps_1_ref.unsqueeze.0.bias':
            state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1_ref.unsqueeze.0.bias']
        elif k == 'oSpatialNet_freq_cmps_1_ref.fconv2.0.weight':
            state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1_ref.fconv2.0.weight'].unsqueeze(0)
        elif k == 'oSpatialNet_freq_cmps_1_ref.fconv2.0.bias':
            state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1_ref.fconv2.0.bias'].unsqueeze(0)
        elif k == 'oSpatialNet_freq_cmps_1_ref.fconv2.1.conv.weight':
            state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1_ref.fconv2.1.weight'].unsqueeze(2)
        elif k == 'oSpatialNet_freq_cmps_1_ref.fconv2.1.conv.bias':
            state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1_ref.fconv2.1.bias']
        elif k == 'oSpatialNet_freq_cmps_1_ref.fconv2.2.weight':
            state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1_ref.fconv2.2.weight']


        elif k == 'oSpatialNet_freq_cmps_1_ref.norm_mhsa.weight':
            state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1_ref.norm_1.weight'].unsqueeze(0)
        elif k == 'oSpatialNet_freq_cmps_1_ref.norm_mhsa.bias':
            state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1_ref.norm_1.bias'].unsqueeze(0)
        ########### LSTM #####################
        elif k == 'oSpatialNet_freq_cmps_1_ref.mhsa.all_gate_weight':  ####
            v1 = state_nonstream['oSpatialNet_freq_cmps_1_ref.mamba_1.lstm2.weight_ih_l0']
            v2 = state_nonstream['oSpatialNet_freq_cmps_1_ref.mamba_1.lstm2.weight_hh_l0']
            state_new[k] =torch.cat([v1,v2],1).permute(1, 0)
        elif k == 'oSpatialNet_freq_cmps_1_ref.mhsa.all_gate_bias':
            v1 = state_nonstream['oSpatialNet_freq_cmps_1_ref.mamba_1.lstm2.bias_ih_l0']
            v2 = state_nonstream['oSpatialNet_freq_cmps_1_ref.mamba_1.lstm2.bias_hh_l0']
            state_new[k] = v1 + v2
        elif k == 'oSpatialNet_freq_cmps_1_ref.mhsa.out_weight':
            state_new[k] =  state_nonstream['oSpatialNet_freq_cmps_1_ref.mamba_1.linear.weight'].permute(1,0)
            # print(state_new[k])
        elif k == 'oSpatialNet_freq_cmps_1_ref.mhsa.out_bias':
            state_new[k] =  state_nonstream['oSpatialNet_freq_cmps_1_ref.mamba_1.linear.bias']

        elif k == 'oSpatialNet_freq_cmps_1_ref.norm_tconvffn.weight':
            state_new[k] =  state_nonstream['oSpatialNet_freq_cmps_1_ref.norm_2.weight'].unsqueeze(0)
        elif k == 'oSpatialNet_freq_cmps_1_ref.norm_tconvffn.bias':
            state_new[k] =  state_nonstream['oSpatialNet_freq_cmps_1_ref.norm_2.bias'].unsqueeze(0)

        elif k == 'oSpatialNet_freq_cmps_1_ref.tconvffn.all_gate_weight':  ####
            v1 =  state_nonstream['oSpatialNet_freq_cmps_1_ref.mamba_2.lstm2.weight_ih_l0']
            v2 =  state_nonstream['oSpatialNet_freq_cmps_1_ref.mamba_2.lstm2.weight_hh_l0']
            state_new[k] =torch.cat([v1,v2],1).permute(1, 0)
        elif k == 'oSpatialNet_freq_cmps_1_ref.tconvffn.all_gate_bias':
            v1 =  state_nonstream['oSpatialNet_freq_cmps_1_ref.mamba_2.lstm2.bias_ih_l0']
            v2 =  state_nonstream['oSpatialNet_freq_cmps_1_ref.mamba_2.lstm2.bias_hh_l0']
            state_new[k] = v1 + v2
        elif k == 'oSpatialNet_freq_cmps_1_ref.tconvffn.out_weight':
            state_new[k] =  state_nonstream['oSpatialNet_freq_cmps_1_ref.mamba_2.linear.weight'].permute(1,0)
            # print(state_new[k])
        elif k == 'oSpatialNet_freq_cmps_1_ref.tconvffn.out_bias':
            state_new[k] =  state_nonstream['oSpatialNet_freq_cmps_1_ref.mamba_2.linear.bias']


        elif k == 'time_compress_ref.compress.weight':
            state_new[k] = state_nonstream['time_compress_ref.compress.weight']

        elif k == 'oSpatialNetx6_v1_ref0.0.fconv1.0.weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.fconv1.0.weight'].unsqueeze(0)
        elif k == 'oSpatialNetx6_v1_ref0.0.fconv1.0.bias':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.fconv1.0.bias'].unsqueeze(0)
            # print(state_new[k])

        # elif k == 'oSpatialNetx6_v1_ref0.0.fconv1.1.bias':
        #     state_new[k] = state_nonstream[]
        elif k == 'oSpatialNetx6_v1_ref0.0.fconv1.1.conv.weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.fconv1.1.weight'].unsqueeze(2)
        elif k == 'oSpatialNetx6_v1_ref0.0.fconv1.1.conv.bias':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.fconv1.1.bias']
        elif k == 'oSpatialNetx6_v1_ref0.0.fconv1.2.weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.fconv1.2.weight']
        elif k == 'oSpatialNetx6_v1_ref0.0.norm_full.weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.norm_full.weight'].unsqueeze(0)
        elif k == 'oSpatialNetx6_v1_ref0.0.norm_full.bias':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.norm_full.bias'].unsqueeze(0)
        elif k == 'oSpatialNetx6_v1_ref0.0.squeeze.0.weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.squeeze.0.weight'].unsqueeze(-1)
        elif k == 'oSpatialNetx6_v1_ref0.0.squeeze.0.bias':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.squeeze.0.bias']
        elif k == 'oSpatialNetx6_v1_ref0.0.full.weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.full.weight']
        elif k == 'oSpatialNetx6_v1_ref0.0.full.bias':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.full.bias'].unsqueeze(-1)
        elif k == 'oSpatialNetx6_v1_ref0.0.unsqueeze.0.weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.unsqueeze.0.weight'].unsqueeze(-1)
        elif k == 'oSpatialNetx6_v1_ref0.0.unsqueeze.0.bias':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.unsqueeze.0.bias']
        elif k == 'oSpatialNetx6_v1_ref0.0.fconv2.0.weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.fconv2.0.weight'].unsqueeze(0)
        elif k == 'oSpatialNetx6_v1_ref0.0.fconv2.0.bias':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.fconv2.0.bias'].unsqueeze(0)
        elif k == 'oSpatialNetx6_v1_ref0.0.fconv2.1.conv.weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.fconv2.1.weight'].unsqueeze(2)
        elif k == 'oSpatialNetx6_v1_ref0.0.fconv2.1.conv.bias':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.fconv2.1.bias']
        elif k == 'oSpatialNetx6_v1_ref0.0.fconv2.2.weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.fconv2.2.weight']
        elif k == 'oSpatialNetx6_v1_ref0.0.norm_mhsa.weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.norm_1.weight'].unsqueeze(0)
        elif k == 'oSpatialNetx6_v1_ref0.0.norm_mhsa.bias':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.norm_1.bias'].unsqueeze(0)

        elif k == 'oSpatialNetx6_v1_ref0.0.mhsa.all_gate_weight':  ####
            v1 = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.mamba_1.lstm2.weight_ih_l0']
            v2 = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.mamba_1.lstm2.weight_hh_l0']
            state_new[k] = torch.cat([v1, v2], 1).permute(1, 0)
        elif k == 'oSpatialNetx6_v1_ref0.0.mhsa.all_gate_bias':
            v1 = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.mamba_1.lstm2.bias_ih_l0']
            v2 = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.mamba_1.lstm2.bias_hh_l0']
            state_new[k] = v1 + v2
        elif k == 'oSpatialNetx6_v1_ref0.0.mhsa.out_weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.mamba_1.linear.weight'].permute(1, 0)
            # print(state_new[k])
        elif k == 'oSpatialNetx6_v1_ref0.0.mhsa.out_bias':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.mamba_1.linear.bias']




        elif k == 'oSpatialNetx6_v1_ref0.0.norm_tconvffn.weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.norm_2.weight'].unsqueeze(0)
        elif k == 'oSpatialNetx6_v1_ref0.0.norm_tconvffn.bias':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.norm_2.bias'].unsqueeze(0)
        elif k == 'oSpatialNetx6_v1_ref0.0.tconvffn.all_gate_weight':  ####
            v1 = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.mamba_2.lstm2.weight_ih_l0']
            v2 = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.mamba_2.lstm2.weight_hh_l0']
            state_new[k] = torch.cat([v1, v2], 1).permute(1, 0)
        elif k == 'oSpatialNetx6_v1_ref0.0.tconvffn.all_gate_bias':
            v1 = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.mamba_2.lstm2.bias_ih_l0']
            v2 = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.mamba_2.lstm2.bias_hh_l0']
            state_new[k] = v1 + v2
        elif k == 'oSpatialNetx6_v1_ref0.0.tconvffn.out_weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.mamba_2.linear.weight'].permute(1, 0)
            # print(state_new[k])
        elif k == 'oSpatialNetx6_v1_ref0.0.tconvffn.out_bias':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.0.mamba_2.linear.bias']

        elif k == 'oSpatialNetx6_v1_ref0.1.fconv1.0.weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.fconv1.0.weight'].unsqueeze(0)
        elif k == 'oSpatialNetx6_v1_ref0.1.fconv1.0.bias':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.fconv1.0.bias'].unsqueeze(0)
            # print(state_new[k])

        # elif k == 'oSpatialNetx6_v1_ref0.1.fconv1.1.bias':
        #     state_new[k] = state_nonstream[]
        elif k == 'oSpatialNetx6_v1_ref0.1.fconv1.1.conv.weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.fconv1.1.weight'].unsqueeze(2)
        elif k == 'oSpatialNetx6_v1_ref0.1.fconv1.1.conv.bias':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.fconv1.1.bias']
        elif k == 'oSpatialNetx6_v1_ref0.1.fconv1.2.weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.fconv1.2.weight']
        elif k == 'oSpatialNetx6_v1_ref0.1.norm_full.weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.norm_full.weight'].unsqueeze(0)
        elif k == 'oSpatialNetx6_v1_ref0.1.norm_full.bias':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.norm_full.bias'].unsqueeze(0)
        elif k == 'oSpatialNetx6_v1_ref0.1.squeeze.0.weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.squeeze.0.weight'].unsqueeze(-1)
        elif k == 'oSpatialNetx6_v1_ref0.1.squeeze.0.bias':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.squeeze.0.bias']
        elif k == 'oSpatialNetx6_v1_ref0.1.full.weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.full.weight']
        elif k == 'oSpatialNetx6_v1_ref0.1.full.bias':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.full.bias'].unsqueeze(-1)
        elif k == 'oSpatialNetx6_v1_ref0.1.unsqueeze.0.weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.unsqueeze.0.weight'].unsqueeze(-1)
        elif k == 'oSpatialNetx6_v1_ref0.1.unsqueeze.0.bias':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.unsqueeze.0.bias']
        elif k == 'oSpatialNetx6_v1_ref0.1.fconv2.0.weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.fconv2.0.weight'].unsqueeze(0)
        elif k == 'oSpatialNetx6_v1_ref0.1.fconv2.0.bias':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.fconv2.0.bias'].unsqueeze(0)
        elif k == 'oSpatialNetx6_v1_ref0.1.fconv2.1.conv.weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.fconv2.1.weight'].unsqueeze(2)
        elif k == 'oSpatialNetx6_v1_ref0.1.fconv2.1.conv.bias':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.fconv2.1.bias']
        elif k == 'oSpatialNetx6_v1_ref0.1.fconv2.2.weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.fconv2.2.weight']
        elif k == 'oSpatialNetx6_v1_ref0.1.norm_mhsa.weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.norm_1.weight'].unsqueeze(0)
        elif k == 'oSpatialNetx6_v1_ref0.1.norm_mhsa.bias':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.norm_1.bias'].unsqueeze(0)

        elif k == 'oSpatialNetx6_v1_ref0.1.mhsa.all_gate_weight':  ####
            v1 = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.mamba_1.lstm2.weight_ih_l0']
            v2 = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.mamba_1.lstm2.weight_hh_l0']
            state_new[k] = torch.cat([v1, v2], 1).permute(1, 0)
        elif k == 'oSpatialNetx6_v1_ref0.1.mhsa.all_gate_bias':
            v1 = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.mamba_1.lstm2.bias_ih_l0']
            v2 = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.mamba_1.lstm2.bias_hh_l0']
            state_new[k] = v1 + v2
        elif k == 'oSpatialNetx6_v1_ref0.1.mhsa.out_weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.mamba_1.linear.weight'].permute(1, 0)
            # print(state_new[k])
        elif k == 'oSpatialNetx6_v1_ref0.1.mhsa.out_bias':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.mamba_1.linear.bias']

        elif k == 'oSpatialNetx6_v1_ref0.1.norm_tconvffn.weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.norm_2.weight'].unsqueeze(0)
        elif k == 'oSpatialNetx6_v1_ref0.1.norm_tconvffn.bias':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.norm_2.bias'].unsqueeze(0)
        elif k == 'oSpatialNetx6_v1_ref0.1.tconvffn.all_gate_weight':  ####
            v1 = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.mamba_2.lstm2.weight_ih_l0']
            v2 = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.mamba_2.lstm2.weight_hh_l0']
            state_new[k] = torch.cat([v1, v2], 1).permute(1, 0)
        elif k == 'oSpatialNetx6_v1_ref0.1.tconvffn.all_gate_bias':
            v1 = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.mamba_2.lstm2.bias_ih_l0']
            v2 = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.mamba_2.lstm2.bias_hh_l0']
            state_new[k] = v1 + v2
        elif k == 'oSpatialNetx6_v1_ref0.1.tconvffn.out_weight':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.mamba_2.linear.weight'].permute(1, 0)
            # print(state_new[k])
        elif k == 'oSpatialNetx6_v1_ref0.1.tconvffn.out_bias':
            state_new[k] = state_nonstream['oSpatialNetx6_v1_ref0.layers.1.mamba_2.linear.bias']

        # freq-compress
        elif 'freq_compress' in k :
            state_new[k] = state_nonstream[k.replace('freq_compress_ref','bandsplit_ref')]

        # encoder
        state_new[f'encoder_1_ref.conv.weight'] = state_nonstream[f'oSpatialNetx6_v1_ref0.encoder.weight'].unsqueeze(-1)
        state_new[f'encoder_1_ref.conv.bias'] = state_nonstream[f'oSpatialNetx6_v1_ref0.encoder.bias']

        # 仿射层


    return state_new

def build_hfdual_model_wounitnorm_ref():
    model2 = CompressedoSpatialNetMappingOnnx_wounitnorm_ref(
        lookahead=0,
        in_dim=2,
        hidden_dim=48,
        nfreq=256,
        out_dim=2,
        freq_cmps_rate=2,
        time_cmps_rate=2
    )

    state_dict = torch.load(r"saved_model/CompressedoSpatialNetLSTMMappingBandSplit6CFB_pnr_v6v3v3_0422/epoch96_snapshot.tar",weights_only=False, map_location=torch.device('cpu'))['model']

    state_dict_woembedder = {}
    for key, value in state_dict.items():
        if ("stft_obj" not in key):
            if ("_ref" in key) and ("oSpatialNetx6_v1_ref1") not in key:
                state_dict_woembedder[key] = value


    # for key, value in state_dict_woembedder.items():
    #     print(key)

    state_dict_new = conver_state_ref(model2.state_dict(),state_dict_woembedder)
    model2.load_state_dict(state_dict_new)

    return model2.eval()

def build_hfdual_model_wounitnorm_ref_returnstat():
    model2 = CompressedoSpatialNetMappingOnnx_wounitnorm_ref(
        lookahead=0,
        in_dim=2,
        hidden_dim=48,
        nfreq=256,
        out_dim=2,
        freq_cmps_rate=2,
        time_cmps_rate=2
    )

    state_dict = torch.load(r"saved_model/CompressedoSpatialNetLSTMMappingBandSplit6CFB_pnr_v6v3v3_0422/epoch96_snapshot.tar",weights_only=False, map_location=torch.device('cpu'))['model']

    state_dict_woembedder = {}
    for key, value in state_dict.items():
        if ("stft_obj" not in key):
            if ("_ref" in key) and ("oSpatialNetx6_v1_ref1") not in key:
                state_dict_woembedder[key] = value


    # for key, value in state_dict_woembedder.items():
    #     print(key)

    state_dict_new = conver_state_ref(model2.state_dict(),state_dict_woembedder)
    # model2.load_state_dict(state_dict_new)

    return state_dict_new

class CompressedoSpatialNetMappingOnnx(nn.Module):
    """
    华为难题方案模型,其结构与报告一致
    输入
        look_ahead: 系统时延
        in_dim: 输入维度
        hidden_dim: 隐层维度
        nfreq: 频率维度
        mid_out_dim: 中间输出维度
        freq_cmps_rate: 频率压缩率
        time_cmps_rate: 时间压缩率
        mid_layer: 中间层
        fconv_kernel: 频率卷积核大小
        mamba_state: Mamba模块的状态维度
        mamba_conv_kernel: Mamba模块的卷积核大小
        mamba_expand: Mamba模块的扩展系数
        fb_layer: FullBandMambaBlock的层数
        fb_mamba_expand: FullBandMambaBlock中Mamba模块的扩展系数
    """
    def __init__(
            self,
            lookahead: int = 0,
            in_dim: int = 2,
            hidden_dim: int = 32,
            nfreq: int = 257,
            out_dim: int = 2,
            freq_cmps_rate: int = 2,
            time_cmps_rate: int = 2,
            ngroup: int = 8,
            mid_layer: int = 6,
            fconv_kernel: int = 5,
            mamba_state: int = 16,
            mamba_conv_kernel: int = 4,
            mamba_expand: int = 2,
            fb_layer: int = 5,
            fb_mamba_expand: int = 1,
            sample_rate=16000):
        super().__init__()

        self.lookahead = lookahead

        self.freq_compress = BandSplitSharing_delay120ms(channels=hidden_dim,in_dim=in_dim * 4)


        # 频率压缩模块
        self.freq_decompress = BandMergeSharing(channels=hidden_dim,in_dim = hidden_dim)


        self.time_compress = TimeCompressionOnnx(compress_in_dim=HID_DIM, compress_out_dim=HID_DIM, compress_rate=2)
        self.time_decompress = TimeDecompressionOnnx( decompress_in_dim=HID_DIM, decompress_out_dim=HID_DIM, compress_rate=2)
        self.res_proj = nn.Conv2d(hidden_dim * 2, hidden_dim, 1)
        self.oSpatialNet_freq_cmps_1 = SpatialNetLayer22222(
        dim_hidden=HID_DIM,
        dim_ffn=HID_DIM*2,
        dim_squeeze=8,
        num_freqs=128,
        num_heads=4,
        dropout= (0, 0, 0),
        kernel_size=(5, 3),
        conv_groups=(8, 8),
        norms=("LN", "LN", "LN", "LN", "LN", "LN"),
        padding='zeros',
        full= None,
        is_causal=True
        )

        self.oSpatialNet_freq_cmps_2 = SpatialNetLayer22222(
        dim_hidden=HID_DIM,
        dim_ffn=HID_DIM*2,
        dim_squeeze=8,
        num_freqs=128,
        num_heads=4,
        dropout= (0, 0, 0),
        kernel_size=(5, 3),
        conv_groups=(8, 8),
        norms=("LN", "LN", "LN", "LN", "LN", "LN"),
        padding='zeros',
        full= None,
        is_causal=True
        )

        # self.encoder = Conv1d2(in_channels=hidden_dim, out_channels=hidden_dim, kernel_size=fconv_kernel)
        self.oSpatialNetx6_v1_0 = nn.ModuleList()
        self.oSpatialNetx6_v2 = nn.ModuleList()


        for i in range(2):
            self.oSpatialNetx6_v1_0.append(SpatialNetLayer(
        dim_hidden=HID_DIM,
        dim_ffn=HID_DIM*2,
        dim_squeeze=8,
        num_freqs=128,
        num_heads=4,
        dropout= (0, 0, 0),
        kernel_size=(5, 3),
        conv_groups=(8, 8),
        norms=("LN", "LN", "LN", "LN", "LN", "LN"),
        padding='zeros',
        full= None,
        is_causal=True
        ))

        for i in range(2):
            self.oSpatialNetx6_v2.append(SpatialNetLayer(
        dim_hidden=HID_DIM,
        dim_ffn=HID_DIM*2,
        dim_squeeze=8,
        num_freqs=128,
        num_heads=4,
        dropout= (0, 0, 0),
        kernel_size=(5, 3),
        conv_groups=(8, 8),
        norms=("LN", "LN", "LN", "LN", "LN", "LN"),
        padding='zeros',
        full= None,
        is_causal=True
        ))


        self.linear_proj = nn.Conv2d(hidden_dim, out_dim,1)

        self.fb = CFBOPT4(in_channels=hidden_dim, out_channels=hidden_dim, freq_dim=256)
        self.encoder_1 = Conv1d2(in_channels=hidden_dim, out_channels=hidden_dim, kernel_size=fconv_kernel)
        self.encoder_2 = Conv1d2(in_channels=hidden_dim, out_channels=hidden_dim, kernel_size=fconv_kernel)

        # ref 部分
        self.spnet_ref = build_hfdual_model_wounitnorm_ref()
        self.oSpatialNetx6_v1_ref1 = nn.ModuleList()
        self.oSpatialNetx6_v1_ref1_encoder = Conv1d2(in_channels=hidden_dim, out_channels=hidden_dim, kernel_size=fconv_kernel)

        for i in range(2):
            self.oSpatialNetx6_v1_ref1.append(SpatialNetLayer(
        dim_hidden=HID_DIM,
        dim_ffn=HID_DIM*2,
        dim_squeeze=8,
        num_freqs=128,
        num_heads=4,
        dropout= (0, 0, 0),
        kernel_size=(5, 3),
        conv_groups=(8, 8),
        norms=("LN", "LN", "LN", "LN", "LN", "LN"),
        padding='zeros',
        full= None,
        is_causal=True
        ))

        self.proj2 = nn.Sequential(
            PReLU_Safe(),
            nn.Conv2d(128, 128 * 2, kernel_size=1, stride=1, bias=False),
            PReLU_Safe(),
            nn.Conv2d(128 * 2, 128, kernel_size=1, stride=1, bias=False),
        )
        self.p_mask = nn.Sigmoid()


    def forward(self, stft: torch.Tensor, stft_delay4, stft_delay8, stft_delay12, emb,
                enc_state_in_1_ref, conv_state0_in_ref,ssm_state0_in_ref,conv_state1_in_ref,ssm_state1_in_ref,
                conv_statex6_0_0_in_ref, ssm_statex6_0_0_in_ref, conv_statex6_0_1_in_ref, ssm_statex6_0_1_in_ref,
                conv_statex6_1_0_in_ref, ssm_statex6_1_0_in_ref, conv_statex6_1_1_in_ref, ssm_statex6_1_1_in_ref,
                enc_state_in_3,
                conv_statex6_0_0_in_refpath, ssm_statex6_0_0_in_refpath, conv_statex6_0_1_in_refpath, ssm_statex6_0_1_in_refpath,
                conv_statex6_1_0_in_refpath, ssm_statex6_1_0_in_refpath, conv_statex6_1_1_in_refpath, ssm_statex6_1_1_in_refpath,

                u_unit_norm1, u_unit_norm2, u_unit_norm3, u_unit_norm4,
                enc_state_in_1,enc_state_in_2,
                conv_state0_in,ssm_state0_in,conv_state1_in,ssm_state1_in,
                f2conv_state0_in, f2ssm_state0_in, f2conv_state1_in, f2ssm_state1_in,
                conv_statex6_0_0_in, ssm_statex6_0_0_in, conv_statex6_0_1_in, ssm_statex6_0_1_in,
                conv_statex6_1_0_in, ssm_statex6_1_0_in, conv_statex6_1_1_in, ssm_statex6_1_1_in,
                conv_statex6_2_0_in, ssm_statex6_2_0_in, conv_statex6_2_1_in, ssm_statex6_2_1_in,
                conv_statex6_3_0_in, ssm_statex6_3_0_in, conv_statex6_3_1_in, ssm_statex6_3_1_in,
                fb0conv_state0_in,


                ) -> torch.Tensor:


        sftf_4 = torch.cat([stft, stft_delay4, stft_delay8, stft_delay12], dim=1)
        u_unit_4 =torch.cat([u_unit_norm1, u_unit_norm2, u_unit_norm3, u_unit_norm4], dim=1)
        # 压一块用算子并行计算
        stft_concat, u_unit_norm1_all = \
            df_features_8(sftf_4, u_unit_4)

        stft_concat = stft_concat[:,:,:,:256]



        #  到这没有问题
        ## ref部分
        latent_freq_time_cmps_ref_x0, enc_state_out_1_ref, \
            conv_state0_out_ref,ssm_state0_out_ref,conv_state1_out_ref,ssm_state1_out_ref,\
            conv_statex6_0_0_out_ref, ssm_statex6_0_0_out_ref, conv_statex6_0_1_out_ref, ssm_statex6_0_1_out_ref, \
            conv_statex6_1_0_out_ref, ssm_statex6_1_0_out_ref, conv_statex6_1_1_out_ref, ssm_statex6_1_1_out_ref  = self.spnet_ref(stft_concat[:,0:2,:,:], enc_state_in_1_ref,
            conv_state0_in_ref,ssm_state0_in_ref,conv_state1_in_ref,ssm_state1_in_ref,
            conv_statex6_0_0_in_ref, ssm_statex6_0_0_in_ref, conv_statex6_0_1_in_ref, ssm_statex6_0_1_in_ref,
            conv_statex6_1_0_in_ref, ssm_statex6_1_0_in_ref, conv_statex6_1_1_in_ref, ssm_statex6_1_1_in_ref)
        # print("latent_freq_time_cmps_ref_x0:", latent_freq_time_cmps_ref_x0)
        latent_freq_time_cmps_ref_x0 = latent_freq_time_cmps_ref_x0 / (
                    torch.norm(latent_freq_time_cmps_ref_x0, dim=[1, 3],
                               keepdim=True) + 1e-8)
        #  emb处理出了问题
        # print(f"emb = {emb}")
        # print(stop)
        emb =  self.proj2(emb)
        # print(f"latent_freq_time_cmps_ref_x0= {latent_freq_time_cmps_ref_x0},emb = {emb}")

        # print("emb", emb.shape, latent_freq_time_cmps_ref_x0.shape)
        latent_freq_time_cmps_ref_x0 *= emb
        # print("x3:", enc_state_in_3.shape, latent_freq_time_cmps_ref_x0.shape)
        latent_freq_time_cmps_ref_x0 = latent_freq_time_cmps_ref_x0.permute(0, 3, 2, 1)
        # latent_freq_time_cmps_ref_x0 = latent_freq_time_cmps_ref_x0.reshape(enc_state_in_3.shape[0],)
        inputX3 = torch.cat([enc_state_in_3,latent_freq_time_cmps_ref_x0],dim=2)
        # print(f"inputX3 = {inputX3}")
        enc_state_out_3 = inputX3[:,:,1:]
        latent_freq_time_cmps_ref_x1 = self.oSpatialNetx6_v1_ref1_encoder(inputX3)

        enc_x6_0_out_refpath, conv_statex6_0_0_out_refpath, ssm_statex6_0_0_out_refpath, conv_statex6_0_1_out_refpath, ssm_statex6_0_1_out_refpath = self.oSpatialNetx6_v1_ref1[0](
            latent_freq_time_cmps_ref_x1, conv_statex6_0_0_in_refpath, ssm_statex6_0_0_in_refpath, conv_statex6_0_1_in_refpath, ssm_statex6_0_1_in_refpath)

        enc_x6_1_out_refpath, conv_statex6_1_0_out_refpath, ssm_statex6_1_0_out_refpath, conv_statex6_1_1_out_refpath, ssm_statex6_1_1_out_refpath = \
        self.oSpatialNetx6_v1_ref1[1](
            enc_x6_0_out_refpath, conv_statex6_1_0_in_refpath, ssm_statex6_1_0_in_refpath, conv_statex6_1_1_in_refpath, ssm_statex6_1_1_in_refpath)

        p_mask = self.p_mask(enc_x6_1_out_refpath)




        # stft_concat = torch.cat([stft_norm, stft_delay4_norm, stft_delay8_norm, stft_delay12_norm], dim=1)
        # stft = stft.permute(0, 3, 2, 1)
        #

        # # [B, 2, T, F]
        #
        # # 2. 频率压缩
        latent_freq_cmps = self.freq_compress(stft_concat).permute(0,2,1,3)  # B F C T
        # print(f"latent_freq_cmps = {latent_freq_cmps}")
        # 从这开始不一致
        # print("Debug",latent_freq_cmps.shape)

        # 3. oSpatialNet Block
        latent_freq_cmps_1,Xconv_state0_out,Xssm_state0_out,Xconv_state1_out,Xssm_state1_out = self.oSpatialNet_freq_cmps_1(latent_freq_cmps,conv_state0_in,ssm_state0_in,conv_state1_in,ssm_state1_in)

        compress_out = self.time_compress(latent_freq_cmps_1)

        # print("enc_state_in.shape:", compress_out.shape)


        inputX = torch.cat([enc_state_in_1,compress_out],dim=2)
        enc_state_out_1 = inputX[:,:,1:]

        enc_out = self.encoder_1(inputX)
        # print("enc_out.shape", enc_out.shape)

        #1, 96, 2, 128  sPLIT
        enc_x6_0_out, conv_statex6_0_0_out, ssm_statex6_0_0_out, conv_statex6_0_1_out, ssm_statex6_0_1_out = self.oSpatialNetx6_v1_0[0](
            enc_out, conv_statex6_0_0_in, ssm_statex6_0_0_in, conv_statex6_0_1_in, ssm_statex6_0_1_in)

        enc_x6_1_out, conv_statex6_1_0_out, ssm_statex6_1_0_out, conv_statex6_1_1_out, ssm_statex6_1_1_out = \
        self.oSpatialNetx6_v1_0[1](
            enc_x6_0_out, conv_statex6_1_0_in, ssm_statex6_1_0_in, conv_statex6_1_1_in, ssm_statex6_1_1_in)


        inputX2 = torch.cat([enc_state_in_2,enc_x6_1_out],dim=2)
        enc_state_out_2 = inputX2[:,:,1:]
        enc_out2 = self.encoder_2(inputX2)

        enc_x6_2_out, conv_statex6_2_0_out, ssm_statex6_2_0_out, conv_statex6_2_1_out, ssm_statex6_2_1_out = \
        self.oSpatialNetx6_v2[0](
            enc_out2, conv_statex6_2_0_in, ssm_statex6_2_0_in, conv_statex6_2_1_in, ssm_statex6_2_1_in)

        enc_x6_3_out, conv_statex6_3_0_out, ssm_statex6_3_0_out, conv_statex6_3_1_out, ssm_statex6_3_1_out = \
        self.oSpatialNetx6_v2[1](
            enc_x6_2_out, conv_statex6_3_0_in, ssm_statex6_3_0_in, conv_statex6_3_1_in, ssm_statex6_3_1_in)


        enc_x6_3_out = enc_x6_3_out * p_mask
        # print("enc_x6_3_out:", enc_x6_3_out.shape, p_mask.shape)

        dec_out = self.time_decompress(enc_x6_3_out)


        # x = torch.concat([dec_out, latent_freq_cmps_1], dim=1)
        x = torch.cat([dec_out, latent_freq_cmps_1], dim=1)

        # x - [B, 2H, T, F_cmps]
        x = self.res_proj(x)

        # x00,x11 = torch.split(x,1,dim=2)
        # x00_out,f2conv_state0_out,f2ssm_state0_out,f2conv_state1_out,f2ssm_state1_out = self.oSpatialNet_freq_cmps_2(x00,f2conv_state0_in,f2ssm_state0_in,f2conv_state1_in,f2ssm_state1_in)
        latent_freq_cmps_2,f2Xconv_state0_out,f2Xssm_state0_out,f2Xconv_state1_out,f2Xssm_state1_out = self.oSpatialNet_freq_cmps_2(x,f2conv_state0_in,f2ssm_state0_in,f2conv_state1_in,f2ssm_state1_in)

        zz = self.freq_decompress(latent_freq_cmps_2).permute(0,2,1,3)  # B T C F
        # zz = self.freq_decompress(latent_freq_cmps_2).permute(0, 2, 1, 3)
        # print("D02",zz.shape)
        zz, fb0conv_state0_out, = self.fb(
            zz, fb0conv_state0_in, )
        zz = self.linear_proj(zz)
        # print("D12",zz.shape)
        # zz = zz * 0.01
        zz = torch.tanh(zz)

        u_unit_norm1, u_unit_norm2, u_unit_norm3, u_unit_norm4 = u_unit_norm1_all.split(1,dim=1)
        return zz, enc_state_out_1_ref, conv_state0_out_ref,ssm_state0_out_ref,conv_state1_out_ref,ssm_state1_out_ref, \
                conv_statex6_0_0_out_ref, ssm_statex6_0_0_out_ref, conv_statex6_0_1_out_ref, ssm_statex6_0_1_out_ref, \
                conv_statex6_1_0_out_ref, ssm_statex6_1_0_out_ref, conv_statex6_1_1_out_ref, ssm_statex6_1_1_out_ref, \
                enc_state_out_3, \
                conv_statex6_0_0_out_refpath, ssm_statex6_0_0_out_refpath, conv_statex6_0_1_out_refpath, ssm_statex6_0_1_out_refpath, \
                conv_statex6_1_0_out_refpath, ssm_statex6_1_0_out_refpath, conv_statex6_1_1_out_refpath, ssm_statex6_1_1_out_refpath, \
                u_unit_norm1, u_unit_norm2, u_unit_norm3, u_unit_norm4, \
               enc_state_out_1, enc_state_out_2, \
               Xconv_state0_out,Xssm_state0_out,Xconv_state1_out,Xssm_state1_out, \
               f2Xconv_state0_out, f2Xssm_state0_out, f2Xconv_state1_out, f2Xssm_state1_out, \
               conv_statex6_0_0_out, ssm_statex6_0_0_out, conv_statex6_0_1_out, ssm_statex6_0_1_out, \
               conv_statex6_1_0_out, ssm_statex6_1_0_out, conv_statex6_1_1_out, ssm_statex6_1_1_out, \
               conv_statex6_2_0_out, ssm_statex6_2_0_out, conv_statex6_2_1_out, ssm_statex6_2_1_out, \
               conv_statex6_3_0_out, ssm_statex6_3_0_out, conv_statex6_3_1_out, ssm_statex6_3_1_out, \
               fb0conv_state0_out

def conver_state(state_stream,state_nonstream):
    state_new = {}
    for k in state_stream.keys():
        if "spnet_ref" in k:
            state_new[k] = state_nonstream[k]
        elif "proj2" in k:
            state_new[k] = state_nonstream[k]
        else:

            if k == 'oSpatialNet_freq_cmps_1.fconv1.0.weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.fconv1.0.weight'].unsqueeze(0)
            elif k == 'oSpatialNet_freq_cmps_1.fconv1.0.bias':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.fconv1.0.bias'].unsqueeze(0)
            elif k == 'oSpatialNet_freq_cmps_1.fconv1.1.conv.weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.fconv1.1.weight'].unsqueeze(2)
            elif k == 'oSpatialNet_freq_cmps_1.fconv1.1.conv.bias':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.fconv1.1.bias']
            elif k == 'oSpatialNet_freq_cmps_1.fconv1.2.weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.fconv1.2.weight']
            elif k == 'oSpatialNet_freq_cmps_1.norm_full.weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.norm_full.weight'].unsqueeze(0)
            elif k == 'oSpatialNet_freq_cmps_1.norm_full.bias':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.norm_full.bias'].unsqueeze(0)
            elif k == 'oSpatialNet_freq_cmps_1.squeeze.0.weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.squeeze.0.weight'].unsqueeze(-1)
            elif k == 'oSpatialNet_freq_cmps_1.squeeze.0.bias':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.squeeze.0.bias']
            elif k == 'oSpatialNet_freq_cmps_1.full.weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.full.weight']
            elif k == 'oSpatialNet_freq_cmps_1.full.bias':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.full.bias'].unsqueeze(1)
            elif k == 'oSpatialNet_freq_cmps_1.unsqueeze.0.weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.unsqueeze.0.weight'].unsqueeze(-1)
            elif k == 'oSpatialNet_freq_cmps_1.unsqueeze.0.bias':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.unsqueeze.0.bias']
            elif k == 'oSpatialNet_freq_cmps_1.fconv2.0.weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.fconv2.0.weight'].unsqueeze(0)
            elif k == 'oSpatialNet_freq_cmps_1.fconv2.0.bias':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.fconv2.0.bias'].unsqueeze(0)
            elif k == 'oSpatialNet_freq_cmps_1.fconv2.1.conv.weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.fconv2.1.weight'].unsqueeze(2)
            elif k == 'oSpatialNet_freq_cmps_1.fconv2.1.conv.bias':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.fconv2.1.bias']
            elif k == 'oSpatialNet_freq_cmps_1.fconv2.2.weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.fconv2.2.weight']


            elif k == 'oSpatialNet_freq_cmps_1.norm_mhsa.weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.norm_1.weight'].unsqueeze(0)
            elif k == 'oSpatialNet_freq_cmps_1.norm_mhsa.bias':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.norm_1.bias'].unsqueeze(0)
            ########### LSTM #####################
            elif k == 'oSpatialNet_freq_cmps_1.mhsa.all_gate_weight':  ####
                v1 = state_nonstream['oSpatialNet_freq_cmps_1.mamba_1.lstm2.weight_ih_l0']
                v2 = state_nonstream['oSpatialNet_freq_cmps_1.mamba_1.lstm2.weight_hh_l0']
                state_new[k] =torch.cat([v1,v2],1).permute(1, 0)
            elif k == 'oSpatialNet_freq_cmps_1.mhsa.all_gate_bias':
                v1 = state_nonstream['oSpatialNet_freq_cmps_1.mamba_1.lstm2.bias_ih_l0']
                v2 = state_nonstream['oSpatialNet_freq_cmps_1.mamba_1.lstm2.bias_hh_l0']
                state_new[k] = v1 + v2
            elif k == 'oSpatialNet_freq_cmps_1.mhsa.out_weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.mamba_1.linear.weight'].permute(1,0)
                # print(state_new[k])
            elif k == 'oSpatialNet_freq_cmps_1.mhsa.out_bias':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.mamba_1.linear.bias']

            elif k == 'oSpatialNet_freq_cmps_1.norm_tconvffn.weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.norm_2.weight'].unsqueeze(0)
            elif k == 'oSpatialNet_freq_cmps_1.norm_tconvffn.bias':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.norm_2.bias'].unsqueeze(0)

            elif k == 'oSpatialNet_freq_cmps_1.tconvffn.all_gate_weight':  ####
                v1 = state_nonstream['oSpatialNet_freq_cmps_1.mamba_2.lstm2.weight_ih_l0']
                v2 = state_nonstream['oSpatialNet_freq_cmps_1.mamba_2.lstm2.weight_hh_l0']
                state_new[k] =torch.cat([v1,v2],1).permute(1, 0)
            elif k == 'oSpatialNet_freq_cmps_1.tconvffn.all_gate_bias':
                v1 = state_nonstream['oSpatialNet_freq_cmps_1.mamba_2.lstm2.bias_ih_l0']
                v2 = state_nonstream['oSpatialNet_freq_cmps_1.mamba_2.lstm2.bias_hh_l0']
                state_new[k] = v1 + v2
            elif k == 'oSpatialNet_freq_cmps_1.tconvffn.out_weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.mamba_2.linear.weight'].permute(1,0)
                # print(state_new[k])
            elif k == 'oSpatialNet_freq_cmps_1.tconvffn.out_bias':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_1.mamba_2.linear.bias']




            elif k == 'oSpatialNet_freq_cmps_2.fconv1.0.weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.fconv1.0.weight'].unsqueeze(0)
            elif k == 'oSpatialNet_freq_cmps_2.fconv1.0.bias':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.fconv1.0.bias'].unsqueeze(0)
            elif k == 'oSpatialNet_freq_cmps_2.fconv1.1.conv.weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.fconv1.1.weight'].unsqueeze(2)
            elif k == 'oSpatialNet_freq_cmps_2.fconv1.1.conv.bias':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.fconv1.1.bias']
            elif k == 'oSpatialNet_freq_cmps_2.fconv1.2.weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.fconv1.2.weight']
            elif k == 'oSpatialNet_freq_cmps_2.norm_full.weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.norm_full.weight'].unsqueeze(0)
            elif k == 'oSpatialNet_freq_cmps_2.norm_full.bias':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.norm_full.bias'].unsqueeze(0)
            elif k == 'oSpatialNet_freq_cmps_2.squeeze.0.weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.squeeze.0.weight'].unsqueeze(-1)
            elif k == 'oSpatialNet_freq_cmps_2.squeeze.0.bias':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.squeeze.0.bias']
            elif k == 'oSpatialNet_freq_cmps_2.full.weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.full.weight']
            elif k == 'oSpatialNet_freq_cmps_2.full.bias':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.full.bias'].unsqueeze(1)
            elif k == 'oSpatialNet_freq_cmps_2.unsqueeze.0.weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.unsqueeze.0.weight'].unsqueeze(-1)
            elif k == 'oSpatialNet_freq_cmps_2.unsqueeze.0.bias':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.unsqueeze.0.bias']
            elif k == 'oSpatialNet_freq_cmps_2.fconv2.0.weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.fconv2.0.weight'].unsqueeze(0)
            elif k == 'oSpatialNet_freq_cmps_2.fconv2.0.bias':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.fconv2.0.bias'].unsqueeze(0)
            elif k == 'oSpatialNet_freq_cmps_2.fconv2.1.conv.weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.fconv2.1.weight'].unsqueeze(2)
            elif k == 'oSpatialNet_freq_cmps_2.fconv2.1.conv.bias':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.fconv2.1.bias']
            elif k == 'oSpatialNet_freq_cmps_2.fconv2.2.weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.fconv2.2.weight']
            elif k == 'oSpatialNet_freq_cmps_2.norm_mhsa.weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.norm_1.weight'].unsqueeze(0)
            elif k == 'oSpatialNet_freq_cmps_2.norm_mhsa.bias':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.norm_1.bias'].unsqueeze(0)

            elif k == 'oSpatialNet_freq_cmps_2.mhsa.all_gate_weight':  ####
                v1 = state_nonstream['oSpatialNet_freq_cmps_2.mamba_1.lstm2.weight_ih_l0']
                v2 = state_nonstream['oSpatialNet_freq_cmps_2.mamba_1.lstm2.weight_hh_l0']
                state_new[k] = torch.cat([v1, v2], 1).permute(1, 0)
            elif k == 'oSpatialNet_freq_cmps_2.mhsa.all_gate_bias':
                v1 = state_nonstream['oSpatialNet_freq_cmps_2.mamba_1.lstm2.bias_ih_l0']
                v2 = state_nonstream['oSpatialNet_freq_cmps_2.mamba_1.lstm2.bias_hh_l0']
                state_new[k] = v1 + v2
            elif k == 'oSpatialNet_freq_cmps_2.mhsa.out_weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.mamba_1.linear.weight'].permute(1, 0)
                # print(state_new[k])
            elif k == 'oSpatialNet_freq_cmps_2.mhsa.out_bias':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.mamba_1.linear.bias']


            elif k == 'oSpatialNet_freq_cmps_2.norm_tconvffn.weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.norm_2.weight'].unsqueeze(0)
            elif k == 'oSpatialNet_freq_cmps_2.norm_tconvffn.bias':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.norm_2.bias'].unsqueeze(0)
            elif k == 'oSpatialNet_freq_cmps_2.tconvffn.all_gate_weight':  ####
                v1 = state_nonstream['oSpatialNet_freq_cmps_2.mamba_2.lstm2.weight_ih_l0']
                v2 = state_nonstream['oSpatialNet_freq_cmps_2.mamba_2.lstm2.weight_hh_l0']
                state_new[k] = torch.cat([v1, v2], 1).permute(1, 0)
            elif k == 'oSpatialNet_freq_cmps_2.tconvffn.all_gate_bias':
                v1 = state_nonstream['oSpatialNet_freq_cmps_2.mamba_2.lstm2.bias_ih_l0']
                v2 = state_nonstream['oSpatialNet_freq_cmps_2.mamba_2.lstm2.bias_hh_l0']
                state_new[k] = v1 + v2
            elif k == 'oSpatialNet_freq_cmps_2.tconvffn.out_weight':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.mamba_2.linear.weight'].permute(1, 0)
                # print(state_new[k])
            elif k == 'oSpatialNet_freq_cmps_2.tconvffn.out_bias':
                state_new[k] = state_nonstream['oSpatialNet_freq_cmps_2.mamba_2.linear.bias']

            elif k == 'time_compress.compress.weight':
                state_new[k] = state_nonstream['time_compress.compress.weight']



            elif k == 'oSpatialNetx6_v1_ref1.0.fconv1.0.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.fconv1.0.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_ref1.0.fconv1.0.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.fconv1.0.bias'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_ref1.0.fconv1.1.conv.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.fconv1.1.weight'].unsqueeze(2)
            elif k == 'oSpatialNetx6_v1_ref1.0.fconv1.1.conv.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.fconv1.1.bias']
            elif k == 'oSpatialNetx6_v1_ref1.0.fconv1.2.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.fconv1.2.weight']
            elif k == 'oSpatialNetx6_v1_ref1.0.norm_full.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.norm_full.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_ref1.0.norm_full.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.norm_full.bias'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_ref1.0.squeeze.0.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.squeeze.0.weight'].unsqueeze(-1)
            elif k == 'oSpatialNetx6_v1_ref1.0.squeeze.0.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.squeeze.0.bias']
            elif k == 'oSpatialNetx6_v1_ref1.0.full.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.full.weight']
            elif k == 'oSpatialNetx6_v1_ref1.0.full.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.full.bias'].unsqueeze(-1)
            elif k == 'oSpatialNetx6_v1_ref1.0.unsqueeze.0.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.unsqueeze.0.weight'].unsqueeze(-1)
            elif k == 'oSpatialNetx6_v1_ref1.0.unsqueeze.0.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.unsqueeze.0.bias']
            elif k == 'oSpatialNetx6_v1_ref1.0.fconv2.0.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.fconv2.0.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_ref1.0.fconv2.0.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.fconv2.0.bias'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_ref1.0.fconv2.1.conv.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.fconv2.1.weight'].unsqueeze(2)
            elif k == 'oSpatialNetx6_v1_ref1.0.fconv2.1.conv.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.fconv2.1.bias']
            elif k == 'oSpatialNetx6_v1_ref1.0.fconv2.2.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.fconv2.2.weight']
            elif k == 'oSpatialNetx6_v1_ref1.0.norm_mhsa.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.norm_1.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_ref1.0.norm_mhsa.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.norm_1.bias'].unsqueeze(0)

            elif k == 'oSpatialNetx6_v1_ref1.0.mhsa.all_gate_weight':  ####
                v1 = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.mamba_1.lstm2.weight_ih_l0']
                v2 = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.mamba_1.lstm2.weight_hh_l0']
                state_new[k] = torch.cat([v1, v2], 1).permute(1, 0)
            elif k == 'oSpatialNetx6_v1_ref1.0.mhsa.all_gate_bias':
                v1 = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.mamba_1.lstm2.bias_ih_l0']
                v2 = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.mamba_1.lstm2.bias_hh_l0']
                state_new[k] = v1 + v2
            elif k == 'oSpatialNetx6_v1_ref1.0.mhsa.out_weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.mamba_1.linear.weight'].permute(1, 0)
                # print(state_new[k])
            elif k == 'oSpatialNetx6_v1_ref1.0.mhsa.out_bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.mamba_1.linear.bias']
            elif k == 'oSpatialNetx6_v1_ref1.0.norm_tconvffn.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.norm_2.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_ref1.0.norm_tconvffn.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.norm_2.bias'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_ref1.0.tconvffn.all_gate_weight':  ####
                v1 = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.mamba_2.lstm2.weight_ih_l0']
                v2 = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.mamba_2.lstm2.weight_hh_l0']
                state_new[k] = torch.cat([v1, v2], 1).permute(1, 0)
            elif k == 'oSpatialNetx6_v1_ref1.0.tconvffn.all_gate_bias':
                v1 = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.mamba_2.lstm2.bias_ih_l0']
                v2 = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.mamba_2.lstm2.bias_hh_l0']
                state_new[k] = v1 + v2
            elif k == 'oSpatialNetx6_v1_ref1.0.tconvffn.out_weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.mamba_2.linear.weight'].permute(1, 0)
                # print(state_new[k])
            elif k == 'oSpatialNetx6_v1_ref1.0.tconvffn.out_bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.0.mamba_2.linear.bias']

            elif k == 'oSpatialNetx6_v1_ref1.1.fconv1.0.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.fconv1.0.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_ref1.1.fconv1.0.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.fconv1.0.bias'].unsqueeze(0)
                # print(state_new[k])

            # elif k == 'oSpatialNetx6_v1_ref1.1.fconv1.1.bias':
            #     state_new[k] = state_nonstream[]
            elif k == 'oSpatialNetx6_v1_ref1.1.fconv1.1.conv.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.fconv1.1.weight'].unsqueeze(2)
            elif k == 'oSpatialNetx6_v1_ref1.1.fconv1.1.conv.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.fconv1.1.bias']
            elif k == 'oSpatialNetx6_v1_ref1.1.fconv1.2.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.fconv1.2.weight']
            elif k == 'oSpatialNetx6_v1_ref1.1.norm_full.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.norm_full.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_ref1.1.norm_full.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.norm_full.bias'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_ref1.1.squeeze.0.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.squeeze.0.weight'].unsqueeze(-1)
            elif k == 'oSpatialNetx6_v1_ref1.1.squeeze.0.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.squeeze.0.bias']
            elif k == 'oSpatialNetx6_v1_ref1.1.full.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.full.weight']
            elif k == 'oSpatialNetx6_v1_ref1.1.full.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.full.bias'].unsqueeze(-1)
            elif k == 'oSpatialNetx6_v1_ref1.1.unsqueeze.0.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.unsqueeze.0.weight'].unsqueeze(-1)
            elif k == 'oSpatialNetx6_v1_ref1.1.unsqueeze.0.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.unsqueeze.0.bias']
            elif k == 'oSpatialNetx6_v1_ref1.1.fconv2.0.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.fconv2.0.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_ref1.1.fconv2.0.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.fconv2.0.bias'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_ref1.1.fconv2.1.conv.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.fconv2.1.weight'].unsqueeze(2)
            elif k == 'oSpatialNetx6_v1_ref1.1.fconv2.1.conv.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.fconv2.1.bias']
            elif k == 'oSpatialNetx6_v1_ref1.1.fconv2.2.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.fconv2.2.weight']
            elif k == 'oSpatialNetx6_v1_ref1.1.norm_mhsa.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.norm_1.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_ref1.1.norm_mhsa.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.norm_1.bias'].unsqueeze(0)

            elif k == 'oSpatialNetx6_v1_ref1.1.mhsa.all_gate_weight':  ####
                v1 = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.mamba_1.lstm2.weight_ih_l0']
                v2 = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.mamba_1.lstm2.weight_hh_l0']
                state_new[k] = torch.cat([v1, v2], 1).permute(1, 0)
            elif k == 'oSpatialNetx6_v1_ref1.1.mhsa.all_gate_bias':
                v1 = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.mamba_1.lstm2.bias_ih_l0']
                v2 = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.mamba_1.lstm2.bias_hh_l0']
                state_new[k] = v1 + v2
            elif k == 'oSpatialNetx6_v1_ref1.1.mhsa.out_weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.mamba_1.linear.weight'].permute(1, 0)
                # print(state_new[k])
            elif k == 'oSpatialNetx6_v1_ref1.1.mhsa.out_bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.mamba_1.linear.bias']



            elif k == 'oSpatialNetx6_v1_ref1.1.norm_tconvffn.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.norm_2.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_ref1.1.norm_tconvffn.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.norm_2.bias'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_ref1.1.tconvffn.all_gate_weight':  ####
                v1 = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.mamba_2.lstm2.weight_ih_l0']
                v2 = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.mamba_2.lstm2.weight_hh_l0']
                state_new[k] = torch.cat([v1, v2], 1).permute(1, 0)
            elif k == 'oSpatialNetx6_v1_ref1.1.tconvffn.all_gate_bias':
                v1 = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.mamba_2.lstm2.bias_ih_l0']
                v2 = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.mamba_2.lstm2.bias_hh_l0']
                state_new[k] = v1 + v2
            elif k == 'oSpatialNetx6_v1_ref1.1.tconvffn.out_weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.mamba_2.linear.weight'].permute(1, 0)
                # print(state_new[k])
            elif k == 'oSpatialNetx6_v1_ref1.1.tconvffn.out_bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_ref1.layers.1.mamba_2.linear.bias']


            # oSpatialNetx6_v1_0
            elif k == 'oSpatialNetx6_v1_0.0.fconv1.0.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.fconv1.0.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_0.0.fconv1.0.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.fconv1.0.bias'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_0.0.fconv1.1.conv.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.fconv1.1.weight'].unsqueeze(2)
            elif k == 'oSpatialNetx6_v1_0.0.fconv1.1.conv.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.fconv1.1.bias']
            elif k == 'oSpatialNetx6_v1_0.0.fconv1.2.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.fconv1.2.weight']
            elif k == 'oSpatialNetx6_v1_0.0.norm_full.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.norm_full.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_0.0.norm_full.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.norm_full.bias'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_0.0.squeeze.0.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.squeeze.0.weight'].unsqueeze(-1)
            elif k == 'oSpatialNetx6_v1_0.0.squeeze.0.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.squeeze.0.bias']
            elif k == 'oSpatialNetx6_v1_0.0.full.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.full.weight']
            elif k == 'oSpatialNetx6_v1_0.0.full.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.full.bias'].unsqueeze(-1)
            elif k == 'oSpatialNetx6_v1_0.0.unsqueeze.0.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.unsqueeze.0.weight'].unsqueeze(-1)
            elif k == 'oSpatialNetx6_v1_0.0.unsqueeze.0.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.unsqueeze.0.bias']
            elif k == 'oSpatialNetx6_v1_0.0.fconv2.0.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.fconv2.0.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_0.0.fconv2.0.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.fconv2.0.bias'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_0.0.fconv2.1.conv.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.fconv2.1.weight'].unsqueeze(2)
            elif k == 'oSpatialNetx6_v1_0.0.fconv2.1.conv.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.fconv2.1.bias']
            elif k == 'oSpatialNetx6_v1_0.0.fconv2.2.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.fconv2.2.weight']
            elif k == 'oSpatialNetx6_v1_0.0.norm_mhsa.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.norm_1.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_0.0.norm_mhsa.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.norm_1.bias'].unsqueeze(0)

            elif k == 'oSpatialNetx6_v1_0.0.mhsa.all_gate_weight':  ####
                v1 = state_nonstream['oSpatialNetx6_v1_0.layers.0.mamba_1.lstm2.weight_ih_l0']
                v2 = state_nonstream['oSpatialNetx6_v1_0.layers.0.mamba_1.lstm2.weight_hh_l0']
                state_new[k] = torch.cat([v1, v2], 1).permute(1, 0)
            elif k == 'oSpatialNetx6_v1_0.0.mhsa.all_gate_bias':
                v1 = state_nonstream['oSpatialNetx6_v1_0.layers.0.mamba_1.lstm2.bias_ih_l0']
                v2 = state_nonstream['oSpatialNetx6_v1_0.layers.0.mamba_1.lstm2.bias_hh_l0']
                state_new[k] = v1 + v2
            elif k == 'oSpatialNetx6_v1_0.0.mhsa.out_weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.mamba_1.linear.weight'].permute(1, 0)
                # print(state_new[k])
            elif k == 'oSpatialNetx6_v1_0.0.mhsa.out_bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.mamba_1.linear.bias']
            elif k == 'oSpatialNetx6_v1_0.0.norm_tconvffn.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.norm_2.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_0.0.norm_tconvffn.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.norm_2.bias'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_0.0.tconvffn.all_gate_weight':  ####
                v1 = state_nonstream['oSpatialNetx6_v1_0.layers.0.mamba_2.lstm2.weight_ih_l0']
                v2 = state_nonstream['oSpatialNetx6_v1_0.layers.0.mamba_2.lstm2.weight_hh_l0']
                state_new[k] = torch.cat([v1, v2], 1).permute(1, 0)
            elif k == 'oSpatialNetx6_v1_0.0.tconvffn.all_gate_bias':
                v1 = state_nonstream['oSpatialNetx6_v1_0.layers.0.mamba_2.lstm2.bias_ih_l0']
                v2 = state_nonstream['oSpatialNetx6_v1_0.layers.0.mamba_2.lstm2.bias_hh_l0']
                state_new[k] = v1 + v2
            elif k == 'oSpatialNetx6_v1_0.0.tconvffn.out_weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.mamba_2.linear.weight'].permute(1, 0)
                # print(state_new[k])
            elif k == 'oSpatialNetx6_v1_0.0.tconvffn.out_bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.0.mamba_2.linear.bias']

            elif k == 'oSpatialNetx6_v1_0.1.fconv1.0.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.fconv1.0.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_0.1.fconv1.0.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.fconv1.0.bias'].unsqueeze(0)
                # print(state_new[k])

            # elif k == 'oSpatialNetx6_v1_0.1.fconv1.1.bias':
            #     state_new[k] = state_nonstream[]
            elif k == 'oSpatialNetx6_v1_0.1.fconv1.1.conv.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.fconv1.1.weight'].unsqueeze(2)
            elif k == 'oSpatialNetx6_v1_0.1.fconv1.1.conv.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.fconv1.1.bias']
            elif k == 'oSpatialNetx6_v1_0.1.fconv1.2.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.fconv1.2.weight']
            elif k == 'oSpatialNetx6_v1_0.1.norm_full.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.norm_full.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_0.1.norm_full.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.norm_full.bias'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_0.1.squeeze.0.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.squeeze.0.weight'].unsqueeze(-1)
            elif k == 'oSpatialNetx6_v1_0.1.squeeze.0.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.squeeze.0.bias']
            elif k == 'oSpatialNetx6_v1_0.1.full.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.full.weight']
            elif k == 'oSpatialNetx6_v1_0.1.full.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.full.bias'].unsqueeze(-1)
            elif k == 'oSpatialNetx6_v1_0.1.unsqueeze.0.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.unsqueeze.0.weight'].unsqueeze(-1)
            elif k == 'oSpatialNetx6_v1_0.1.unsqueeze.0.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.unsqueeze.0.bias']
            elif k == 'oSpatialNetx6_v1_0.1.fconv2.0.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.fconv2.0.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_0.1.fconv2.0.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.fconv2.0.bias'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_0.1.fconv2.1.conv.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.fconv2.1.weight'].unsqueeze(2)
            elif k == 'oSpatialNetx6_v1_0.1.fconv2.1.conv.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.fconv2.1.bias']
            elif k == 'oSpatialNetx6_v1_0.1.fconv2.2.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.fconv2.2.weight']
            elif k == 'oSpatialNetx6_v1_0.1.norm_mhsa.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.norm_1.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_0.1.norm_mhsa.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.norm_1.bias'].unsqueeze(0)

            elif k == 'oSpatialNetx6_v1_0.1.mhsa.all_gate_weight':  ####
                v1 = state_nonstream['oSpatialNetx6_v1_0.layers.1.mamba_1.lstm2.weight_ih_l0']
                v2 = state_nonstream['oSpatialNetx6_v1_0.layers.1.mamba_1.lstm2.weight_hh_l0']
                state_new[k] = torch.cat([v1, v2], 1).permute(1, 0)
            elif k == 'oSpatialNetx6_v1_0.1.mhsa.all_gate_bias':
                v1 = state_nonstream['oSpatialNetx6_v1_0.layers.1.mamba_1.lstm2.bias_ih_l0']
                v2 = state_nonstream['oSpatialNetx6_v1_0.layers.1.mamba_1.lstm2.bias_hh_l0']
                state_new[k] = v1 + v2
            elif k == 'oSpatialNetx6_v1_0.1.mhsa.out_weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.mamba_1.linear.weight'].permute(1, 0)
                # print(state_new[k])
            elif k == 'oSpatialNetx6_v1_0.1.mhsa.out_bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.mamba_1.linear.bias']



            elif k == 'oSpatialNetx6_v1_0.1.norm_tconvffn.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.norm_2.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_0.1.norm_tconvffn.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.norm_2.bias'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v1_0.1.tconvffn.all_gate_weight':  ####
                v1 = state_nonstream['oSpatialNetx6_v1_0.layers.1.mamba_2.lstm2.weight_ih_l0']
                v2 = state_nonstream['oSpatialNetx6_v1_0.layers.1.mamba_2.lstm2.weight_hh_l0']
                state_new[k] = torch.cat([v1, v2], 1).permute(1, 0)
            elif k == 'oSpatialNetx6_v1_0.1.tconvffn.all_gate_bias':
                v1 = state_nonstream['oSpatialNetx6_v1_0.layers.1.mamba_2.lstm2.bias_ih_l0']
                v2 = state_nonstream['oSpatialNetx6_v1_0.layers.1.mamba_2.lstm2.bias_hh_l0']
                state_new[k] = v1 + v2
            elif k == 'oSpatialNetx6_v1_0.1.tconvffn.out_weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.mamba_2.linear.weight'].permute(1, 0)
                # print(state_new[k])
            elif k == 'oSpatialNetx6_v1_0.1.tconvffn.out_bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v1_0.layers.1.mamba_2.linear.bias']



            # oSpatialNetx6_v2
            elif k == 'oSpatialNetx6_v2.0.fconv1.0.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.fconv1.0.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v2.0.fconv1.0.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.fconv1.0.bias'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v2.0.fconv1.1.conv.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.fconv1.1.weight'].unsqueeze(2)
            elif k == 'oSpatialNetx6_v2.0.fconv1.1.conv.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.fconv1.1.bias']
            elif k == 'oSpatialNetx6_v2.0.fconv1.2.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.fconv1.2.weight']
            elif k == 'oSpatialNetx6_v2.0.norm_full.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.norm_full.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v2.0.norm_full.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.norm_full.bias'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v2.0.squeeze.0.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.squeeze.0.weight'].unsqueeze(-1)
            elif k == 'oSpatialNetx6_v2.0.squeeze.0.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.squeeze.0.bias']
            elif k == 'oSpatialNetx6_v2.0.full.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.full.weight']
            elif k == 'oSpatialNetx6_v2.0.full.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.full.bias'].unsqueeze(-1)
            elif k == 'oSpatialNetx6_v2.0.unsqueeze.0.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.unsqueeze.0.weight'].unsqueeze(-1)
            elif k == 'oSpatialNetx6_v2.0.unsqueeze.0.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.unsqueeze.0.bias']
            elif k == 'oSpatialNetx6_v2.0.fconv2.0.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.fconv2.0.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v2.0.fconv2.0.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.fconv2.0.bias'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v2.0.fconv2.1.conv.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.fconv2.1.weight'].unsqueeze(2)
            elif k == 'oSpatialNetx6_v2.0.fconv2.1.conv.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.fconv2.1.bias']
            elif k == 'oSpatialNetx6_v2.0.fconv2.2.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.fconv2.2.weight']
            elif k == 'oSpatialNetx6_v2.0.norm_mhsa.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.norm_1.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v2.0.norm_mhsa.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.norm_1.bias'].unsqueeze(0)

            elif k == 'oSpatialNetx6_v2.0.mhsa.all_gate_weight':  ####
                v1 = state_nonstream['oSpatialNetx6_v2.layers.0.mamba_1.lstm2.weight_ih_l0']
                v2 = state_nonstream['oSpatialNetx6_v2.layers.0.mamba_1.lstm2.weight_hh_l0']
                state_new[k] = torch.cat([v1, v2], 1).permute(1, 0)
            elif k == 'oSpatialNetx6_v2.0.mhsa.all_gate_bias':
                v1 = state_nonstream['oSpatialNetx6_v2.layers.0.mamba_1.lstm2.bias_ih_l0']
                v2 = state_nonstream['oSpatialNetx6_v2.layers.0.mamba_1.lstm2.bias_hh_l0']
                state_new[k] = v1 + v2
            elif k == 'oSpatialNetx6_v2.0.mhsa.out_weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.mamba_1.linear.weight'].permute(1, 0)
                # print(state_new[k])
            elif k == 'oSpatialNetx6_v2.0.mhsa.out_bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.mamba_1.linear.bias']
            elif k == 'oSpatialNetx6_v2.0.norm_tconvffn.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.norm_2.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v2.0.norm_tconvffn.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.norm_2.bias'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v2.0.tconvffn.all_gate_weight':  ####
                v1 = state_nonstream['oSpatialNetx6_v2.layers.0.mamba_2.lstm2.weight_ih_l0']
                v2 = state_nonstream['oSpatialNetx6_v2.layers.0.mamba_2.lstm2.weight_hh_l0']
                state_new[k] = torch.cat([v1, v2], 1).permute(1, 0)
            elif k == 'oSpatialNetx6_v2.0.tconvffn.all_gate_bias':
                v1 = state_nonstream['oSpatialNetx6_v2.layers.0.mamba_2.lstm2.bias_ih_l0']
                v2 = state_nonstream['oSpatialNetx6_v2.layers.0.mamba_2.lstm2.bias_hh_l0']
                state_new[k] = v1 + v2
            elif k == 'oSpatialNetx6_v2.0.tconvffn.out_weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.mamba_2.linear.weight'].permute(1, 0)
                # print(state_new[k])
            elif k == 'oSpatialNetx6_v2.0.tconvffn.out_bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.0.mamba_2.linear.bias']

            elif k == 'oSpatialNetx6_v2.1.fconv1.0.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.fconv1.0.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v2.1.fconv1.0.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.fconv1.0.bias'].unsqueeze(0)
                # print(state_new[k])

            # elif k == 'oSpatialNetx6_v2.1.fconv1.1.bias':
            #     state_new[k] = state_nonstream[]
            elif k == 'oSpatialNetx6_v2.1.fconv1.1.conv.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.fconv1.1.weight'].unsqueeze(2)
            elif k == 'oSpatialNetx6_v2.1.fconv1.1.conv.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.fconv1.1.bias']
            elif k == 'oSpatialNetx6_v2.1.fconv1.2.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.fconv1.2.weight']
            elif k == 'oSpatialNetx6_v2.1.norm_full.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.norm_full.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v2.1.norm_full.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.norm_full.bias'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v2.1.squeeze.0.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.squeeze.0.weight'].unsqueeze(-1)
            elif k == 'oSpatialNetx6_v2.1.squeeze.0.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.squeeze.0.bias']
            elif k == 'oSpatialNetx6_v2.1.full.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.full.weight']
            elif k == 'oSpatialNetx6_v2.1.full.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.full.bias'].unsqueeze(-1)
            elif k == 'oSpatialNetx6_v2.1.unsqueeze.0.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.unsqueeze.0.weight'].unsqueeze(-1)
            elif k == 'oSpatialNetx6_v2.1.unsqueeze.0.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.unsqueeze.0.bias']
            elif k == 'oSpatialNetx6_v2.1.fconv2.0.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.fconv2.0.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v2.1.fconv2.0.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.fconv2.0.bias'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v2.1.fconv2.1.conv.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.fconv2.1.weight'].unsqueeze(2)
            elif k == 'oSpatialNetx6_v2.1.fconv2.1.conv.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.fconv2.1.bias']
            elif k == 'oSpatialNetx6_v2.1.fconv2.2.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.fconv2.2.weight']
            elif k == 'oSpatialNetx6_v2.1.norm_mhsa.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.norm_1.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v2.1.norm_mhsa.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.norm_1.bias'].unsqueeze(0)

            elif k == 'oSpatialNetx6_v2.1.mhsa.all_gate_weight':  ####
                v1 = state_nonstream['oSpatialNetx6_v2.layers.1.mamba_1.lstm2.weight_ih_l0']
                v2 = state_nonstream['oSpatialNetx6_v2.layers.1.mamba_1.lstm2.weight_hh_l0']
                state_new[k] = torch.cat([v1, v2], 1).permute(1, 0)
            elif k == 'oSpatialNetx6_v2.1.mhsa.all_gate_bias':
                v1 = state_nonstream['oSpatialNetx6_v2.layers.1.mamba_1.lstm2.bias_ih_l0']
                v2 = state_nonstream['oSpatialNetx6_v2.layers.1.mamba_1.lstm2.bias_hh_l0']
                state_new[k] = v1 + v2
            elif k == 'oSpatialNetx6_v2.1.mhsa.out_weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.mamba_1.linear.weight'].permute(1, 0)
                # print(state_new[k])
            elif k == 'oSpatialNetx6_v2.1.mhsa.out_bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.mamba_1.linear.bias']



            elif k == 'oSpatialNetx6_v2.1.norm_tconvffn.weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.norm_2.weight'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v2.1.norm_tconvffn.bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.norm_2.bias'].unsqueeze(0)
            elif k == 'oSpatialNetx6_v2.1.tconvffn.all_gate_weight':  ####
                v1 = state_nonstream['oSpatialNetx6_v2.layers.1.mamba_2.lstm2.weight_ih_l0']
                v2 = state_nonstream['oSpatialNetx6_v2.layers.1.mamba_2.lstm2.weight_hh_l0']
                state_new[k] = torch.cat([v1, v2], 1).permute(1, 0)
            elif k == 'oSpatialNetx6_v2.1.tconvffn.all_gate_bias':
                v1 = state_nonstream['oSpatialNetx6_v2.layers.1.mamba_2.lstm2.bias_ih_l0']
                v2 = state_nonstream['oSpatialNetx6_v2.layers.1.mamba_2.lstm2.bias_hh_l0']
                state_new[k] = v1 + v2
            elif k == 'oSpatialNetx6_v2.1.tconvffn.out_weight':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.mamba_2.linear.weight'].permute(1, 0)
                # print(state_new[k])
            elif k == 'oSpatialNetx6_v2.1.tconvffn.out_bias':
                state_new[k] = state_nonstream['oSpatialNetx6_v2.layers.1.mamba_2.linear.bias']





            elif k == 'time_decompress.decompress.weight':
                state_new[k] = state_nonstream['time_compress.decompress.weight']
            elif k == 'res_proj.weight':
                state_new[k] = state_nonstream['res_proj.weight']
            elif k == 'res_proj.bias':
                state_new[k] = state_nonstream['res_proj.bias']
            # elif k == 'linear_proj.weight':
            #     state_new[k] = 100.0 * state_nonstream['linear.weight']
            # elif k == 'linear_proj.bias':
            #     state_new[k] = 0.0 * state_nonstream['linear.bias']
            elif k == 'linear_proj.weight':
                state_new[k] = state_nonstream['linear.weight']
            elif k == 'linear_proj.bias':
                state_new[k] = state_nonstream['linear.bias']
            # elif k == 'linear_proj.weight':
            #     state_new[k] = 100.0 * state_nonstream['linear.weight']
            # elif k == 'linear_proj.bias':
            #     state_new[k] = 100.0 * state_nonstream['linear.bias']


            # freq-compress
            elif 'freq_compress' in k :
                # print(k)
                state_new[k] = state_nonstream[k.replace('freq_compress','bandsplit')]
            elif 'freq_decompress' in k :
                state_new[k] = state_nonstream[k.replace('freq_decompress','bandmerge')]


            elif k == 'fb.fconv1.0.weight':
                state_new[k] = state_nonstream['oSpatialNet_raw.fconv1.0.weight'].unsqueeze(0)
            elif k == 'fb.fconv1.0.bias':
                state_new[k] = state_nonstream['oSpatialNet_raw.fconv1.0.bias'].unsqueeze(0)
            elif k == 'fb.fconv1.1.conv.weight':
                state_new[k] = state_nonstream['oSpatialNet_raw.fconv1.1.weight'].unsqueeze(2)
            elif k == 'fb.fconv1.1.conv.bias':
                state_new[k] = state_nonstream['oSpatialNet_raw.fconv1.1.bias']
            elif k == 'fb.fconv1.2.weight':
                state_new[k] = state_nonstream['oSpatialNet_raw.fconv1.2.weight']
            elif k == 'fb.norm_full.weight':
                state_new[k] = state_nonstream['oSpatialNet_raw.norm_full.weight'].unsqueeze(0)
            elif k == 'fb.norm_full.bias':
                state_new[k] = state_nonstream['oSpatialNet_raw.norm_full.bias'].unsqueeze(0)
            elif k == 'fb.squeeze.0.weight':
                state_new[k] = state_nonstream['oSpatialNet_raw.squeeze.0.weight'].unsqueeze(-1)
            elif k == 'fb.squeeze.0.bias':
                state_new[k] = state_nonstream['oSpatialNet_raw.squeeze.0.bias']
            elif k == 'fb.full.weight':
                state_new[k] = state_nonstream['oSpatialNet_raw.full.weight']
            elif k == 'fb.full.bias':
                state_new[k] = state_nonstream['oSpatialNet_raw.full.bias'].unsqueeze(1)
            elif k == 'fb.unsqueeze.0.weight':
                state_new[k] = state_nonstream['oSpatialNet_raw.unsqueeze.0.weight'].unsqueeze(-1)
            elif k == 'fb.unsqueeze.0.bias':
                state_new[k] = state_nonstream['oSpatialNet_raw.unsqueeze.0.bias']
            elif k == 'fb.fconv2.0.weight':
                state_new[k] = state_nonstream['oSpatialNet_raw.fconv2.0.weight'].unsqueeze(0)
            elif k == 'fb.fconv2.0.bias':
                state_new[k] = state_nonstream['oSpatialNet_raw.fconv2.0.bias'].unsqueeze(0)
            elif k == 'fb.fconv2.1.conv.weight':
                state_new[k] = state_nonstream['oSpatialNet_raw.fconv2.1.weight'].unsqueeze(2)
            elif k == 'fb.fconv2.1.conv.bias':
                state_new[k] = state_nonstream['oSpatialNet_raw.fconv2.1.bias']
            elif k == 'fb.fconv2.2.weight':
                state_new[k] = state_nonstream['oSpatialNet_raw.fconv2.2.weight']
            elif k == 'fb.norm_mhsa.weight':
                state_new[k] = state_nonstream['oSpatialNet_raw.norm_1.weight'].unsqueeze(0)
            elif k == 'fb.norm_mhsa.bias':
                state_new[k] = state_nonstream['oSpatialNet_raw.norm_1.bias'].unsqueeze(0)

            elif k == 'fb.mhsa.all_gate_weight':  ####
                v1 = state_nonstream['oSpatialNet_raw.mamba_1.lstm2.weight_ih_l0']
                v2 = state_nonstream['oSpatialNet_raw.mamba_1.lstm2.weight_hh_l0']
                state_new[k] = torch.cat([v1, v2], 1).permute(1, 0)
            elif k == 'fb.mhsa.all_gate_bias':
                v1 = state_nonstream['oSpatialNet_raw.mamba_1.lstm2.bias_ih_l0']
                v2 = state_nonstream['oSpatialNet_raw.mamba_1.lstm2.bias_hh_l0']
                state_new[k] = v1 + v2
            elif k == 'fb.mhsa.out_weight':
                state_new[k] = state_nonstream['oSpatialNet_raw.mamba_1.linear.weight'].permute(1, 0)
                # print(state_new[k])
            elif k == 'fb.mhsa.out_bias':
                state_new[k] = state_nonstream['oSpatialNet_raw.mamba_1.linear.bias']

            # else:
            #     print(k)
            # ^V^1
            state_new[f'fb.conv_gate.weight'] = state_nonstream[f'oSpatialNet_raw.conv_gate.weight']
            state_new[f'fb.conv_gate.bias'] = state_nonstream[f'oSpatialNet_raw.conv_gate.bias']
            state_new[f'fb.conv_input.weight'] = state_nonstream[f'oSpatialNet_raw.conv_input.weight']
            state_new[f'fb.conv_input.bias'] = state_nonstream[f'oSpatialNet_raw.conv_input.bias']
            state_new[f'fb.conv.weight'] = state_nonstream[f'oSpatialNet_raw.conv.weight']
            state_new[f'fb.conv.bias'] = state_nonstream[f'oSpatialNet_raw.conv.bias']
            # encoder ln ^V^1
            state_new[f'fb.LN0.LN.weight'] = state_nonstream[f'oSpatialNet_raw.LN0.LN.weight'].reshape(1, -1)
            state_new[f'fb.LN0.LN.bias'] = state_nonstream[f'oSpatialNet_raw.LN0.LN.bias'].reshape(1, -1)
            state_new[f'fb.LN1.LN.weight'] = state_nonstream[f'oSpatialNet_raw.LN1.LN.weight'].reshape(1, -1)
            state_new[f'fb.LN1.LN.bias'] = state_nonstream[f'oSpatialNet_raw.LN1.LN.bias'].reshape(1, -1)
            state_new[f'fb.LN2.LN.weight'] = state_nonstream[f'oSpatialNet_raw.LN2.LN.weight'].reshape(1, -1)
            state_new[f'fb.LN2.LN.bias'] = state_nonstream[f'oSpatialNet_raw.LN2.LN.bias'].reshape(1, -1)
            # encoder tfconv
            state_new[f'fb.ceps_unit.conv_f.weight'] = state_nonstream[f'oSpatialNet_raw.ceps_unit.conv_f.weight']
            state_new[f'fb.ceps_unit.conv_f.bias'] = state_nonstream[f'oSpatialNet_raw.ceps_unit.conv_f.bias']
            state_new[f'fb.ceps_unit.conv_t.weight'] = state_nonstream[f'oSpatialNet_raw.ceps_unit.conv_t.weight']
            state_new[f'fb.ceps_unit.conv_t.bias'] = state_nonstream[f'oSpatialNet_raw.ceps_unit.conv_t.bias']
            state_new[f'fb.ceps_unit.LN.LN.weight'] = state_nonstream[f'oSpatialNet_raw.ceps_unit.LN.LN.weight'].reshape(1, -1)
            state_new[f'fb.ceps_unit.LN.LN.bias'] = state_nonstream[f'oSpatialNet_raw.ceps_unit.LN.LN.bias'].reshape(1, -1)
            state_new[f'fb.ceps_unit.f_LN.weight'] = state_nonstream[f'oSpatialNet_raw.ceps_unit.f_LN.weight'].reshape(1, -1)
            state_new[f'fb.ceps_unit.f_LN.bias'] = state_nonstream[f'oSpatialNet_raw.ceps_unit.f_LN.bias'].reshape(1, -1)
            state_new[f'fb.ceps_unit.k_conv.weight'] = state_nonstream[f'oSpatialNet_raw.ceps_unit.k_conv.weight']
            state_new[f'fb.ceps_unit.k_conv.bias'] = state_nonstream[f'oSpatialNet_raw.ceps_unit.k_conv.bias']
            state_new[f'fb.ceps_unit.v_conv.weight'] = state_nonstream[f'oSpatialNet_raw.ceps_unit.v_conv.weight']
            state_new[f'fb.ceps_unit.v_conv.bias'] = state_nonstream[f'oSpatialNet_raw.ceps_unit.v_conv.bias']
            state_new[f'fb.ceps_unit.h_conv.weight'] = state_nonstream[f'oSpatialNet_raw.ceps_unit.h_conv.weight']
            state_new[f'fb.ceps_unit.h_conv.bias'] = state_nonstream[f'oSpatialNet_raw.ceps_unit.h_conv.bias']
            state_new[f'fb.ceps_unit.out_conv.weight'] = state_nonstream[f'oSpatialNet_raw.ceps_unit.out_conv.weight']
            state_new[f'fb.ceps_unit.out_conv.bias'] = state_nonstream[f'oSpatialNet_raw.ceps_unit.out_conv.bias']
            state_new[f'fb.ceps_unit.linear_Q1.weight'] = state_nonstream[f'oSpatialNet_raw.ceps_unit.linear_Q1.weight']
            state_new[f'fb.ceps_unit.split_conv.weight'] = state_nonstream[f'oSpatialNet_raw.ceps_unit.split_conv.weight']
            state_new[f'fb.ceps_unit.split_conv.bias'] = state_nonstream[f'oSpatialNet_raw.ceps_unit.split_conv.bias']
            state_new[f'fb.ceps_unit.inter_conv.weight'] = state_nonstream[f'oSpatialNet_raw.ceps_unit.inter_conv.weight']
            state_new[f'fb.ceps_unit.inter_conv.bias'] = state_nonstream[f'oSpatialNet_raw.ceps_unit.inter_conv.bias']
            state_new[f'fb.ceps_unit.linear_Q2.weight'] = state_nonstream[f'oSpatialNet_raw.ceps_unit.linear_Q2.weight']



            # encoder
            state_new[f'oSpatialNetx6_v1_ref1_encoder.conv.weight'] = state_nonstream[f'oSpatialNetx6_v1_ref1.encoder.weight'].unsqueeze(-1)
            state_new[f'oSpatialNetx6_v1_ref1_encoder.conv.bias'] = state_nonstream[f'oSpatialNetx6_v1_ref1.encoder.bias']

            state_new[f'encoder_1.conv.weight'] = state_nonstream[f'oSpatialNetx6_v1_0.encoder.weight'].unsqueeze(-1)
            state_new[f'encoder_1.conv.bias'] = state_nonstream[f'oSpatialNetx6_v1_0.encoder.bias']

            state_new[f'encoder_2.conv.weight'] = state_nonstream[f'oSpatialNetx6_v2.encoder.weight'].unsqueeze(-1)
            state_new[f'encoder_2.conv.bias'] = state_nonstream[f'oSpatialNetx6_v2.encoder.bias']



    return state_new

# net1
def build_hfdual_model():
    model2 = CompressedoSpatialNetMappingOnnx(
        lookahead=0,
        in_dim=2,
        hidden_dim=48,
        nfreq=256,
        out_dim=2,
        freq_cmps_rate=2,
        time_cmps_rate=2
    )

    # state_dict = torch.load('/AudioData1/l00894106/output/pnr_handfree_out/model_save/epoch59_20260107_SpatialNetqy_InternalEmbv6v3v3_voxcelebonly_bs4_base.tar')['model']
    # state_dict = torch.load('/AudioData1/l00894106/output/pnr_handfree_out/model_save/epoch83_20260107_SpatialNetqy_InternalEmbv6v3v3_voxcelebonly_bs4_base.tar')['model']
    # state_dict = torch.load('/AudioData1/l00894106/output/pnr_handfree_out/model_save/epoch100_20260130_SpatialNetqy_InternalEmbv6v3v3_voxceleb_ears_bs4_lr1ef6_step4000_loss20p1_ep83ft.tar')['model']  # 备选
    # state_dict = torch.load('/AudioData1/l00894106/output/pnr_handfree_out/model_save/epoch93_20260302_SpatialNetqy_InternalEmbv6v3v3_voxceleb_ears_bs4_lr1ef5_step4000_loss20p1_len10s_spkturn_fp16_ep83ft.tar')['model']
    state_dict = torch.load(r"saved_model/CompressedoSpatialNetLSTMMappingBandSplit6CFB_pnr_v6v3v3_0422/epoch96_snapshot.tar",weights_only=False, map_location=torch.device('cpu'))['model']


    state_dict_woembedder = {}
    for key, value in state_dict.items():
        if ("stft_obj" not in key):
            if ("_ref" not in key):
                state_dict_woembedder[key] = value
            else:
                if "oSpatialNetx6_v1_ref1." in key:
                    state_dict_woembedder[key] = value
            # print(key)
    stat_dict_ref = build_hfdual_model_wounitnorm_ref_returnstat()
    stat_dict_ref_new = {}
    for key, value in stat_dict_ref.items():
        new_key = "spnet_ref." + key
        stat_dict_ref_new[new_key] = value
        # print(new_key)
    stat_all =  {**stat_dict_ref_new, **state_dict_woembedder}
    state_dict_new = conver_state(model2.state_dict(),stat_all)

    model2.load_state_dict(state_dict_new)

    return model2.eval()
def as_real(x):
    if torch.is_complex(x):
        # [x+yi] ->[[x],[y]]
        return torch.view_as_real(x)
    return x


import math


# ========== FROM FILE: SpatialnetMaskProj_Df_2frame_120ms_2micaec_20260324_static.py ==========

seed_value = 42
torch.manual_seed(seed_value)
from torch import nn
import os

import numpy as np

class model_spnet_df(nn.Module):
    def __init__(self, net1):
        super().__init__()
        self.net1 = net1
        # self.net2 = net2

    def forward(self, x, x_delay4, x_delay8, x_delay12, emb,
                enc_state1_in_ref, conv_state0_in_ref, ssm_state0_in_ref, conv_state1_in_ref, ssm_state1_in_ref,
                conv_statex6_0_0_in_ref, ssm_statex6_0_0_in_ref, conv_statex6_0_1_in_ref, ssm_statex6_0_1_in_ref,
                conv_statex6_1_0_in_ref, ssm_statex6_1_0_in_ref, conv_statex6_1_1_in_ref, ssm_statex6_1_1_in_ref,
                enc_state_in_3,
                conv_statex6_0_0_in_refpath, ssm_statex6_0_0_in_refpath, conv_statex6_0_1_in_refpath, ssm_statex6_0_1_in_refpath,
                conv_statex6_1_0_in_refpath, ssm_statex6_1_0_in_refpath, conv_statex6_1_1_in_refpath, ssm_statex6_1_1_in_refpath,
                u_unit_norm1, u_unit_norm2, u_unit_norm3, u_unit_norm4,
                enc_state1_in, enc_state2_in,
                conv_state0_in, ssm_state0_in, conv_state1_in, ssm_state1_in,
                f2conv_state0_in, f2ssm_state0_in, f2conv_state1_in, f2ssm_state1_in,
                conv_statex6_0_0_in, ssm_statex6_0_0_in, conv_statex6_0_1_in, ssm_statex6_0_1_in,
                conv_statex6_1_0_in, ssm_statex6_1_0_in, conv_statex6_1_1_in, ssm_statex6_1_1_in,
                conv_statex6_2_0_in, ssm_statex6_2_0_in, conv_statex6_2_1_in, ssm_statex6_2_1_in,
                conv_statex6_3_0_in, ssm_statex6_3_0_in, conv_statex6_3_1_in, ssm_statex6_3_1_in,
                fb0conv_state0_in):
        # 直接使用 x_delay12 替换 aec_out
        # aec_out = x_delay12

        with torch.no_grad():
            zz, enc_state1_out_ref, conv_state0_out_ref, ssm_state0_out_ref, conv_state1_out_ref, ssm_state1_out_ref, \
            conv_statex6_0_0_out_ref, ssm_statex6_0_0_out_ref, conv_statex6_0_1_out_ref, ssm_statex6_0_1_out_ref, \
            conv_statex6_1_0_out_ref, ssm_statex6_1_0_out_ref, conv_statex6_1_1_out_ref, ssm_statex6_1_1_out_ref, \
            enc_state_out_3, \
            conv_statex6_0_0_out_refpath, ssm_statex6_0_0_out_refpath, conv_statex6_0_1_out_refpath, ssm_statex6_0_1_out_refpath, \
            conv_statex6_1_0_out_refpath, ssm_statex6_1_0_out_refpath, conv_statex6_1_1_out_refpath, ssm_statex6_1_1_out_refpath, \
            u_unit_norm1, u_unit_norm2, u_unit_norm3, u_unit_norm4, \
            enc_state1_out, enc_state2_out, \
            Xconv_state0_out, Xssm_state0_out, Xconv_state1_out, Xssm_state1_out, \
            f2Xconv_state0_out, f2Xssm_state0_out, f2Xconv_state1_out, f2Xssm_state1_out, \
            conv_statex6_0_0_out, ssm_statex6_0_0_out, conv_statex6_0_1_out, ssm_statex6_0_1_out, \
            conv_statex6_1_0_out, ssm_statex6_1_0_out, conv_statex6_1_1_out, ssm_statex6_1_1_out, \
            conv_statex6_2_0_out, ssm_statex6_2_0_out, conv_statex6_2_1_out, ssm_statex6_2_1_out, \
            conv_statex6_3_0_out, ssm_statex6_3_0_out, conv_statex6_3_1_out, ssm_statex6_3_1_out, \
            fb0conv_state0_out = self.net1(x, x_delay4, x_delay8, x_delay12, emb,
                enc_state1_in_ref, conv_state0_in_ref, ssm_state0_in_ref, conv_state1_in_ref, ssm_state1_in_ref,
                conv_statex6_0_0_in_ref, ssm_statex6_0_0_in_ref, conv_statex6_0_1_in_ref, ssm_statex6_0_1_in_ref,
                conv_statex6_1_0_in_ref, ssm_statex6_1_0_in_ref, conv_statex6_1_1_in_ref, ssm_statex6_1_1_in_ref,
                enc_state_in_3,
                conv_statex6_0_0_in_refpath, ssm_statex6_0_0_in_refpath, conv_statex6_0_1_in_refpath, ssm_statex6_0_1_in_refpath,
                conv_statex6_1_0_in_refpath, ssm_statex6_1_0_in_refpath, conv_statex6_1_1_in_refpath, ssm_statex6_1_1_in_refpath,
                u_unit_norm1, u_unit_norm2, u_unit_norm3, u_unit_norm4,
                enc_state1_in, enc_state2_in,
                conv_state0_in, ssm_state0_in, conv_state1_in, ssm_state1_in,
                f2conv_state0_in, f2ssm_state0_in, f2conv_state1_in, f2ssm_state1_in,
                conv_statex6_0_0_in, ssm_statex6_0_0_in, conv_statex6_0_1_in, ssm_statex6_0_1_in,
                conv_statex6_1_0_in, ssm_statex6_1_0_in, conv_statex6_1_1_in, ssm_statex6_1_1_in,
                conv_statex6_2_0_in, ssm_statex6_2_0_in, conv_statex6_2_1_in, ssm_statex6_2_1_in,
                conv_statex6_3_0_in, ssm_statex6_3_0_in, conv_statex6_3_1_in, ssm_statex6_3_1_in,
                fb0conv_state0_in)
        # print(f"net1 = {fb0conv_state0_out}")
        pnr_1st = x[:, 0:2, :, :-1] * zz

        relist = [ pnr_1st]
        relist.extend([enc_state1_out_ref, conv_state0_out_ref, ssm_state0_out_ref, conv_state1_out_ref, ssm_state1_out_ref,
                       conv_statex6_0_0_out_ref, ssm_statex6_0_0_out_ref, conv_statex6_0_1_out_ref, ssm_statex6_0_1_out_ref,
                       conv_statex6_1_0_out_ref, ssm_statex6_1_0_out_ref, conv_statex6_1_1_out_ref, ssm_statex6_1_1_out_ref,
                       enc_state_out_3,
                       conv_statex6_0_0_out_refpath, ssm_statex6_0_0_out_refpath, conv_statex6_0_1_out_refpath, ssm_statex6_0_1_out_refpath,
                       conv_statex6_1_0_out_refpath, ssm_statex6_1_0_out_refpath, conv_statex6_1_1_out_refpath, ssm_statex6_1_1_out_refpath,
                       u_unit_norm1, u_unit_norm2, u_unit_norm3, u_unit_norm4,
                       enc_state1_out, enc_state2_out,
                       Xconv_state0_out, Xssm_state0_out, Xconv_state1_out, Xssm_state1_out,
                       f2Xconv_state0_out, f2Xssm_state0_out, f2Xconv_state1_out, f2Xssm_state1_out,
                       conv_statex6_0_0_out, ssm_statex6_0_0_out, conv_statex6_0_1_out, ssm_statex6_0_1_out,
                       conv_statex6_1_0_out, ssm_statex6_1_0_out, conv_statex6_1_1_out, ssm_statex6_1_1_out,
                       conv_statex6_2_0_out, ssm_statex6_2_0_out, conv_statex6_2_1_out, ssm_statex6_2_1_out,
                       conv_statex6_3_0_out, ssm_statex6_3_0_out, conv_statex6_3_1_out, ssm_statex6_3_1_out,
                       fb0conv_state0_out])
        # relist.extend(relist2[1:])

        return relist


class FP16IOWrapper(nn.Module):
    """输入 fp16 -> 内部 fp32 计算 -> 输出 fp16"""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, *args):
        # 仅浮点输入转 fp32（int/bool 保持）
        args = [a.float() if a.is_floating_point() else a for a in args]
        outs = self.model(*args)

        def to_fp16(o):
            return o.half() if isinstance(o, torch.Tensor) and o.is_floating_point() else o

        if isinstance(outs, (tuple, list)):
            return type(outs)(to_fp16(o) for o in outs)
        return to_fp16(outs)



# ---------- 导出多 Batch ONNX 的函数 ----------
def export_multibatch_onnx(batch_size=2, output_dir='./onnx_output/', precision="all_fp32"):
    device = torch.device('cpu')



    net1 = build_hfdual_model()
    model = model_spnet_df(net1)
    model.eval()
    if precision == "all_fp16":
        model = model.half()
        print("[FP16] Model converted to FP16")
    elif precision == "io_fp16":
        model = FP16IOWrapper(model).eval()
    HID_DIM = 48
    HIDDEN = 2 * HID_DIM
    B = batch_size

    # ---------- 2. 创建所有输入张量（均带 Batch 维度） ----------
    # 数据输入：形状 (B, 2, 2, 257)
    # 每个样本形状 (1, 2, 2, 257)
    seed_value = 42
    torch.manual_seed(seed_value)
    batch_list = [torch.randn(1, 2, 2, 257) for _ in range(B)]
    x = torch.cat(batch_list, dim=0)          # (B, 2, 2, 257)
    torch.manual_seed(seed_value)
    x_delay4 = torch.cat([torch.randn(1, 2, 2, 257) for _ in range(B)], dim=0)
    torch.manual_seed(seed_value)
    x_delay8 = torch.cat([torch.randn(1, 2, 2, 257) for _ in range(B)], dim=0)
    torch.manual_seed(seed_value)
    x_delay12 = torch.cat([torch.randn(1, 2, 2, 257) for _ in range(B)], dim=0)
    torch.manual_seed(seed_value)
    # emb 形状 (1, 128, 1, 1)
    emb = torch.cat([torch.randn(1, 128, 1, 1) for _ in range(B)], dim=0)
    # 状态张量（原形状 (128, HIDDEN) → (B, 128, HIDDEN)）
    def zero_state(shape):
        return torch.zeros((B, *shape)) if isinstance(shape, tuple) else torch.zeros((B, shape))

    conv_state0_in_ref = torch.zeros((B, 128, HIDDEN))
    ssm_state0_in_ref = torch.zeros((B, 128, HIDDEN))
    conv_state1_in_ref = torch.zeros((B, 128, HIDDEN))
    ssm_state1_in_ref = torch.zeros((B, 128, HIDDEN))
    enc_state1_in_ref = torch.zeros((B, HID_DIM, 4, 128))   # 原本就有 batch 维，扩展为 B

    conv_statex6_0_0_in_ref = torch.zeros((B, 128, HIDDEN))
    ssm_statex6_0_0_in_ref = torch.zeros((B, 128, HIDDEN))
    conv_statex6_0_1_in_ref = torch.zeros((B, 128, HIDDEN))
    ssm_statex6_0_1_in_ref = torch.zeros((B, 128, HIDDEN))
    conv_statex6_1_0_in_ref = torch.zeros((B, 128, HIDDEN))
    ssm_statex6_1_0_in_ref = torch.zeros((B, 128, HIDDEN))
    conv_statex6_1_1_in_ref = torch.zeros((B, 128, HIDDEN))
    ssm_statex6_1_1_in_ref = torch.zeros((B, 128, HIDDEN))

    enc_state_in_3 = torch.zeros((B, HID_DIM, 4, 128))

    conv_statex6_0_0_in_refpath = torch.zeros((B, 128, HIDDEN))
    ssm_statex6_0_0_in_refpath = torch.zeros((B, 128, HIDDEN))
    conv_statex6_0_1_in_refpath = torch.zeros((B, 128, HIDDEN))
    ssm_statex6_0_1_in_refpath = torch.zeros((B, 128, HIDDEN))
    conv_statex6_1_0_in_refpath = torch.zeros((B, 128, HIDDEN))
    ssm_statex6_1_0_in_refpath = torch.zeros((B, 128, HIDDEN))
    conv_statex6_1_1_in_refpath = torch.zeros((B, 128, HIDDEN))
    ssm_statex6_1_1_in_refpath = torch.zeros((B, 128, HIDDEN))

    # u_unit_norm1~4 原为 (1,1,1,257) -> 扩展为 (B,1,1,257)（若希望固定，也可不扩展，但为统一动态，此处扩展）
    u_unit_norm1 = torch.FloatTensor(np.linspace(0.001, 0.0001, 257)).unsqueeze(0).unsqueeze(0).unsqueeze(0)
    u_unit_norm1 = u_unit_norm1.repeat(B, 1, 1, 1)   # 变为 (B,1,1,257)
    u_unit_norm2 = u_unit_norm1.clone()
    u_unit_norm3 = u_unit_norm1.clone()
    u_unit_norm4 = u_unit_norm1.clone()

    conv_state0_in = torch.zeros((B, 128, HIDDEN))
    ssm_state0_in = torch.zeros((B, 128, HIDDEN))
    conv_state1_in = torch.zeros((B, 128, HIDDEN))
    ssm_state1_in = torch.zeros((B, 128, HIDDEN))
    f2conv_state0_in = torch.zeros((B, 128, HIDDEN))
    f2ssm_state0_in = torch.zeros((B, 128, HIDDEN))
    f2conv_state1_in = torch.zeros((B, 128, HIDDEN))
    f2ssm_state1_in = torch.zeros((B, 128, HIDDEN))

    enc_state1_in = torch.zeros((B, HID_DIM, 4, 128))
    enc_state2_in = torch.zeros((B, HID_DIM, 4, 128))

    conv_statex6_0_0_in = torch.zeros((B, 128, HIDDEN))
    ssm_statex6_0_0_in = torch.zeros((B, 128, HIDDEN))
    conv_statex6_0_1_in = torch.zeros((B, 128, HIDDEN))
    ssm_statex6_0_1_in = torch.zeros((B, 128, HIDDEN))
    conv_statex6_1_0_in = torch.zeros((B, 128, HIDDEN))
    ssm_statex6_1_0_in = torch.zeros((B, 128, HIDDEN))
    conv_statex6_1_1_in = torch.zeros((B, 128, HIDDEN))
    ssm_statex6_1_1_in = torch.zeros((B, 128, HIDDEN))
    conv_statex6_2_0_in = torch.zeros((B, 128, HIDDEN))
    ssm_statex6_2_0_in = torch.zeros((B, 128, HIDDEN))
    conv_statex6_2_1_in = torch.zeros((B, 128, HIDDEN))
    ssm_statex6_2_1_in = torch.zeros((B, 128, HIDDEN))
    conv_statex6_3_0_in = torch.zeros((B, 128, HIDDEN))
    ssm_statex6_3_0_in = torch.zeros((B, 128, HIDDEN))
    conv_statex6_3_1_in = torch.zeros((B, 128, HIDDEN))
    ssm_statex6_3_1_in = torch.zeros((B, 128, HIDDEN))

    fb0conv_state0_in = torch.zeros((B, HID_DIM, 2, 256))

    # dfnet 参数（原为 (1, ...)，扩展为 (B, ...) 以保持一致）
    # TODO 存疑
    alpha1 = torch.ones(B).to(device)
    alpha2 = torch.ones(B).to(device)
    NORM1 = torch.zeros((B, 1, 10)).to(device)
    NORM2 = torch.zeros((B, 1, 10)).to(device)
    NORM3 = torch.zeros((B, 1, 5)).to(device)
    NORM4 = torch.zeros((B, 1, 5)).to(device)

    # TCN 历史列表：每个元组内张量形状 (B, channels, 384)
    tcn_input_tuple_list1 = [
        (torch.zeros((B, 2 ** i, 384)).to(device),) for i in range(1, 5 + 1)
    ] * 2   # 共 10 个
    tcn_input_tuple_list2 = [
        (torch.zeros((B, 2 ** i, 384)).to(device),) for i in range(1, 5 + 1)
    ]

    # u_mean_norm, u_unit_norm 原为 (1,2,1,32) 和 (1,2,1,257) -> 扩展为 (B,2,1,32) / (B,2,1,257)
    u_mean_norm = np.linspace(-60.0, -90.0, 32)
    u_mean_norm = torch.FloatTensor(u_mean_norm).unsqueeze(0).unsqueeze(0).unsqueeze(0).to(device)
    u_mean_norm = torch.cat([u_mean_norm, u_mean_norm], dim=1)   # (1,2,1,32)
    u_mean_norm = u_mean_norm.repeat(B, 1, 1, 1)                # (B,2,1,32)

    u_unit_norm = np.linspace(0.001, 0.0001, 257)
    u_unit_norm = torch.FloatTensor(u_unit_norm).unsqueeze(0).unsqueeze(0).unsqueeze(0).to(device)
    u_unit_norm = torch.cat([u_unit_norm, u_unit_norm], dim=1)  # (1,2,1,257)
    u_unit_norm = u_unit_norm.repeat(B, 1, 1, 1)                # (B,2,1,257)

    # 各种历史缓存（原为 (1, ...) -> 扩展为 (B, ...)）
    feat_erb_his = (torch.zeros(B, 1, 2, 32) ** 3 * 0.8).to(device)
    feat_spec_his = (torch.zeros(B, 2, 2, 257) ** 3 * 0.8).to(device)
    e0_his = (torch.zeros(B, 4, 2, 32) ** 3 * 0.8).to(device)
    e1_his = (torch.zeros(B, 12, 2, 16) ** 3 * 0.8).to(device)
    c0_his = (torch.zeros(B, 16, 2, 257) ** 3 * 0.8).to(device)
    com0_his = torch.zeros(B, 384, 2).to(device)
    com1_his = torch.zeros(B, 192, 2).to(device)
    enc_gru_hidden = (torch.zeros(B, 192) ** 3 * 0.8).to(device)

    emb_p_his = (torch.zeros(B, 24, 2, 8) ** 3 * 0.8).to(device)
    e2_p_his = (torch.zeros(B, 12, 2, 16) ** 3 * 0.8).to(device)
    e1_p_his = (torch.zeros(B, 4, 2, 32) ** 3 * 0.8).to(device)

    out_spec_his = (torch.zeros(B, 4, 257, 2)).to(device)
    emb_df = (torch.zeros(B, 192)).to(device)

    # ---------- 3. 定义输入/输出名称（与原始一致） ----------
    input_names = [
        'x_his12', 'x_his8', 'x_his4', 'x_cur', 'emb',
        'enc_state1_in_ref', 'conv_state0_in_ref','ssm_state0_in_ref','conv_state1_in_ref','ssm_state1_in_ref',
        'conv_statex6_0_0_in_ref', 'ssm_statex6_0_0_in_ref', 'conv_statex6_0_1_in_ref', 'ssm_statex6_0_1_in_ref',
        'conv_statex6_1_0_in_ref', 'ssm_statex6_1_0_in_ref', 'conv_statex6_1_1_in_ref', 'ssm_statex6_1_1_in_ref',
        'enc_state_in_3',
        'conv_statex6_0_0_in_refpath', 'ssm_statex6_0_0_in_refpath', 'conv_statex6_0_1_in_refpath', 'ssm_statex6_0_1_in_refpath',
        'conv_statex6_1_0_in_refpath', 'ssm_statex6_1_0_in_refpath', 'conv_statex6_1_1_in_refpath', 'ssm_statex6_1_1_in_refpath',
        'u_unit_norm1', 'u_unit_norm2', 'u_unit_norm3', 'u_unit_norm4',
        'enc_state1_in','enc_state2_in',
        'conv_state0_in','ssm_state0_in','conv_state1_in','ssm_state1_in',
        'f2conv_state0_in', 'f2ssm_state0_in', 'f2conv_state1_in', 'f2ssm_state1_in',
        'conv_statex6_0_0_in', 'ssm_statex6_0_0_in', 'conv_statex6_0_1_in', 'ssm_statex6_0_1_in',
        'conv_statex6_1_0_in', 'ssm_statex6_1_0_in', 'conv_statex6_1_1_in', 'ssm_statex6_1_1_in',
        'conv_statex6_2_0_in', 'ssm_statex6_2_0_in', 'conv_statex6_2_1_in', 'ssm_statex6_2_1_in',
        'conv_statex6_3_0_in', 'ssm_statex6_3_0_in', 'conv_statex6_3_1_in', 'ssm_statex6_3_1_in',
        'fb0conv_state0_in',
    ]

    output_names = [
        "out1st",
        'enc_state1_in_refo', 'conv_state0_in_refo','ssm_state0_in_refo','conv_state1_in_refo','ssm_state1_in_refo',
        'conv_statex6_0_0_in_refo', 'ssm_statex6_0_0_in_refo', 'conv_statex6_0_1_in_refo', 'ssm_statex6_0_1_in_refo',
        'conv_statex6_1_0_in_refo', 'ssm_statex6_1_0_in_refo', 'conv_statex6_1_1_in_refo', 'ssm_statex6_1_1_in_refo',
        'enc_state_in_3o',
        'conv_statex6_0_0_in_refpatho', 'ssm_statex6_0_0_in_refpatho', 'conv_statex6_0_1_in_refpatho', 'ssm_statex6_0_1_in_refpatho',
        'conv_statex6_1_0_in_refpatho', 'ssm_statex6_1_0_in_refpatho', 'conv_statex6_1_1_in_refpatho', 'ssm_statex6_1_1_in_refpatho',
        'u_unit_norm1o', 'u_unit_norm2o', 'u_unit_norm3o', 'u_unit_norm4o',
        'enc_state1_ino','enc_state2_ino',
        'conv_state0_ino','ssm_state0_ino','conv_state1_ino','ssm_state1_ino',
        'f2conv_state0_ino', 'f2ssm_state0_ino', 'f2conv_state1_ino', 'f2ssm_state1_ino',
        'conv_statex6_0_0_ino', 'ssm_statex6_0_0_ino', 'conv_statex6_0_1_ino', 'ssm_statex6_0_1_ino',
        'conv_statex6_1_0_ino', 'ssm_statex6_1_0_ino', 'conv_statex6_1_1_ino', 'ssm_statex6_1_1_ino',
        'conv_statex6_2_0_ino', 'ssm_statex6_2_0_ino', 'conv_statex6_2_1_ino', 'ssm_statex6_2_1_ino',
        'conv_statex6_3_0_ino', 'ssm_statex6_3_0_ino', 'conv_statex6_3_1_ino', 'ssm_statex6_3_1_ino',
        'fb0conv_state0_ino',

    ]


    # ---------- 5. 构建输入元组（顺序严格与 forward 一致） ----------
    input_tuple = (
        x, x_delay4, x_delay8, x_delay12, emb,
        enc_state1_in_ref, conv_state0_in_ref, ssm_state0_in_ref, conv_state1_in_ref, ssm_state1_in_ref,
        conv_statex6_0_0_in_ref, ssm_statex6_0_0_in_ref, conv_statex6_0_1_in_ref, ssm_statex6_0_1_in_ref,
        conv_statex6_1_0_in_ref, ssm_statex6_1_0_in_ref, conv_statex6_1_1_in_ref, ssm_statex6_1_1_in_ref,
        enc_state_in_3,
        conv_statex6_0_0_in_refpath, ssm_statex6_0_0_in_refpath, conv_statex6_0_1_in_refpath, ssm_statex6_0_1_in_refpath,
        conv_statex6_1_0_in_refpath, ssm_statex6_1_0_in_refpath, conv_statex6_1_1_in_refpath, ssm_statex6_1_1_in_refpath,
        u_unit_norm1, u_unit_norm2, u_unit_norm3, u_unit_norm4,
        enc_state1_in, enc_state2_in,
        conv_state0_in, ssm_state0_in, conv_state1_in, ssm_state1_in,
        f2conv_state0_in, f2ssm_state0_in, f2conv_state1_in, f2ssm_state1_in,
        conv_statex6_0_0_in, ssm_statex6_0_0_in, conv_statex6_0_1_in, ssm_statex6_0_1_in,
        conv_statex6_1_0_in, ssm_statex6_1_0_in, conv_statex6_1_1_in, ssm_statex6_1_1_in,
        conv_statex6_2_0_in, ssm_statex6_2_0_in, conv_statex6_2_1_in, ssm_statex6_2_1_in,
        conv_statex6_3_0_in, ssm_statex6_3_0_in, conv_statex6_3_1_in, ssm_statex6_3_1_in,
        fb0conv_state0_in
    )
    # ---------- FP16: 递归转换所有输入张量 ----------
    if not precision == "all_fp32":
        def _to_half(obj):
            if isinstance(obj, torch.Tensor) and obj.dtype == torch.float32:
                return obj.half()
            elif isinstance(obj, (tuple, list)):
                return type(obj)(_to_half(t) for t in obj)
            return obj

        input_tuple = tuple(_to_half(t) for t in input_tuple)
    # ---------- 6. 导出 ONNX ----------
    os.makedirs(output_dir, exist_ok=True)
    # fusion 分支（USE_LSTMCELL3_FUSION_OP=True）导出带 Custom 节点的图，
    # 命名加 _lstmcell3fusion 后缀，与 baseline 图区分，供 test_lite.py 对比。
    tag = "lstmcell3fusion" if USE_LSTMCELL3_FUSION_OP else "baseline"
    if USE_LAYERNORM_VOSA_OP:
        # LayerNormVosa 分支：导出带 Custom/LayerNormVosa 节点的图，
        # 命名加 _lnvosa 后缀与 baseline 区分（可与 lstmcell3fusion 叠加）。
        tag = tag + "_lnvosa"
    if precision == "all_fp16":
        onnx_path = os.path.join(output_dir, f"test_print.v35.batchSize{batch_size}_fp16_{tag}.onnx")
    elif precision == "io_fp16":
        onnx_path = os.path.join(output_dir, f"test_print.v35.batchSize{batch_size}_io_fp16_{tag}.onnx")
    else:
        onnx_path = os.path.join(output_dir, f"test_print.v35.batchSize{batch_size}_{tag}.onnx")

    from torch.onnx import TrainingMode
    torch.onnx.export(
        model,
        input_tuple,
        onnx_path,
        verbose=False,
        do_constant_folding=True,
        # training=TrainingMode.EVAL,
        input_names=input_names,
        output_names=output_names,
        opset_version=17,              # 使用 12 以支持动态 shape
        dynamo=False
    )

    # ---------- 7. 后处理：形状推断 + 简化 ----------
    # import onnx
    # from onnxsim import simplify
    # model_onnx = onnx.load(onnx_path)
    # model_onnx = onnx.shape_inference.infer_shapes(model_onnx)
    # onnx.save(model_onnx, onnx_path.replace('.onnx', '_dim.onnx'))

    # 简化时不要设置 dynamic_input_shape=True（默认False）
    # model_simp, check = simplify(model_onnx)
    # onnx.save(model_simp, onnx_path.replace('.onnx', '_sim.onnx'))

    print(f"finish gen onnx with static batch size {B}")

# ---------- 调用导出 ----------
if __name__ == '__main__':
    # batch_sizes = [1,2,4,8]
    batch_sizes = [48]
    for bs in batch_sizes:
        export_multibatch_onnx(batch_size=bs, output_dir=r"models/test_layernorm_kernel", precision="io_fp16")
