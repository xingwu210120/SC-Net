import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
import numpy as np
import config as c
import torch_dct as dct
import pywt
from torch.autograd import Function
from torch import Tensor
from einops import rearrange


# 预处理阶段fusion
class DWT_Function(Function):
    @staticmethod
    def forward(ctx, x, w_ll, w_lh, w_hl, w_hh):
        x = x.contiguous()
        ctx.save_for_backward(w_ll, w_lh, w_hl, w_hh)
        ctx.shape = x.shape
        dim = x.shape[1]
        x_ll = F.conv2d(x, w_ll.expand(dim, -1, -1, -1), stride=2, groups=dim)
        x_lh = F.conv2d(x, w_lh.expand(dim, -1, -1, -1), stride=2, groups=dim)
        x_hl = F.conv2d(x, w_hl.expand(dim, -1, -1, -1), stride=2, groups=dim)
        x_hh = F.conv2d(x, w_hh.expand(dim, -1, -1, -1), stride=2, groups=dim)
        x = torch.cat([x_ll, x_lh, x_hl, x_hh], dim=1)
        return x

    @staticmethod
    def backward(ctx, dx):
        if ctx.needs_input_grad[0]:
            w_ll, w_lh, w_hl, w_hh = ctx.saved_tensors
            B, C, H, W = ctx.shape
            dx = dx.view(B, 4, -1, H // 2, W // 2)
            dx = dx.transpose(1, 2).reshape(B, -1, H // 2, W // 2)
            filters = torch.cat([w_ll, w_lh, w_hl, w_hh], dim=0).repeat(C, 1, 1, 1)
            dx = F.conv_transpose2d(dx, filters, stride=2, groups=C)
        return dx, None, None, None, None


class DWT_2D(nn.Module):
    def __init__(self, wave):
        super(DWT_2D, self).__init__()
        w = pywt.Wavelet(wave)
        dec_hi = torch.Tensor(w.dec_hi[::-1])
        dec_lo = torch.Tensor(w.dec_lo[::-1])
        w_ll = dec_lo.unsqueeze(0) * dec_lo.unsqueeze(1)
        w_lh = dec_lo.unsqueeze(0) * dec_hi.unsqueeze(1)
        w_hl = dec_hi.unsqueeze(0) * dec_lo.unsqueeze(1)
        w_hh = dec_hi.unsqueeze(0) * dec_hi.unsqueeze(1)
        self.register_buffer('w_ll', w_ll.unsqueeze(0).unsqueeze(0).float())
        self.register_buffer('w_lh', w_lh.unsqueeze(0).unsqueeze(0).float())
        self.register_buffer('w_hl', w_hl.unsqueeze(0).unsqueeze(0).float())
        self.register_buffer('w_hh', w_hh.unsqueeze(0).unsqueeze(0).float())

    def forward(self, x):
        return DWT_Function.apply(x, self.w_ll, self.w_lh, self.w_hl, self.w_hh)


class ResNet(nn.Module):
    def __init__(self, in_channels):
        super(ResNet, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)

    def forward(self, x):
        out1 = F.gelu(self.conv1(x))
        out2 = F.gelu(self.conv2(out1))
        return out2 + x


class Fusion(nn.Module):
    def __init__(self, in_channels, wave='haar'):
        super(Fusion, self).__init__()
        self.dwt = DWT_2D(wave)
        self.convh1 = nn.Conv2d(in_channels * 3, in_channels, kernel_size=1)
        self.high = ResNet(in_channels)
        self.convh2 = nn.Conv2d(in_channels, in_channels * 3, kernel_size=1)

    def forward(self, x):
        b, c, h, w = x.shape
        x_dwt = self.dwt(x)
        ll, lh, hl, hh = x_dwt.split(c, 1)
        high = torch.cat([lh, hl, hh], 1)  # [B, C*3, H/2, W/2]
        high1 = self.convh1(high)  # [B, C, H/2, W/2]
        high2 = self.high(high1)  # [B, C, H/2, W/2]
        highf = self.convh2(high2)  # [B, C*3, H/2, W/2]
        return highf


# Custom部分
class MSDWConv(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(MSDWConv, self).__init__()

        # 根据扩展因子计算隐藏层的通道数
        hidden_features = int(dim * ffn_expansion_factor)

        # 通过3D卷积将输入特征映射到扩展后的隐藏空间
        self.project_in = nn.Conv3d(dim, hidden_features * 3, kernel_size=(1, 1, 1), bias=bias)

        # 第一层深度可分离3D卷积，核尺寸为 3x3x3，确保空间尺寸保持不变
        self.dwconv1 = nn.Conv3d(hidden_features, hidden_features, kernel_size=(3, 3, 3),
                                 stride=1, dilation=1, padding=1, groups=hidden_features, bias=bias)

        # 第二层使用2D深度可分离卷积（空洞卷积），空洞率设置为2，捕捉中尺度特征
        self.dwconv2 = nn.Conv2d(hidden_features, hidden_features, kernel_size=(3, 3),
                                 stride=1, dilation=2, padding=2, groups=hidden_features, bias=bias)

        # 第三层2D深度可分离卷积，空洞率为3，用于捕捉更大范围的上下文信息
        self.dwconv3 = nn.Conv2d(hidden_features, hidden_features, kernel_size=(3, 3),
                                 stride=1, dilation=3, padding=3, groups=hidden_features, bias=bias)

        # 利用3D卷积将处理后的特征映射回原始通道数
        self.project_out = nn.Conv3d(hidden_features, dim, kernel_size=(1, 1, 1), bias=bias)

    def forward(self, x):
        # 在第2维添加一个维度以满足3D卷积的输入要求
        x = x.unsqueeze(2)  # 形状变为 [B, C, 1, H, W]
        # 通过 project_in 将输入扩展到隐藏空间
        x = self.project_in(x)  # 输出形状为 [B, 3*hidden_features, 1, H, W]
        # 将扩展后的通道分成三组，各自用于后续不同的卷积操作
        x1, x2, x3 = x.chunk(3, dim=1)  # 每组形状为 [B, hidden_features, 1, H, W]
        # 对第一组应用3D深度卷积，然后移除添加的维度
        x1 = self.dwconv1(x1).squeeze(2)
        # 对第二和第三组，先移除额外维度，再利用2D空洞卷积分别处理
        x2 = self.dwconv2(x2.squeeze(2))
        x3 = self.dwconv3(x3.squeeze(2))
        # 使用 GELU 激活函数对 x1 进行非线性映射，再与 x2 和 x3 逐元素相乘
        x = F.gelu(x1) * x2 * x3

        # 为输出重新添加一个深度维度以适应 project_out 的输入要求
        x = x.unsqueeze(2)
        # 通过 project_out 将特征映射回原始维度
        x = self.project_out(x)
        # 去除额外的深度维度，恢复到二维空间结构
        x = x.squeeze(2)

        return x


class CLTF(nn.Module):
    def __init__(self, dim, num_heads=4, bias=False):
        super(CLTF, self).__init__()  # 初始化父类模块
        self.num_heads = num_heads  # 指定多头注意力中的头数
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))  # 初始化温度参数，用于缩放点积

        # 定义用于生成查询、键和值的 1x1x1 卷积（3D卷积）
        self.qkv = nn.Conv3d(dim, dim * 3, kernel_size=(1, 1, 1), bias=bias)
        # 对 qkv 结果应用 3D 深度可分离卷积以捕捉局部空间关系
        self.qkv_dwconv = nn.Conv3d(dim * 3, dim * 3, kernel_size=(3, 3, 3), stride=1, padding=1,
                                    groups=dim * 3, bias=bias)
        # 输出投影层，将多头注意力结果映射回原始通道数
        self.project_out = nn.Conv3d(dim, dim, kernel_size=(1, 1, 1), bias=bias)

        # 全连接层用于调整通道数，将通道数从 3*num_heads 调整到 9
        self.fc = nn.Conv3d(3 * self.num_heads, 9, kernel_size=(1, 1, 1), bias=True)
        # 深度卷积层用于提取局部细节特征，其分组数使得每个组只处理部分通道
        self.dep_conv = nn.Conv3d(9 * dim // self.num_heads, dim, kernel_size=(3, 3, 3),
                                  bias=True, groups=dim // self.num_heads, padding=1)

    def forward(self, x):
        b, c, h, w = x.shape  # x 的形状为 (B, C, H, W)
        x = x.unsqueeze(2)  # 在第三个维度插入单一深度维度，形状变为 (B, C, 1, H, W)
        qkv = self.qkv_dwconv(self.qkv(x))  # 首先计算 qkv，然后通过深度卷积进一步提取特征
        qkv = qkv.squeeze(2)  # 移除深度维度，恢复至 (B, C, H, W)

        # ========= 局部特征分支 =========
        # 将张量转换为 (B, H, W, C) 以便后续全连接层处理
        f_conv = qkv.permute(0, 2, 3, 1)
        # 重塑张量以组织多头特征，通道维度分为 3*num_heads 和剩余特征维度
        f_all = qkv.reshape(f_conv.shape[0], h * w, 3 * self.num_heads, -1).permute(0, 2, 1, 3)
        f_all = self.fc(f_all.unsqueeze(2))  # 应用全连接层调整特征通道
        f_all = f_all.squeeze(2)
        # 调整维度以适应局部卷积层的输入
        f_conv = f_all.permute(0, 3, 1, 2).reshape(x.shape[0], 9 * x.shape[1] // self.num_heads, h, w)
        f_conv = f_conv.unsqueeze(2)
        out_conv = self.dep_conv(f_conv)  # 利用深度卷积提取局部细节信息
        out_conv = out_conv.squeeze(2)

        # ========= 全局特征分支 =========
        # 将 qkv 分成查询、键和值三个部分
        q, k, v = qkv.chunk(3, dim=1)
        # 重排张量形状，转换为 (B, head, c, (H*W)) 以便于多头注意力计算
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        # 对查询和键进行 L2 归一化
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)
        # 计算缩放后的点积注意力，并归一化
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        # 用注意力权重加权值向量
        out = (attn @ v)
        # 将多头输出重排回原始空间尺寸 (B, C, H, W)
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        out = out.unsqueeze(2)
        out = self.project_out(out)  # 进行输出投影
        out = out.squeeze(2)

        # 将局部与全局分支结果相加，融合多尺度特征
        output = out + out_conv
        return output


class SConv(nn.Module):
    '''
    Mixed Conv: 前面通道使用普通卷积，后面通道使用深度卷积。
    '''

    def __init__(self, dim: int, n_div: int = 2, forward: str = 'split_cat'):
        super().__init__()
        assert dim % n_div == 0, "dim 必须能被 n_div 整除"
        self.dim_normal = dim // n_div
        self.dim_depthwise = dim - self.dim_normal

        # 前面：普通卷积
        self.conv_normal = nn.Conv2d(self.dim_normal, self.dim_normal, kernel_size=3, stride=1, padding=1, bias=False)

        # 后面：深度卷积（groups=in_channels）
        self.conv_depthwise = nn.Sequential(
            nn.Conv2d(self.dim_depthwise, 2 * self.dim_depthwise, kernel_size=3, stride=1, padding=1,
                      groups=self.dim_depthwise, bias=False),
            nn.Conv2d(2 * self.dim_depthwise, self.dim_depthwise, kernel_size=1, bias=False)
        )

        if forward == 'split_cat':
            self.forward = self.forward_split_cat
        elif forward == 'slicing':
            self.forward = self.forward_slicing
        else:
            raise NotImplementedError("forward mode must be 'split_cat' or 'slicing'")

    def forward_split_cat(self, x: Tensor) -> Tensor:
        x1, x2 = torch.split(x, [self.dim_normal, self.dim_depthwise], dim=1)
        x1 = self.conv_normal(x1)
        x2 = self.conv_depthwise(x2)
        x = torch.cat((x1, x2), dim=1)
        return x

    def forward_slicing(self, x: Tensor) -> Tensor:
        x = x.clone()
        x[:, :self.dim_normal, :, :] = self.conv_normal(x[:, :self.dim_normal, :, :])
        x[:, self.dim_normal:, :, :] = self.conv_depthwise(x[:, self.dim_normal:, :, :])
        return x


class SConvblock(nn.Module):
    def __init__(self, in_channels: int):
        super(SConvblock, self).__init__()
        self.Pconv = SConv(in_channels, 4, forward='split_cat')
        self.bn_sconv = nn.BatchNorm2d(in_channels)
        self.relu_sconv = nn.ReLU(inplace=True)

        self.Pwconv1 = nn.Conv2d(in_channels, 2 * in_channels, kernel_size=1, stride=1)
        self.bn1 = nn.BatchNorm2d(2 * in_channels)
        self.relu1 = nn.ReLU(inplace=True)

        self.Pwconv2 = nn.Conv2d(2 * in_channels, in_channels, kernel_size=1, stride=1)
        self.bn2 = nn.BatchNorm2d(in_channels)
        self.relu2 = nn.ReLU(inplace=True)

    def forward(self, input):
        x = input
        out = self.Pconv(x)
        out = self.bn_sconv(out)
        out = self.relu_sconv(out)

        out = self.Pwconv1(out)
        out = self.relu1(self.bn1(out))
        out = self.bn2(self.Pwconv2(out))

        output = x + out
        output = self.relu2(output)
        return output


class ConvBn(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernels: [int, tuple], stride: int, padding: int,
                 bias: bool):
        super(ConvBn, self).__init__()
        self.Conv = nn.Conv2d(in_channels, out_channels, kernels, stride, padding, dilation=1, groups=1, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, input):
        out = self.Conv(input)
        out = self.bn(out)
        out = self.relu(out)
        return out


class ConAvg(nn.Module):
    def __init__(self, inchannels=32, outchannels=32):
        super(ConAvg, self).__init__()
        self.blk = nn.Sequential(
            nn.Conv2d(inchannels, outchannels, 3, 1, 1),
            nn.BatchNorm2d(outchannels),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(3, 2, padding=1)
        )

    def forward(self, inputs):
        return self.blk(inputs)