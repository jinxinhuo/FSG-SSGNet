

import torch
import torch.nn as nn
import torch.nn.functional as F
import os.path as osp
import os


class ConvChannelExpand(nn.Module):
    """
    简单卷积把 in_channels -> out_channels
    使用 3x3 卷积，空间尺寸保持不变
    """
    def __init__(self, in_channels=3, out_channels=64, kernel_size=1):
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,

        )

        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.act(x)
        return x






class FFN_DIFF_TwoStage(nn.Module):
    def __init__(self, in_dim, mid_dim, out_dim):
        super().__init__()
        self.stage1 = FAWM(in_dim, mid_dim)
        self.stage2 = FAWM(mid_dim, out_dim)

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        return x


import torch
import torch.nn as nn
import pywt
import numpy as np


class DWT(nn.Module):
    """离散小波变换（DWT）模块：将输入特征图分解为4个子带（LL, LH, HL, HH）"""

    def __init__(self, wavelet='haar'):
        super().__init__()
        self.wavelet = wavelet
        # 获取小波滤波器（低通、高通）
        wavelet_obj = pywt.Wavelet(wavelet)
        self.dec_lo = torch.tensor(wavelet_obj.dec_lo, dtype=torch.float32)  # 低通滤波器
        self.dec_hi = torch.tensor(wavelet_obj.dec_hi, dtype=torch.float32)  # 高通滤波器

    def forward(self, x):
        # x形状: [B, C, H, W]
        B, C, H, W = x.shape
        # 扩展滤波器维度: [1, 1, len(filter), 1]（用于逐通道卷积）
        dec_lo = self.dec_lo.view(1, 1, -1, 1).repeat(C, 1, 1, 1).to(x.device)
        dec_hi = self.dec_hi.view(1, 1, -1, 1).repeat(C, 1, 1, 1).to(x.device)

        # 第一步：行方向卷积 + 下采样
        row_low = nn.functional.conv2d(x, dec_lo, padding=(len(self.dec_lo) // 2 - 1, 0), stride=(2, 1), groups=C)
        row_high = nn.functional.conv2d(x, dec_hi, padding=(len(self.dec_hi) // 2 - 1, 0), stride=(2, 1), groups=C)

        # 第二步：列方向卷积 + 下采样
        col_low = nn.functional.conv2d(row_low, dec_lo.transpose(2, 3), padding=(0, len(self.dec_lo) // 2 - 1),
                                       stride=(1, 2), groups=C)
        col_high = nn.functional.conv2d(row_high, dec_hi.transpose(2, 3), padding=(0, len(self.dec_hi) // 2 - 1),
                                        stride=(1, 2), groups=C)

        # 拆分4个子带：LL, LH, HL, HH
        LL = col_low  # 低频子带
        LH = col_high  # 水平高频
        HL = nn.functional.conv2d(row_low, dec_hi.transpose(2, 3), padding=(0, len(self.dec_hi) // 2 - 1),
                                  stride=(1, 2), groups=C)  # 垂直高频
        HH = nn.functional.conv2d(row_high, dec_lo.transpose(2, 3), padding=(0, len(self.dec_lo) // 2 - 1),
                                  stride=(1, 2), groups=C)  # 对角高频

        return LL, LH, HL, HH


class IDWT(nn.Module):
    """逆离散小波变换（IDWT）：将4个子带重构为原始尺寸特征图"""

    def __init__(self, wavelet='haar'):
        super().__init__()
        self.wavelet = wavelet
        wavelet_obj = pywt.Wavelet(wavelet)
        self.rec_lo = torch.tensor(wavelet_obj.rec_lo, dtype=torch.float32)  # 重构低通滤波器
        self.rec_hi = torch.tensor(wavelet_obj.rec_hi, dtype=torch.float32)  # 重构高通滤波器

    def forward(self, LL, LH, HL, HH):
        # 输入子带形状: [B, C, H/2, W/2]
        B, C, H, W = LL.shape
        # 扩展滤波器维度: [1, 1, len(filter), 1]
        rec_lo = self.rec_lo.view(1, 1, -1, 1).repeat(C, 1, 1, 1).to(LL.device)
        rec_hi = self.rec_hi.view(1, 1, -1, 1).repeat(C, 1, 1, 1).to(LL.device)

        # 第一步：列方向上采样 + 卷积
        col_low = nn.functional.conv_transpose2d(LL, rec_lo.transpose(2, 3), stride=(1, 2),
                                                 padding=(0, len(self.rec_lo) // 2 - 1), groups=C)
        col_low += nn.functional.conv_transpose2d(HL, rec_hi.transpose(2, 3), stride=(1, 2),
                                                  padding=(0, len(self.rec_hi) // 2 - 1), groups=C)
        col_high = nn.functional.conv_transpose2d(LH, rec_lo.transpose(2, 3), stride=(1, 2),
                                                  padding=(0, len(self.rec_lo) // 2 - 1), groups=C)
        col_high += nn.functional.conv_transpose2d(HH, rec_hi.transpose(2, 3), stride=(1, 2),
                                                   padding=(0, len(self.rec_hi) // 2 - 1), groups=C)

        # 第二步：行方向上采样 + 卷积
        row = nn.functional.conv_transpose2d(col_low, rec_lo, stride=(2, 1), padding=(len(self.rec_lo) // 2 - 1, 0),
                                             groups=C)
        row += nn.functional.conv_transpose2d(col_high, rec_hi, stride=(2, 1), padding=(len(self.rec_hi) // 2 - 1, 0),
                                              groups=C)

        return row


class FrequencyAttention(nn.Module):
    """对子带进行权重分配（频域注意力）"""
    def __init__(self, channels):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels * 4, channels, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channels, channels * 4, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, LL, LH, HL, HH):
        x = torch.cat([LL, LH, HL, HH], dim=1)
        w = self.pool(x)
        w = self.fc(w)

        w_LL, w_LH, w_HL, w_HH = torch.chunk(w, 4, dim=1)

        return LL * w_LL, LH * w_LH, HL * w_HL, HH * w_HH


class SubbandBlock(nn.Module):
    """对子带独立建模"""
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.Conv2d(channels, channels, 1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1)
        )

    def forward(self, x):
        return self.block(x) + x


class FAWM(nn.Module):
    def __init__(self, in_channels, out_channels, wavelet='haar'):
        super().__init__()
        self.dwt = DWT(wavelet)

        # 子带独立处理
        self.LL_block = SubbandBlock(in_channels)
        self.LH_block = SubbandBlock(in_channels)
        self.HL_block = SubbandBlock(in_channels)
        self.HH_block = SubbandBlock(in_channels)

        # 频域注意力
        self.freq_attn = FrequencyAttention(in_channels)

        # 融合后 refinement
        self.fusion = nn.Conv2d(in_channels, in_channels, 3, padding=1)

        self.idwt = IDWT(wavelet)
        self.out = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        residual = x

        LL, LH, HL, HH = self.dwt(x)

        # 子带独立建模
        LL = self.LL_block(LL)
        LH = self.LH_block(LH)
        HL = self.HL_block(HL)
        HH = self.HH_block(HH)

        # 频域注意力
        LL, LH, HL, HH = self.freq_attn(LL, LH, HL, HH)

        # IDWT重建
        out = self.idwt(LL, LH, HL, HH)

        out = self.fusion(out)
        out = out + residual  # 全局残差

        return self.out(out)

class NestedUNetEncoder(nn.Module):
    def __init__(self, input_channels=3):
        super().__init__()

        nb_filter = [64, 128, 256, 512]

        self.pool = nn.MaxPool2d(2, 2)
        self.c1 = ConvChannelExpand()
        self.conv0_0 = FAWM(nb_filter[0], nb_filter[0])

        self.conv1_0 = FFN_DIFF_TwoStage(nb_filter[0], nb_filter[1],nb_filter[1])
        self.conv2_0 = FFN_DIFF_TwoStage(nb_filter[1], nb_filter[2],nb_filter[2])
        self.conv3_0 = FFN_DIFF_TwoStage(nb_filter[2], nb_filter[3],nb_filter[3])
        # self.conv4_0 = MAC(nb_filter[3], nb_filter[4], 3,3,3)

    # def __init__(self, input_channels=3):
    #     super().__init__()
    #
    #     nb_filter = [64, 128, 256, 512]
    #
    #     self.pool = nn.MaxPool2d(2, 2)
    #     self.c1 = ConvChannelExpand()
    #     self.conv0_0 = MACBlock(nb_filter[0], nb_filter[0], 1)
    #
    #     self.conv1_0 = MACBlock(nb_filter[0], nb_filter[1], 2)
    #     self.conv2_0 = MACBlock(nb_filter[1], nb_filter[2], 2)
    #     self.conv3_0 = MACBlock(nb_filter[2], nb_filter[3], 2)
    #     # self.conv4_0 = MAC(nb_filter[3], nb_filter[4], 3,3,3)
    def forward(self, x):
        x0 = self.c1(x)
        x00 = self.conv0_0(x0)                 # [B, 32, H,   W]
        x1 = self.conv1_0(self.pool(x00))     # [B, 64, H/2, W/2]
        x2 = self.conv2_0(self.pool(x1))     # [B,128, H/4, W/4]
        x3 = self.conv3_0(self.pool(x2))     # [B,256, H/8, W/8]
        # x4 = self.conv4_0(self.pool(x3))     # [B,512, H/16,W/16]


        return x3
