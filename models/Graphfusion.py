import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union


# =========================================================
# Patch Embedding (with optional 2D pos embed)
# =========================================================
class PatchEmbed(nn.Module):
    def __init__(self, in_ch: int = 512, dim: int = 256, use_pos: bool = False):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=1, bias=False)
        self.use_pos = use_pos
        if use_pos:
            # 简化的2D位置编码
            self.pos = nn.Parameter(torch.randn(1, 1024, dim) * 0.02)  # 支持最大32x32

    def forward(self, x: torch.Tensor) -> tuple:
        B, C, H, W = x.shape
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)  # B x N x D

        if self.use_pos:
            N = H * W
            x = x + self.pos[:, :N]

        return x, H, W


# =========================================================
# 1. Gated Cross Attention (你的设计 + Pre-LN稳定训练)
# =========================================================
class GatedCrossAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert dim % heads == 0
        self.h = heads
        self.dh = dim // heads
        self.scale = self.dh ** -0.5

        self.norm_img = nn.LayerNorm(dim)
        self.norm_txt = nn.LayerNorm(dim)

        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

        # 你的adaptive gate设计
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )

    def forward(self, img: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
        B, N, D = img.shape
        residual = img

        # Pre-LN更稳定
        img_norm = self.norm_img(img)
        txt_norm = self.norm_txt(txt)

        Nt = txt_norm.shape[1]

        q = self.q(img_norm).view(B, N, self.h, self.dh).transpose(1, 2)
        k = self.k(txt_norm).view(B, Nt, self.h, self.dh).transpose(1, 2)
        v = self.v(txt_norm).view(B, Nt, self.h, self.dh).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        out = self.out(out)

        # 你的gate设计
        gate = self.gate(torch.cat([img_norm, out], dim=-1))
        return residual + gate * out


# =========================================================
# 2. FULLY VECTORIZED Cross-Modal Graph (关键改进 🚀)
# =========================================================
class CrossModalGraph(nn.Module):
    def __init__(self, dim: int, k: int = 8, init_tau: float = 0.07):
    # def __init__(self, dim: int, k: int = 8, init_tau: float = 0.2):
        super().__init__()
        self.k = k

        self.img_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim, bias=False)
        )
        self.txt_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim, bias=False)
        )

        # 可学习温度
        self.log_tau = nn.Parameter(torch.log(torch.tensor(init_tau)))

    def forward(self, img: torch.Tensor, txt: torch.Tensor) -> tuple:
        """
        完全向量化，无Python循环！

        img: B x N x D
        txt: B x Nt x D
        """
        B, N, D = img.shape
        Nt = txt.shape[1]

        # 投影
        img = self.img_proj(img)
        txt = self.txt_proj(txt)

        # L2归一化
        img = F.normalize(img, dim=-1)
        txt = F.normalize(txt, dim=-1)

        # 跨模态相似度: B x Nt x N
        sim = torch.bmm(txt, img.transpose(1, 2))

        # 温度缩放
        tau = torch.exp(self.log_tau)
        sim = sim / tau

        # Soft KNN
        k_actual = min(self.k, N)
        topk_val, topk_idx = torch.topk(sim, k_actual, dim=-1)  # B x Nt x k

        # 权重归一化
        topk_weight = F.softmax(topk_val, dim=-1)  # B x Nt x k

        # =====================================================
        # 核心: 完全向量化的图构建 (无for循环!)
        # 方法: 用scatter + bmm实现稀疏外积求和
        # =====================================================

        # 构建稀疏关联矩阵 P: B x Nt x N
        P = torch.zeros(B, Nt, N, device=img.device, dtype=img.dtype)
        P.scatter_(2, topk_idx, topk_weight)

        # 邻接矩阵 A = P^T @ P: (B x N x Nt) @ (B x Nt x N) = B x N x N
        # 这实现了: A[i,j] = sum_t(P[t,i] * P[t,j])，即共享邻居的加权求和
        img_graph = torch.bmm(P.transpose(1, 2), P)

        # 添加自环并归一化
        img_graph = img_graph + torch.eye(N, device=img.device).unsqueeze(0) * 0.1

        # 对称归一化: D^-1/2 A D^-1/2 (比softmax更标准)
        deg = img_graph.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        deg_inv_sqrt = torch.rsqrt(deg)
        img_graph = deg_inv_sqrt * img_graph * deg_inv_sqrt.transpose(-2, -1)

        # 跨边: 图像->文本 (转置为 B x N x Nt)
        cross_edges = F.softmax(sim, dim=-1).transpose(1, 2)

        return img_graph, cross_edges
class GraphTransformerBlock(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)

        # 更稳定的 gate
        self.gate = nn.Sequential(
            nn.Linear(dim * 3, dim),
            nn.GELU(),
            nn.Linear(dim, 2),
            nn.Sigmoid()
        )

        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )

    def forward(self, x, img_graph, cross_edges, txt):
        B, N, D = x.shape
        residual = x
        x = self.norm1(x)

        q, k, v = self.qkv(x).chunk(3, dim=-1)

        # self-attn
        attn = torch.bmm(q, k.transpose(1, 2)) * (D ** -0.5)
        attn = F.softmax(attn, dim=-1)
        self_out = torch.bmm(attn, v)

        # graph & cross
        graph_out = torch.bmm(img_graph, v)
        cross_out = torch.bmm(cross_edges, txt)

        # gate融合（稳定）
        # self_out  # 自注意力（全局图像）
        # graph_out  # 图结构传播（空间/邻接）
        # cross_out  # 文本语义注入（跨模态）

        concat = torch.cat([self_out, graph_out, cross_out], dim=-1)
        gates = self.gate(concat)



        #每个 patch 学两个权重：

        # gate	控制谁
        # gates[...,0]	cross_out（文本）
        # gates[...,1]	graph_out（图结构）
        out = (
            self_out +
            gates[..., 0:1] * cross_out +
            0.2 * gates[..., 1:2] * graph_out
        )

        x = residual + self.proj(out)
        x = x + self.mlp(self.norm2(x))

        return x



# =========================================================
# FINAL MODEL (clean & fast)
# =========================================================
class CrossModalGraphFusion(nn.Module):
    def __init__(
            self,
            dim: int = 256,
            k: int = 12,
            heads: int = 4,
            dropout: float = 0.1,
            num_layers: int = 1,
            init_tau: float = 0.07
    ):
        super().__init__()
        self.dim = dim
        self.num_layers = num_layers

        self.patch = PatchEmbed(512, dim)
        self.cross_attn = GatedCrossAttention(dim, heads, dropout)
        self.graph = CrossModalGraph(dim, k, init_tau)

        # 支持多层
        self.blocks = nn.ModuleList([
            GraphTransformerBlock(dim) for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(dim)

    def forward(
            self,
            image: torch.Tensor,
            text_embeddings: torch.Tensor,
            idx: Optional[Union[int, torch.Tensor]] = None
    ) -> torch.Tensor:
        B, C, H, W = image.shape

        img, H, W = self.patch(image)

        # 处理索引
        if idx is None:
            idx = torch.arange(B, device=image.device) % text_embeddings.shape[0]
        elif isinstance(idx, int):
            idx = torch.tensor([idx] * B, device=image.device)
        else:
            idx = idx.to(image.device)

        idx = idx % text_embeddings.shape[0]
        txt = text_embeddings[idx]

        if txt.dim() == 2:
            txt = txt.unsqueeze(1)


        # 1. 交叉注意力
        img = self.cross_attn(img, txt)


        # 2-3. 图构建 + Transformer (多层)
        for block in self.blocks:
            img_graph, cross_edges = self.graph(img, txt)
            img = block(img, img_graph, cross_edges, txt)

        img = self.norm(img)
        return img.transpose(1, 2).reshape(B, self.dim, H, W)


