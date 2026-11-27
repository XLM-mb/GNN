"""手工实现一层 GCN（Kipf & Welling, ICLR 2017）：归一化 -> 消息传递 -> 节点更新。

公式（N 个节点，输入维度 F_in，输出维度 F_out）：

    H' = sigma( D~^{-1/2} A~ D~^{-1/2} X W + b ),   A~ = A + I,   D~_ii = sum_j A~_ij

逐节点形式（消息传递视角）：

    h'_i = sigma( sum_{j -> i} c_ij * (x_j W) + b ),   c_ij = w_ij / sqrt(d_i * d_j)

本文件只依赖 PyTorch 的基础张量运算（索引、index_add、矩阵乘法），不调用任何图学习库。
提供两条互相独立的计算路径，用于交叉验证：
  1. 稠密矩阵路径  gcn_forward_dense            ：显式构造 N x N 的归一化邻接矩阵再做矩阵乘法；
  2. 消息传递路径  gcn_forward_message_passing  ：逐边 gather -> 乘归一化系数 -> scatter-add。

图的约定
--------
* edge_index 形状 (2, E)，第 0 行是源节点 src，第 1 行是目标节点 dst，消息方向 src -> dst。
  无向图需要把每条边写成两个方向。
* 邻接矩阵约定 A[dst, src] = 边权，这样 (A @ H)[i] 正好是"所有指向 i 的邻居的特征加权和"。
* 权重矩阵 W 形状 (F_in, F_out)，与公式 X W 的写法一致。
"""
from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch
from torch import Tensor, nn

SELF_LOOP_MODES = ("add_remaining", "add", "none")
NORM_MODES = ("sym", "both", "right", "none")
DUPLICATE_MODES = ("sum", "unique")


# --------------------------------------------------------------------------- #
# 0. 输入检查
# --------------------------------------------------------------------------- #
def validate_graph_inputs(
    x: Tensor, edge_index: Tensor, edge_weight: Optional[Tensor] = None
) -> None:
    """检查节点特征、边索引、边权的形状与取值，错误时给出可读的报错。"""
    if x.dim() != 2:
        raise ValueError(f"x 必须是二维张量 (N, F_in)，实际形状 {tuple(x.shape)}")
    if not x.is_floating_point():
        raise ValueError(f"x 必须是浮点张量，实际 dtype={x.dtype}")
    if edge_index.dim() != 2 or edge_index.shape[0] != 2:
        raise ValueError(
            f"edge_index 必须是形状 (2, E) 的张量，实际形状 {tuple(edge_index.shape)}"
        )
    if edge_index.dtype != torch.long:
        raise ValueError(f"edge_index 必须是 torch.long，实际 dtype={edge_index.dtype}")
    num_nodes, num_edges = x.shape[0], edge_index.shape[1]
    if num_edges > 0:
        lo, hi = int(edge_index.min()), int(edge_index.max())
        if lo < 0 or hi >= num_nodes:
            raise ValueError(
                f"edge_index 中的节点编号必须在 [0, {num_nodes}) 内，实际范围 [{lo}, {hi}]"
            )
    if edge_weight is not None:
        if edge_weight.shape != (num_edges,):
            raise ValueError(
                f"edge_weight 形状必须是 ({num_edges},)，实际 {tuple(edge_weight.shape)}"
            )
        if num_edges > 0 and bool((edge_weight < 0).any()):
            raise ValueError("edge_weight 不能为负：负权会使度数为负，D^{-1/2} 无定义")


# --------------------------------------------------------------------------- #
# 1. 边预处理：重复边、自环
# --------------------------------------------------------------------------- #
def preprocess_edges(
    edge_index: Tensor,
    num_nodes: int,
    edge_weight: Optional[Tensor] = None,
    self_loop_mode: str = "add_remaining",
    duplicate_mode: str = "sum",
    dtype: torch.dtype = torch.float32,
) -> Tuple[Tensor, Tensor, Tensor]:
    """把原始边表整理成 (src, dst, w)，三者形状都是 (E',)。

    duplicate_mode（重复边 / 多重图的语义）
      * "sum"    ：保留重复边。k 条相同的边等价于一条权重为 k 的边（度数与聚合都计 k 次）。
                   这是 PyG GCNConv 与 DGL GraphConv 的默认行为。
      * "unique" ：先去重成简单图，每对 (src, dst) 只算一次。仅支持无权图。

    self_loop_mode（自环的语义）
      * "add_remaining"：A~ 的对角线恰好为一条自环。先移除输入里已有的自环，再给每个节点补一条；
                   无权图权重为 1，带权图保留该节点原有自环的权重（多条时取最后一条）。
                   与 PyG 的 add_remaining_self_loops 一致，是本实现的默认值。
      * "add"    ：严格按 A~ = A + I，不管原来有没有自环都再加一条权重 1 的自环
                   （原来就有自环的节点对角线变成 2）。与 dgl.add_self_loop 一致。
      * "none"   ：不加自环，直接用 A。此时孤立点度数为 0。
    """
    if self_loop_mode not in SELF_LOOP_MODES:
        raise ValueError(f"self_loop_mode 必须是 {SELF_LOOP_MODES} 之一")
    if duplicate_mode not in DUPLICATE_MODES:
        raise ValueError(f"duplicate_mode 必须是 {DUPLICATE_MODES} 之一")

    device = edge_index.device
    src, dst = edge_index[0], edge_index[1]
    if edge_weight is None:
        w = torch.ones(src.shape[0], dtype=dtype, device=device)
    else:
        w = edge_weight.to(dtype)

    # ---- 重复边 ----
    if duplicate_mode == "unique":
        if edge_weight is not None:
            raise ValueError('duplicate_mode="unique" 只支持无权图（edge_weight=None）')
        if src.numel() > 0:
            key = torch.unique(src * num_nodes + dst)  # 每对 (src, dst) 编码成一个整数
            src, dst = key // num_nodes, key % num_nodes
            w = torch.ones(src.shape[0], dtype=dtype, device=device)

    # ---- 自环 ----
    if self_loop_mode == "none":
        return src, dst, w

    loop_index = torch.arange(num_nodes, dtype=torch.long, device=device)
    loop_weight = torch.ones(num_nodes, dtype=dtype, device=device)

    if self_loop_mode == "add_remaining":
        is_loop = src == dst
        if bool(is_loop.any()):
            # 已有自环：保留其权重（同一节点多条自环时取位置最靠后的那条）
            positions = torch.arange(src.shape[0], device=device)[is_loop]
            last_pos = torch.full((num_nodes,), -1, dtype=torch.long, device=device)
            last_pos = last_pos.scatter_reduce(
                0, src[is_loop], positions, reduce="amax", include_self=True
            )
            has_loop = last_pos >= 0
            loop_weight = loop_weight.clone()
            loop_weight[has_loop] = w[last_pos[has_loop]]
        keep = ~is_loop
        src, dst, w = src[keep], dst[keep], w[keep]

    src = torch.cat([src, loop_index])
    dst = torch.cat([dst, loop_index])
    w = torch.cat([w, loop_weight])
    return src, dst, w


# --------------------------------------------------------------------------- #
# 2. 归一化
# --------------------------------------------------------------------------- #
def degree_to_power(deg: Tensor, power: float) -> Tensor:
    """计算 deg ** power，度数为 0 的位置结果记为 0（而不是 inf）。

    度数为 0 的节点没有任何入边/出边，它的系数永远不会被乘到任何消息上，
    置 0 只是为了避免 0 * inf = nan 污染结果。
    """
    positive = deg > 0
    safe = torch.where(positive, deg, torch.ones_like(deg))
    return torch.where(positive, safe.pow(power), torch.zeros_like(deg))


def compute_edge_norm_coefficients(
    src: Tensor, dst: Tensor, w: Tensor, num_nodes: int, norm: str = "sym"
) -> Tensor:
    """逐边归一化系数 c，形状 (E',)。消息传递路径使用。

    记 d_in[i] = 指向 i 的边权之和（入度），d_out[j] = 从 j 出发的边权之和（出度）。
      * "sym"  ：c = w / sqrt(d_in[src] * d_in[dst])   —— PyG GCNConv 的做法，两端都用入度
      * "both" ：c = w / sqrt(d_out[src] * d_in[dst])  —— DGL GraphConv(norm="both") 的做法
      * "right"：c = w / d_in[dst]                      —— 随机游走归一化 D^{-1} A，即加权平均
      * "none" ：c = w                                  —— 不归一化，直接求和
    对称（无向）图上 d_in == d_out，"sym" 与 "both" 完全相同；有向图上二者不同。
    """
    if norm not in NORM_MODES:
        raise ValueError(f"norm 必须是 {NORM_MODES} 之一")
    if norm == "none":
        return w
    d_in = torch.zeros(num_nodes, dtype=w.dtype, device=w.device).index_add(0, dst, w)
    if norm == "right":
        return w * degree_to_power(d_in, -1.0)[dst]
    if norm == "sym":
        inv_sqrt = degree_to_power(d_in, -0.5)
        return inv_sqrt[src] * w * inv_sqrt[dst]
    d_out = torch.zeros(num_nodes, dtype=w.dtype, device=w.device).index_add(0, src, w)
    return degree_to_power(d_out, -0.5)[src] * w * degree_to_power(d_in, -0.5)[dst]


def build_normalized_adjacency_dense(
    src: Tensor, dst: Tensor, w: Tensor, num_nodes: int, norm: str = "sym"
) -> Tensor:
    """显式构造归一化邻接矩阵 A_hat，形状 (N, N)。稠密路径使用。

    A[dst, src] 累加边权（重复边自动相加），行和 = 入度，列和 = 出度。
    """
    if norm not in NORM_MODES:
        raise ValueError(f"norm 必须是 {NORM_MODES} 之一")
    adj = torch.zeros(num_nodes, num_nodes, dtype=w.dtype, device=w.device)
    adj = adj.index_put((dst, src), w, accumulate=True)  # (N, N)
    if norm == "none":
        return adj
    d_in = adj.sum(dim=1)  # (N,) 行和
    if norm == "right":
        return degree_to_power(d_in, -1.0).unsqueeze(1) * adj
    if norm == "sym":
        inv_sqrt = degree_to_power(d_in, -0.5)
        return inv_sqrt.unsqueeze(1) * adj * inv_sqrt.unsqueeze(0)
    d_out = adj.sum(dim=0)  # (N,) 列和
    return (
        degree_to_power(d_in, -0.5).unsqueeze(1)
        * adj
        * degree_to_power(d_out, -0.5).unsqueeze(0)
    )


# --------------------------------------------------------------------------- #
# 3. 前向：两条独立路径
# --------------------------------------------------------------------------- #
def gcn_forward_dense(
    x: Tensor,
    weight: Tensor,
    bias: Optional[Tensor],
    src: Tensor,
    dst: Tensor,
    w: Tensor,
    norm: str = "sym",
) -> Tensor:
    """稠密矩阵路径：H' = A_hat @ (X @ W) + b。空间 O(N^2)，只适合小图与验证。"""
    num_nodes = x.shape[0]
    a_hat = build_normalized_adjacency_dense(src, dst, w, num_nodes, norm)  # (N, N)
    h = x @ weight  # (N, F_in) @ (F_in, F_out) -> (N, F_out)
    out = a_hat @ h  # (N, N) @ (N, F_out) -> (N, F_out)
    if bias is not None:
        out = out + bias  # (F_out,) 广播到每一行
    return out


def gcn_forward_message_passing(
    x: Tensor,
    weight: Tensor,
    bias: Optional[Tensor],
    src: Tensor,
    dst: Tensor,
    w: Tensor,
    norm: str = "sym",
) -> Tensor:
    """消息传递路径：逐边取源节点特征 -> 乘系数 -> 按目标节点求和。空间 O(E * F_out)。"""
    num_nodes = x.shape[0]
    h = x @ weight  # 线性变换            (N, F_out)
    coef = compute_edge_norm_coefficients(src, dst, w, num_nodes, norm)  # (E',)
    messages = h[src] * coef.unsqueeze(-1)  # 消息 m_{j->i} = c_ij * h_j   (E', F_out)
    out = torch.zeros(num_nodes, weight.shape[1], dtype=h.dtype, device=h.device)
    out = out.index_add(0, dst, messages)  # 聚合 sum_{j->i} m_{j->i}      (N, F_out)
    if bias is not None:
        out = out + bias  # 更新：加偏置
    return out


# --------------------------------------------------------------------------- #
# 4. nn.Module 封装
# --------------------------------------------------------------------------- #
class ManualGCNLayer(nn.Module):
    """一层 GCN。接口与 PyG 的 GCNConv 类似：layer(x, edge_index, edge_weight=None)。

    参数
    ----
    in_features / out_features : 输入 / 输出特征维度
    bias            : 是否加偏置 b
    activation      : 节点更新时的非线性 sigma（如 torch.relu），None 表示不加
    norm            : "sym" | "both" | "right" | "none"，见 compute_edge_norm_coefficients
    self_loop_mode  : "add_remaining" | "add" | "none"，见 preprocess_edges
    duplicate_mode  : "sum" | "unique"，见 preprocess_edges
    implementation  : "message_passing"（默认，稀疏）| "dense"（稠密，验证用）

    初始化与 PyG / DGL 相同：W 用 Glorot 均匀分布，b 置 0。
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        activation: Optional[Callable[[Tensor], Tensor]] = None,
        norm: str = "sym",
        self_loop_mode: str = "add_remaining",
        duplicate_mode: str = "sum",
        implementation: str = "message_passing",
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("in_features 与 out_features 必须为正整数")
        if norm not in NORM_MODES:
            raise ValueError(f"norm 必须是 {NORM_MODES} 之一")
        if self_loop_mode not in SELF_LOOP_MODES:
            raise ValueError(f"self_loop_mode 必须是 {SELF_LOOP_MODES} 之一")
        if duplicate_mode not in DUPLICATE_MODES:
            raise ValueError(f"duplicate_mode 必须是 {DUPLICATE_MODES} 之一")
        if implementation not in ("message_passing", "dense"):
            raise ValueError('implementation 必须是 "message_passing" 或 "dense"')
        self.in_features = in_features
        self.out_features = out_features
        self.activation = activation
        self.norm = norm
        self.self_loop_mode = self_loop_mode
        self.duplicate_mode = duplicate_mode
        self.implementation = implementation
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(
        self, x: Tensor, edge_index: Tensor, edge_weight: Optional[Tensor] = None
    ) -> Tensor:
        validate_graph_inputs(x, edge_index, edge_weight)
        if x.shape[1] != self.in_features:
            raise ValueError(
                f"x 的特征维度应为 {self.in_features}，实际为 {x.shape[1]}"
            )
        src, dst, w = preprocess_edges(
            edge_index,
            num_nodes=x.shape[0],
            edge_weight=edge_weight,
            self_loop_mode=self.self_loop_mode,
            duplicate_mode=self.duplicate_mode,
            dtype=x.dtype,
        )
        forward_fn = (
            gcn_forward_dense
            if self.implementation == "dense"
            else gcn_forward_message_passing
        )
        out = forward_fn(x, self.weight, self.bias, src, dst, w, self.norm)
        if self.activation is not None:
            out = self.activation(out)  # 更新：非线性
        return out

    def extra_repr(self) -> str:
        return (
            f"{self.in_features}, {self.out_features}, bias={self.bias is not None}, "
            f"norm={self.norm!r}, self_loop_mode={self.self_loop_mode!r}, "
            f"duplicate_mode={self.duplicate_mode!r}, implementation={self.implementation!r}"
        )
