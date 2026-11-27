from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
from torch import Tensor


# --------------------------------------------------------------------------- #
# 1. NumPy 逐元素参考
# --------------------------------------------------------------------------- #
def reference_numpy_loops(
    x,
    edge_index,
    weight,
    bias=None,
    edge_weight=None,
    norm: str = "sym",
    self_loop_mode: str = "add_remaining",
    duplicate_mode: str = "sum",
) -> np.ndarray:
    """按公式用 float64 逐元素计算一层 GCN（不含激活）。返回 (N, F_out) 的 ndarray。"""
    x = np.asarray(x, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    edge_index = np.asarray(edge_index, dtype=np.int64).reshape(2, -1)
    n = x.shape[0]
    num_edges = edge_index.shape[1]
    if edge_weight is None:
        ew = [1.0] * num_edges
    else:
        ew = [float(v) for v in np.asarray(edge_weight, dtype=np.float64)]
    edges = [(int(edge_index[0, k]), int(edge_index[1, k]), ew[k]) for k in range(num_edges)]

    # 重复边
    if duplicate_mode == "unique":
        edges = [(s, d, 1.0) for (s, d) in sorted({(s, d) for (s, d, _) in edges})]

    # 邻接矩阵 A[dst, src]，自环按语义处理
    adj = np.zeros((n, n), dtype=np.float64)
    if self_loop_mode == "add_remaining":
        existing = {}
        for s, d, w in edges:
            if s == d:
                existing[s] = w  # 多条自环时后者覆盖前者
            else:
                adj[d, s] += w
        for i in range(n):
            adj[i, i] = existing.get(i, 1.0)
    else:
        for s, d, w in edges:
            adj[d, s] += w
        if self_loop_mode == "add":
            for i in range(n):
                adj[i, i] += 1.0
        elif self_loop_mode != "none":
            raise ValueError(self_loop_mode)

    # 归一化
    d_in = [sum(adj[i, j] for j in range(n)) for i in range(n)]
    d_out = [sum(adj[i, j] for i in range(n)) for j in range(n)]
    a_hat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            a = adj[i, j]
            if a == 0.0:
                continue
            if norm == "none":
                a_hat[i, j] = a
            elif norm == "right":
                a_hat[i, j] = a / d_in[i]
            elif norm == "sym":
                a_hat[i, j] = a / np.sqrt(d_in[i] * d_in[j])
            elif norm == "both":
                a_hat[i, j] = a / np.sqrt(d_in[i] * d_out[j])
            else:
                raise ValueError(norm)

    out = a_hat @ (x @ weight)
    if bias is not None:
        out = out + np.asarray(bias, dtype=np.float64)
    return out


# --------------------------------------------------------------------------- #
# 2. PyG GCNConv
# --------------------------------------------------------------------------- #
def pyg_is_available() -> bool:
    try:
        import torch_geometric  # noqa: F401

        return True
    except Exception:
        return False


def build_pyg_gcnconv(
    weight: Tensor,
    bias: Optional[Tensor],
    norm: str = "sym",
    self_loop_mode: str = "add_remaining",
):
    """构造一个与给定 (W, b) 参数完全相同的 PyG GCNConv。

    PyG 只对应本实现的三种配置：
      (norm="sym",  self_loop_mode="add_remaining") -> GCNConv(normalize=True,  add_self_loops=True)
      (norm="sym",  self_loop_mode="none")          -> GCNConv(normalize=True,  add_self_loops=False)
      (norm="none", self_loop_mode="none")          -> GCNConv(normalize=False, add_self_loops=False)
    PyG 的线性层权重形状是 (F_out, F_in)，所以要拷入 W 的转置。
    """
    from torch_geometric.nn import GCNConv

    table = {
        ("sym", "add_remaining"): (True, True),
        ("sym", "none"): (True, False),
        ("none", "none"): (False, False),
    }
    if (norm, self_loop_mode) not in table:
        raise ValueError(f"PyG GCNConv 没有与 norm={norm}, self_loop_mode={self_loop_mode} 对应的配置")
    normalize, add_self_loops = table[(norm, self_loop_mode)]
    in_features, out_features = weight.shape
    conv = GCNConv(
        in_features,
        out_features,
        add_self_loops=add_self_loops,
        normalize=normalize,
        bias=bias is not None,
    ).to(weight.dtype)
    with torch.no_grad():
        conv.lin.weight.copy_(weight.t())
        if bias is not None:
            conv.bias.copy_(bias)
    return conv


def reference_pyg_gcnconv(
    x: Tensor,
    edge_index: Tensor,
    weight: Tensor,
    bias: Optional[Tensor] = None,
    edge_weight: Optional[Tensor] = None,
    norm: str = "sym",
    self_loop_mode: str = "add_remaining",
) -> Tensor:
    conv = build_pyg_gcnconv(weight, bias, norm, self_loop_mode)
    return conv(x, edge_index, edge_weight)


# --------------------------------------------------------------------------- #
# 3. DGL GraphConv（本机未实测，仅在装有可用 DGL 的环境中运行）
# --------------------------------------------------------------------------- #
def dgl_is_available() -> bool:
    try:
        import dgl  # noqa: F401
        from dgl.nn.pytorch import GraphConv  # noqa: F401

        return True
    except Exception:
        return False


def reference_dgl_graphconv(
    x: Tensor,
    edge_index: Tensor,
    weight: Tensor,
    bias: Optional[Tensor] = None,
    add_self_loop: bool = True,
) -> Tensor:
    """DGL GraphConv(norm="both")。对应本实现的 norm="both"，
    add_self_loop=True 对应 self_loop_mode="add"，False 对应 "none"。

    注意：本函数在本次提交的环境中未运行过（没有可用的 DGL），仅供有 DGL 环境的验收者使用。
    """
    import dgl
    from dgl.nn.pytorch import GraphConv

    graph = dgl.graph((edge_index[0], edge_index[1]), num_nodes=x.shape[0])
    if add_self_loop:
        graph = dgl.add_self_loop(graph)
    in_features, out_features = weight.shape
    conv = GraphConv(
        in_features,
        out_features,
        norm="both",
        weight=True,
        bias=bias is not None,
        allow_zero_in_degree=True,
    ).to(weight.dtype)
    with torch.no_grad():
        conv.weight.copy_(weight)  # DGL 的权重形状就是 (F_in, F_out)
        if bias is not None:
            conv.bias.copy_(bias)
    return conv(graph, x)


def library_versions() -> Tuple[str, str]:
    """返回 (PyG 版本, DGL 版本)，未安装时为 '未安装'。"""
    try:
        import torch_geometric

        pyg = torch_geometric.__version__
    except Exception:
        pyg = "未安装"
    try:
        import dgl

        dgl_version = dgl.__version__ if dgl_is_available() else f"{dgl.__version__}（无 GraphConv，不可用）"
    except Exception:
        dgl_version = "未安装"
    return pyg, dgl_version
