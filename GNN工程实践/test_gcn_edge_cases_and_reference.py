"""边界情况与参考实现对照测试。运行：python -m pytest test_gcn_edge_cases_and_reference.py -v

覆盖：手算样例、孤立点、自环、重复边、空图、不同特征维度、有向图、带权图、
稠密/消息传递两条路径互相对照、与 NumPy 公式参考 / PyG GCNConv 对照、梯度对照、
置换等变性、谱性质、非法输入。
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from gcn_layer_manual import (
    ManualGCNLayer,
    build_normalized_adjacency_dense,
    compute_edge_norm_coefficients,
    preprocess_edges,
)
from gcn_reference_implementations import (
    build_pyg_gcnconv,
    dgl_is_available,
    pyg_is_available,
    reference_dgl_graphconv,
    reference_numpy_loops,
)

ATOL = {torch.float64: 1e-12, torch.float32: 1e-5}
DTYPES = [torch.float64, torch.float32]
requires_pyg = pytest.mark.skipif(not pyg_is_available(), reason="未安装 torch_geometric")
requires_dgl = pytest.mark.skipif(not dgl_is_available(), reason="环境中没有可用的 DGL（本机未实测）")


# ------------------------------- 工具函数 ---------------------------------- #
def undirected(pairs):
    """把无向边列表展开成双向 edge_index。"""
    src = [a for a, b in pairs] + [b for a, b in pairs]
    dst = [b for a, b in pairs] + [a for a, b in pairs]
    return torch.tensor([src, dst], dtype=torch.long)


def empty_edges():
    return torch.empty((2, 0), dtype=torch.long)


def make_layer(in_f, out_f, dtype=torch.float64, seed=0, **kwargs):
    torch.manual_seed(seed)
    layer = ManualGCNLayer(in_f, out_f, **kwargs).to(dtype)
    with torch.no_grad():  # 偏置默认是 0，改成随机值才能测出偏置相关的错误
        if layer.bias is not None:
            layer.bias.normal_()
    return layer


def random_messy_graph(num_nodes, num_edges, seed):
    """随机有向多重图：含重复边、自环；最后 2 个节点保证孤立。"""
    g = torch.Generator().manual_seed(seed)
    hi = max(num_nodes - 2, 1)
    edge_index = torch.randint(0, hi, (2, num_edges), generator=g)
    extra_loops = torch.randint(0, hi, (max(num_edges // 10, 1),), generator=g)
    edge_index = torch.cat([edge_index, torch.stack([extra_loops, extra_loops])], dim=1)
    edge_index = torch.cat([edge_index, edge_index[:, : num_edges // 5]], dim=1)  # 重复边
    return edge_index


def numpy_reference_of(layer, x, edge_index, edge_weight=None):
    return reference_numpy_loops(
        x.detach().numpy(),
        edge_index.numpy(),
        layer.weight.detach().numpy(),
        None if layer.bias is None else layer.bias.detach().numpy(),
        None if edge_weight is None else edge_weight.numpy(),
        norm=layer.norm,
        self_loop_mode=layer.self_loop_mode,
        duplicate_mode=layer.duplicate_mode,
    )


def assert_close(actual, expected, dtype):
    actual = actual.detach().double().numpy() if torch.is_tensor(actual) else np.asarray(actual)
    expected = expected.detach().double().numpy() if torch.is_tensor(expected) else np.asarray(expected)
    assert actual.shape == expected.shape, f"形状不一致 {actual.shape} vs {expected.shape}"
    np.testing.assert_allclose(actual, expected, rtol=0, atol=ATOL[dtype])


# ------------------------------ 1. 手算样例 -------------------------------- #
def test_hand_computed_path_graph():
    """路径图 0-1-2。加自环后度数 d~ = [2, 3, 2]，A_hat 可以手算。"""
    edge_index = undirected([(0, 1), (1, 2)])
    src, dst, w = preprocess_edges(edge_index, 3, dtype=torch.float64)
    a_hat = build_normalized_adjacency_dense(src, dst, w, 3, "sym")
    s = 1 / math.sqrt(6)
    expected = torch.tensor([[1 / 2, s, 0], [s, 1 / 3, s], [0, s, 1 / 2]], dtype=torch.float64)
    assert torch.allclose(a_hat, expected, atol=1e-15)

    # W = I, b = 0 时输出就是 A_hat @ X
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
    layer = ManualGCNLayer(2, 2, bias=False).double()
    with torch.no_grad():
        layer.weight.copy_(torch.eye(2))
    expected_out = torch.tensor(
        [[0.5, s], [2 * s, 1 / 3 + s], [0.5, s + 0.5]], dtype=torch.float64
    )
    assert torch.allclose(layer(x, edge_index), expected_out, atol=1e-15)


# ------------------------------- 2. 孤立点 --------------------------------- #
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("implementation", ["message_passing", "dense"])
def test_isolated_node_with_self_loop_keeps_own_feature(dtype, implementation):
    """有自环时孤立点 d~=1，输出 = x_i W + b（只看自己）。"""
    edge_index = undirected([(0, 1)])  # 节点 2、3 孤立
    x = torch.randn(4, 5, dtype=dtype, generator=torch.Generator().manual_seed(1))
    layer = make_layer(5, 3, dtype, implementation=implementation)
    out = layer(x, edge_index)
    expected = x[2:] @ layer.weight + layer.bias
    assert_close(out[2:], expected, dtype)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("norm", ["sym", "both", "right", "none"])
@pytest.mark.parametrize("implementation", ["message_passing", "dense"])
def test_isolated_node_without_self_loop_outputs_bias(dtype, norm, implementation):
    """无自环时孤立点度数为 0：不能出现 inf/nan，聚合结果为 0，输出 = b。"""
    edge_index = undirected([(0, 1)])
    x = torch.randn(4, 5, dtype=dtype, generator=torch.Generator().manual_seed(2))
    layer = make_layer(5, 3, dtype, norm=norm, self_loop_mode="none", implementation=implementation)
    out = layer(x, edge_index)
    assert torch.isfinite(out).all()
    assert_close(out[2:], layer.bias.expand(2, 3), dtype)
    assert_close(out, numpy_reference_of(layer, x, edge_index), dtype)


# -------------------------------- 3. 自环 ---------------------------------- #
def test_existing_self_loop_not_double_counted_in_add_remaining():
    """默认模式下，输入里已有的自环不会被重复计数：与去掉自环的图结果相同。"""
    base = undirected([(0, 1), (1, 2)])
    with_loops = torch.cat([base, torch.tensor([[1, 2, 2], [1, 2, 2]])], dim=1)  # 节点 2 有两条自环
    x = torch.randn(3, 4, dtype=torch.float64)
    layer = make_layer(4, 2)
    assert_close(layer(x, with_loops), layer(x, base), torch.float64)


def test_add_mode_gives_diagonal_two_for_existing_self_loop():
    """"add" 模式严格 A~ = A + I：原本有自环的节点对角线为 2。"""
    edge_index = torch.cat([undirected([(0, 1)]), torch.tensor([[1], [1]])], dim=1)
    src, dst, w = preprocess_edges(edge_index, 2, self_loop_mode="add", dtype=torch.float64)
    adj = build_normalized_adjacency_dense(src, dst, w, 2, "none")
    assert adj.tolist() == [[1.0, 1.0], [1.0, 2.0]]


@pytest.mark.parametrize("self_loop_mode", ["add_remaining", "add", "none"])
@pytest.mark.parametrize("norm", ["sym", "both", "right", "none"])
def test_self_loop_modes_match_numpy_reference(self_loop_mode, norm):
    edge_index = random_messy_graph(12, 40, seed=3)
    x = torch.randn(12, 6, dtype=torch.float64)
    for implementation in ("message_passing", "dense"):
        layer = make_layer(6, 4, norm=norm, self_loop_mode=self_loop_mode, implementation=implementation)
        assert_close(layer(x, edge_index), numpy_reference_of(layer, x, edge_index), torch.float64)


def test_graph_with_only_self_loops():
    """只有自环的图：默认模式下每个节点只看自己，输出 = XW + b。"""
    edge_index = torch.tensor([[0, 1, 2], [0, 1, 2]])
    x = torch.randn(3, 4, dtype=torch.float64)
    layer = make_layer(4, 2)
    assert_close(layer(x, edge_index), x @ layer.weight + layer.bias, torch.float64)


# ------------------------------- 4. 重复边 --------------------------------- #
def test_duplicate_edges_sum_equals_weighted_edge():
    """"sum" 语义：一条边重复 3 次 == 一条权重为 3 的边。"""
    single = undirected([(0, 1), (1, 2)])
    tripled = torch.cat([single, undirected([(0, 1)]), undirected([(0, 1)])], dim=1)
    weights = torch.tensor([3.0, 1.0, 3.0, 1.0], dtype=torch.float64)
    x = torch.randn(3, 4, dtype=torch.float64)
    layer = make_layer(4, 2)
    assert_close(layer(x, tripled), layer(x, single, weights), torch.float64)
    # 而且确实与不重复时不同（否则说明重复边被悄悄忽略了）
    assert not torch.allclose(layer(x, tripled), layer(x, single))


def test_duplicate_edges_unique_equals_simple_graph():
    """"unique" 语义：重复边去重后与简单图结果相同。"""
    single = undirected([(0, 1), (1, 2)])
    tripled = torch.cat([single, undirected([(0, 1)]), undirected([(0, 1)])], dim=1)
    x = torch.randn(3, 4, dtype=torch.float64)
    plain = make_layer(4, 2)
    dedup = make_layer(4, 2, duplicate_mode="unique")
    assert_close(dedup(x, tripled), plain(x, single), torch.float64)
    assert_close(dedup(x, tripled), numpy_reference_of(dedup, x, tripled), torch.float64)


def test_unique_mode_rejects_edge_weight():
    layer = make_layer(4, 2, duplicate_mode="unique")
    with pytest.raises(ValueError):
        layer(torch.randn(3, 4, dtype=torch.float64), undirected([(0, 1)]), torch.ones(2, dtype=torch.float64))


# -------------------------------- 5. 空图 ---------------------------------- #
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("implementation", ["message_passing", "dense"])
@pytest.mark.parametrize("norm", ["sym", "both", "right", "none"])
@pytest.mark.parametrize("self_loop_mode", ["add_remaining", "add", "none"])
def test_empty_graph_zero_nodes(dtype, implementation, norm, self_loop_mode):
    """N = 0：输出形状 (0, F_out)，不报错，且仍可反向传播。"""
    layer = make_layer(5, 3, dtype, norm=norm, self_loop_mode=self_loop_mode, implementation=implementation)
    out = layer(torch.empty(0, 5, dtype=dtype), empty_edges())
    assert out.shape == (0, 3) and out.dtype == dtype
    out.sum().backward()
    assert layer.weight.grad is not None and torch.all(layer.weight.grad == 0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("implementation", ["message_passing", "dense"])
def test_empty_graph_no_edges(dtype, implementation):
    """N > 0, E = 0：有自环时退化成 MLP 的一层 (XW + b)；无自环时每个节点都输出 b。"""
    x = torch.randn(6, 5, dtype=dtype, generator=torch.Generator().manual_seed(4))
    layer = make_layer(5, 3, dtype, implementation=implementation)
    assert_close(layer(x, empty_edges()), x @ layer.weight + layer.bias, dtype)

    no_loop = make_layer(5, 3, dtype, self_loop_mode="none", implementation=implementation)
    assert_close(no_loop(x, empty_edges()), no_loop.bias.expand(6, 3), dtype)


def test_single_node_graph():
    x = torch.randn(1, 4, dtype=torch.float64)
    layer = make_layer(4, 2)
    assert_close(layer(x, empty_edges()), x @ layer.weight + layer.bias, torch.float64)


# ---------------------------- 6. 不同特征维度 ------------------------------ #
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("in_f,out_f", [(1, 1), (1, 8), (8, 1), (16, 4), (7, 7), (128, 3), (3, 64)])
def test_feature_dimensions(dtype, in_f, out_f):
    edge_index = random_messy_graph(15, 50, seed=in_f * 100 + out_f)
    x = torch.randn(15, in_f, dtype=dtype, generator=torch.Generator().manual_seed(5))
    sparse = make_layer(in_f, out_f, dtype)
    dense = make_layer(in_f, out_f, dtype, implementation="dense")
    out = sparse(x, edge_index)
    assert out.shape == (15, out_f) and out.dtype == dtype
    assert_close(out, dense(x, edge_index), dtype)
    assert_close(out, numpy_reference_of(sparse, x, edge_index), dtype)


def test_wrong_feature_dimension_raises():
    layer = make_layer(4, 2)
    with pytest.raises(ValueError, match="特征维度"):
        layer(torch.randn(3, 5, dtype=torch.float64), undirected([(0, 1)]))


# ---------------------- 7. 稠密路径 vs 消息传递路径 ------------------------- #
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("norm", ["sym", "both", "right", "none"])
def test_dense_equals_message_passing_on_random_graphs(dtype, seed, norm):
    num_nodes = 30
    edge_index = random_messy_graph(num_nodes, 120, seed)
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(num_nodes, 9, dtype=dtype, generator=g)
    edge_weight = torch.rand(edge_index.shape[1], dtype=dtype, generator=g) + 0.1
    sparse = make_layer(9, 5, dtype, seed=seed, norm=norm)
    dense = make_layer(9, 5, dtype, seed=seed, norm=norm, implementation="dense")
    assert_close(sparse(x, edge_index), dense(x, edge_index), dtype)
    assert_close(sparse(x, edge_index, edge_weight), dense(x, edge_index, edge_weight), dtype)
    assert_close(
        sparse(x, edge_index, edge_weight), numpy_reference_of(sparse, x, edge_index, edge_weight), dtype
    )


def test_edge_coefficients_match_dense_matrix_entries():
    """逐边系数按 (dst, src) 累加后应等于稠密 A_hat 的对应元素。"""
    edge_index = random_messy_graph(10, 30, seed=7)
    src, dst, w = preprocess_edges(edge_index, 10, dtype=torch.float64)
    for norm in ("sym", "both", "right", "none"):
        coef = compute_edge_norm_coefficients(src, dst, w, 10, norm)
        scattered = torch.zeros(10, 10, dtype=torch.float64).index_put((dst, src), coef, accumulate=True)
        assert torch.allclose(scattered, build_normalized_adjacency_dense(src, dst, w, 10, norm), atol=1e-14)


# ----------------------------- 8. 对照 PyG --------------------------------- #
@requires_pyg
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize(
    "norm,self_loop_mode", [("sym", "add_remaining"), ("sym", "none"), ("none", "none")]
)
def test_matches_pyg_gcnconv_forward(dtype, seed, norm, self_loop_mode):
    """随机有向多重图（含自环、重复边、孤立点），无权 + 带权，与 PyG GCNConv 逐元素对比。"""
    num_nodes = 40
    edge_index = random_messy_graph(num_nodes, 150, seed)
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(num_nodes, 12, dtype=dtype, generator=g)
    edge_weight = torch.rand(edge_index.shape[1], dtype=dtype, generator=g) + 0.1
    layer = make_layer(12, 7, dtype, seed=seed, norm=norm, self_loop_mode=self_loop_mode)
    conv = build_pyg_gcnconv(layer.weight.detach(), layer.bias.detach(), norm, self_loop_mode)
    tol = 1e-10 if dtype == torch.float64 else 1e-5
    with torch.no_grad():
        for ew in (None, edge_weight):
            diff = (layer(x, edge_index, ew) - conv(x, edge_index, ew)).abs().max().item()
            assert diff < tol, f"与 PyG 最大绝对误差 {diff}"


@requires_pyg
def test_matches_pyg_gcnconv_gradients():
    """同一损失函数下，W、b、X 的梯度与 PyG 一致（验证反向传播也正确）。"""
    edge_index = random_messy_graph(25, 90, seed=11)
    x = torch.randn(25, 6, dtype=torch.float64)
    target = torch.randn(25, 4, dtype=torch.float64)
    layer = make_layer(6, 4)
    conv = build_pyg_gcnconv(layer.weight.detach(), layer.bias.detach())

    x1 = x.clone().requires_grad_(True)
    ((torch.relu(layer(x1, edge_index)) - target) ** 2).mean().backward()
    x2 = x.clone().requires_grad_(True)
    ((torch.relu(conv(x2, edge_index)) - target) ** 2).mean().backward()

    assert torch.allclose(layer.weight.grad, conv.lin.weight.grad.t(), atol=1e-12)
    assert torch.allclose(layer.bias.grad, conv.bias.grad, atol=1e-12)
    assert torch.allclose(x1.grad, x2.grad, atol=1e-12)


@requires_pyg
@pytest.mark.parametrize("case", ["isolated", "self_loops", "duplicates", "no_edges", "zero_nodes"])
def test_matches_pyg_on_named_edge_cases(case):
    graphs = {
        "isolated": (5, undirected([(0, 1), (1, 2)])),
        "self_loops": (4, torch.cat([undirected([(0, 1), (2, 3)]), torch.tensor([[0, 3, 3], [0, 3, 3]])], dim=1)),
        "duplicates": (4, torch.cat([undirected([(0, 1), (1, 2), (2, 3)])] * 3, dim=1)),
        "no_edges": (5, empty_edges()),
        "zero_nodes": (0, empty_edges()),
    }
    num_nodes, edge_index = graphs[case]
    x = torch.randn(num_nodes, 6, dtype=torch.float64)
    layer = make_layer(6, 3)
    conv = build_pyg_gcnconv(layer.weight.detach(), layer.bias.detach())
    with torch.no_grad():
        ours, theirs = layer(x, edge_index), conv(x, edge_index)
    assert ours.shape == theirs.shape == (num_nodes, 3)
    assert torch.allclose(ours, theirs, atol=1e-12)


# ---------------------- 9. 有向图："sym" 与 "both" 的差异 -------------------- #
def test_sym_and_both_agree_on_undirected_but_differ_on_directed():
    x = torch.randn(4, 3, dtype=torch.float64)
    sym, both = make_layer(3, 2, norm="sym"), make_layer(3, 2, norm="both")

    undirected_edges = undirected([(0, 1), (1, 2), (2, 3)])
    assert_close(sym(x, undirected_edges), both(x, undirected_edges), torch.float64)

    directed_edges = torch.tensor([[0, 0, 0, 1], [1, 2, 3, 2]])  # 0 出度 3、入度 0
    out_sym, out_both = sym(x, directed_edges), both(x, directed_edges)
    assert not torch.allclose(out_sym, out_both)
    assert_close(out_sym, numpy_reference_of(sym, x, directed_edges), torch.float64)
    assert_close(out_both, numpy_reference_of(both, x, directed_edges), torch.float64)


@requires_dgl
@pytest.mark.parametrize("add_self_loop", [True, False])
def test_matches_dgl_graphconv(add_self_loop):
    """与 DGL GraphConv(norm='both') 对照。本机无可用 DGL，此用例在本次提交中被跳过。"""
    edge_index = random_messy_graph(30, 100, seed=13)
    x = torch.randn(30, 8, dtype=torch.float64)
    layer = make_layer(8, 4, norm="both", self_loop_mode="add" if add_self_loop else "none")
    with torch.no_grad():
        theirs = reference_dgl_graphconv(x, edge_index, layer.weight, layer.bias, add_self_loop)
        assert torch.allclose(layer(x, edge_index), theirs, atol=1e-10)


# ------------------------------ 10. 数学性质 -------------------------------- #
def test_permutation_equivariance():
    """节点重新编号后，输出按相同置换重排：f(PX, PAP^T) = P f(X, A)。"""
    num_nodes = 20
    edge_index = random_messy_graph(num_nodes, 70, seed=17)
    x = torch.randn(num_nodes, 5, dtype=torch.float64)
    perm = torch.randperm(num_nodes, generator=torch.Generator().manual_seed(17))
    inverse = torch.empty_like(perm)
    inverse[perm] = torch.arange(num_nodes)  # 旧编号 i -> 新编号 inverse[i]
    layer = make_layer(5, 3)
    out = layer(x, edge_index)
    out_permuted = layer(x[perm], inverse[edge_index])
    assert_close(out_permuted, out[perm], torch.float64)


def test_edge_order_invariance():
    edge_index = random_messy_graph(20, 70, seed=19)
    # 只打乱非自环边之间的相对顺序不影响结果（求和满足交换律）
    shuffle = torch.randperm(edge_index.shape[1], generator=torch.Generator().manual_seed(19))
    x = torch.randn(20, 5, dtype=torch.float64)
    layer = make_layer(5, 3)
    assert torch.allclose(layer(x, edge_index), layer(x, edge_index[:, shuffle]), atol=1e-12)


def test_symmetric_normalized_adjacency_spectrum_in_unit_interval():
    """无向图 + 自环：A_hat 对称，特征值落在 (-1, 1]，最大特征值为 1（保证多层堆叠不发散）。"""
    g = torch.Generator().manual_seed(23)
    pairs = torch.randint(0, 25, (60, 2), generator=g).tolist()
    edge_index = undirected([(a, b) for a, b in pairs if a != b])
    src, dst, w = preprocess_edges(edge_index, 25, dtype=torch.float64)
    a_hat = build_normalized_adjacency_dense(src, dst, w, 25, "sym")
    assert torch.allclose(a_hat, a_hat.t(), atol=1e-14)
    eigenvalues = torch.linalg.eigvalsh(a_hat)
    assert eigenvalues.max().item() == pytest.approx(1.0, abs=1e-10)
    assert eigenvalues.min().item() > -1.0


def test_right_normalization_rows_sum_to_one():
    """"right"（D^{-1}A）归一化：入度 > 0 的行和为 1，即邻居加权平均。"""
    edge_index = random_messy_graph(15, 50, seed=29)
    src, dst, w = preprocess_edges(edge_index, 15, self_loop_mode="none", dtype=torch.float64)
    a_hat = build_normalized_adjacency_dense(src, dst, w, 15, "right")
    row_sums = a_hat.sum(dim=1)
    has_in_edge = torch.zeros(15, dtype=torch.bool)
    has_in_edge[dst] = True
    assert torch.allclose(row_sums[has_in_edge], torch.ones(int(has_in_edge.sum()), dtype=torch.float64))
    assert torch.all(row_sums[~has_in_edge] == 0)


# --------------------------- 11. 更新步骤与接口 ----------------------------- #
def test_activation_and_no_bias():
    edge_index = undirected([(0, 1), (1, 2)])
    x = torch.randn(3, 4, dtype=torch.float64)
    plain = make_layer(4, 6, bias=False)
    relu = make_layer(4, 6, bias=False, activation=torch.relu)
    assert plain.bias is None
    assert torch.equal(relu(x, edge_index), torch.relu(plain(x, edge_index)))
    assert (relu(x, edge_index) >= 0).all()


def test_parameter_shapes_and_init():
    layer = ManualGCNLayer(10, 4)
    assert layer.weight.shape == (10, 4) and layer.bias.shape == (4,)
    bound = math.sqrt(6 / (10 + 4))  # Glorot 均匀分布的上界
    assert layer.weight.abs().max().item() <= bound
    assert torch.all(layer.bias == 0)
    assert sum(p.numel() for p in layer.parameters()) == 10 * 4 + 4


# ------------------------------ 12. 非法输入 -------------------------------- #
@pytest.mark.parametrize(
    "x,edge_index,edge_weight",
    [
        (torch.randn(3, 4), torch.tensor([[0, 3], [1, 0]]), None),  # 节点编号越界
        (torch.randn(3, 4), torch.tensor([[0, -1], [1, 0]]), None),  # 负编号
        (torch.randn(3, 4), torch.tensor([0, 1, 2]), None),  # edge_index 形状错误
        (torch.randn(3, 4), torch.tensor([[0.0, 1.0], [1.0, 0.0]]), None),  # 非整数编号
        (torch.randn(4), torch.tensor([[0], [1]]), None),  # x 不是二维
        (torch.randn(3, 4), torch.tensor([[0, 1], [1, 0]]), torch.ones(3)),  # 边权长度不符
        (torch.randn(3, 4), torch.tensor([[0, 1], [1, 0]]), torch.tensor([1.0, -1.0])),  # 负边权
    ],
)
def test_invalid_inputs_raise(x, edge_index, edge_weight):
    layer = ManualGCNLayer(4, 2)
    with pytest.raises(ValueError):
        layer(x, edge_index, edge_weight)


@pytest.mark.parametrize(
    "kwargs", [{"norm": "bad"}, {"self_loop_mode": "bad"}, {"duplicate_mode": "bad"}, {"implementation": "bad"}]
)
def test_invalid_options_raise(kwargs):
    with pytest.raises(ValueError):
        ManualGCNLayer(4, 2, **kwargs)
