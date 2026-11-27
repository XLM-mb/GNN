from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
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
    library_versions,
    pyg_is_available,
    reference_dgl_graphconv,
    reference_numpy_loops,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
torch.set_printoptions(precision=4, sci_mode=False, linewidth=120)
RESULTS_DIR = Path(__file__).parent / "results"


def show(name: str, tensor: torch.Tensor, note: str = "") -> None:
    print(f"\n{name}  形状={tuple(tensor.shape)}  {note}")
    print(tensor)


def step_by_step_demo() -> None:
    print("=" * 78)
    print("第一部分：逐步演示（5 个节点，F_in=3，F_out=2，float64）")
    print("=" * 78)
    print(
        "图：无向边 0-1、1-2；边 0-1 重复出现一次（多重边）；节点 2 自带一条自环；"
        "节点 3、4 孤立。"
    )
    edge_index = torch.tensor(
        [[0, 1, 1, 2, 0, 1, 2],   # src
         [1, 0, 2, 1, 1, 0, 2]],  # dst
        dtype=torch.long,
    )
    num_nodes, in_f, out_f = 5, 3, 2
    x = torch.arange(1, num_nodes * in_f + 1, dtype=torch.float64).reshape(num_nodes, in_f) / 10
    weight = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]], dtype=torch.float64)
    bias = torch.tensor([0.1, -0.1], dtype=torch.float64)

    show("输入 X", x, "(N, F_in)")
    show("edge_index", edge_index, "(2, E)，第 0 行 src，第 1 行 dst")
    show("权重 W", weight, "(F_in, F_out)")
    show("偏置 b", bias, "(F_out,)")

    print("\n--- 步骤 1：边预处理（重复边保留=按权重累加；已有自环去掉后每个节点补一条）---")
    src, dst, w = preprocess_edges(edge_index, num_nodes, dtype=torch.float64)
    show("src", src, "(E',)  E' = 6 条非自环边 + 5 条自环 = 11")
    show("dst", dst, "(E',)")
    show("w", w, "(E',)")

    print("\n--- 步骤 2：归一化 ---")
    adj = build_normalized_adjacency_dense(src, dst, w, num_nodes, "none")
    show("A~ = A + I", adj, "(N, N)，A~[dst, src]；0-1 之间重复边使该元素为 2")
    deg = adj.sum(dim=1)
    show("度 d~ = A~ 的行和", deg, "(N,)  孤立点因自环度数为 1")
    show("d~^(-1/2)", deg.pow(-0.5), "(N,)")
    a_hat = build_normalized_adjacency_dense(src, dst, w, num_nodes, "sym")
    show("A_hat = D~^(-1/2) A~ D~^(-1/2)", a_hat, "(N, N)")
    coef = compute_edge_norm_coefficients(src, dst, w, num_nodes, "sym")
    show("逐边系数 c_ij = w_ij / sqrt(d_i d_j)", coef, "(E',)  消息传递路径用它代替 A_hat")

    print("\n--- 步骤 3：线性变换 ---")
    h = x @ weight
    show("H = X W", h, "(N, F_in) @ (F_in, F_out) -> (N, F_out)")

    print("\n--- 步骤 4：消息传递（两条路径）---")
    out_dense = a_hat @ h
    show("稠密路径  A_hat @ H", out_dense, "(N, N) @ (N, F_out) -> (N, F_out)")
    messages = h[src] * coef.unsqueeze(-1)
    show("消息 m = c * H[src]", messages, "(E', F_out)")
    out_sparse = torch.zeros(num_nodes, out_f, dtype=torch.float64).index_add(0, dst, messages)
    show("按 dst 求和聚合", out_sparse, "(N, F_out)")
    print(f"\n两条路径最大绝对误差：{(out_dense - out_sparse).abs().max().item():.3e}")

    print("\n--- 步骤 5：节点更新 ---")
    out = torch.relu(out_sparse + bias)
    show("H' = ReLU(聚合结果 + b)", out, "(N, F_out)")
    print(
        "\n检查孤立点：节点 3、4 的输出应等于 ReLU(x_i W + b)："
        f"\n{torch.relu(x[3:] @ weight + bias)}"
    )

    layer = ManualGCNLayer(in_f, out_f, activation=torch.relu).double()
    with torch.no_grad():
        layer.weight.copy_(weight)
        layer.bias.copy_(bias)
        module_out = layer(x, edge_index)
    print(f"\nManualGCNLayer 模块输出与上面逐步结果的最大绝对误差：{(module_out - out).abs().max().item():.3e}")


def build_cases():
    def und(pairs):
        s = [a for a, b in pairs] + [b for a, b in pairs]
        d = [b for a, b in pairs] + [a for a, b in pairs]
        return torch.tensor([s, d], dtype=torch.long)

    empty = torch.empty((2, 0), dtype=torch.long)
    g = torch.Generator().manual_seed(0)
    random_edges = torch.randint(0, 198, (2, 1000), generator=g)  # 节点 198、199 孤立
    random_edges = torch.cat([random_edges, random_edges[:, :200]], dim=1)  # 200 条重复边
    loops = torch.randint(0, 198, (50,), generator=g)
    random_edges = torch.cat([random_edges, torch.stack([loops, loops])], dim=1)  # 50 条自环
    return [
        ("普通无向图(路径 0-1-2-3)", 4, und([(0, 1), (1, 2), (2, 3)]), 8, 4),
        ("孤立点(节点 3、4 无边)", 5, und([(0, 1), (1, 2)]), 8, 4),
        ("自环(输入已含自环，节点 3 有两条)", 4,
         torch.cat([und([(0, 1), (2, 3)]), torch.tensor([[0, 3, 3], [0, 3, 3]])], dim=1), 8, 4),
        ("重复边(每条边出现 3 次)", 4, torch.cat([und([(0, 1), (1, 2), (2, 3)])] * 3, dim=1), 8, 4),
        ("空图 N=5, E=0", 5, empty, 8, 4),
        ("空图 N=0, E=0", 0, empty, 8, 4),
        ("有向图(星形 0->1,2,3 加 1->2)", 4, torch.tensor([[0, 0, 0, 1], [1, 2, 3, 2]]), 8, 4),
        ("特征维度 1 -> 1", 4, und([(0, 1), (1, 2), (2, 3)]), 1, 1),
        ("特征维度 128 -> 3", 4, und([(0, 1), (1, 2), (2, 3)]), 128, 3),
        ("特征维度 3 -> 64", 4, und([(0, 1), (1, 2), (2, 3)]), 3, 64),
        ("随机有向多重图 N=200, E=1250", 200, random_edges, 32, 16),
    ]


def comparison_table() -> list:
    print("\n" + "=" * 78)
    print("第二部分：边界图上与参考实现的最大绝对误差（norm=sym，self_loop_mode=add_remaining）")
    print("=" * 78)
    have_pyg, have_dgl = pyg_is_available(), dgl_is_available()
    rows = []
    for dtype in (torch.float64, torch.float32):
        dtype_name = "float64" if dtype == torch.float64 else "float32"
        print(f"\n[{dtype_name}]")
        print(f"{'用例':<38}{'输出形状':<12}{'稠密vs消息传递':<16}{'vs NumPy公式':<14}{'vs PyG':<12}")
        for name, n, edge_index, in_f, out_f in build_cases():
            torch.manual_seed(0)
            x = torch.randn(n, in_f, dtype=dtype)
            sparse = ManualGCNLayer(in_f, out_f).to(dtype)
            with torch.no_grad():
                sparse.bias.normal_()
            dense = ManualGCNLayer(in_f, out_f, implementation="dense").to(dtype)
            dense.load_state_dict(sparse.state_dict())
            with torch.no_grad():
                out = sparse(x, edge_index)
                err_dense = max_abs(out, dense(x, edge_index))
                ref = reference_numpy_loops(
                    x.numpy(), edge_index.numpy(), sparse.weight.numpy(), sparse.bias.numpy()
                )
                err_numpy = max_abs(out.double(), torch.from_numpy(ref))
                err_pyg = None
                if have_pyg:
                    conv = build_pyg_gcnconv(sparse.weight, sparse.bias)
                    err_pyg = max_abs(out, conv(x, edge_index))
            finite = bool(torch.isfinite(out).all())
            rows.append(
                {
                    "case": name, "dtype": dtype_name, "num_nodes": n,
                    "num_edges": int(edge_index.shape[1]), "in_features": in_f,
                    "out_features": out_f, "output_shape": list(out.shape),
                    "all_finite": finite, "max_abs_err_dense_vs_message_passing": err_dense,
                    "max_abs_err_vs_numpy_formula": err_numpy, "max_abs_err_vs_pyg": err_pyg,
                }
            )
            pyg_text = "未安装" if err_pyg is None else f"{err_pyg:.2e}"
            print(
                f"{name:<38}{str(tuple(out.shape)):<12}{err_dense:<16.2e}{err_numpy:<14.2e}{pyg_text:<12}"
            )

    print("\n有向图上 norm='sym'（PyG 语义）与 norm='both'（DGL 语义）的差异：")
    edge_index = torch.tensor([[0, 0, 0, 1], [1, 2, 3, 2]])
    torch.manual_seed(0)
    x = torch.randn(4, 8, dtype=torch.float64)
    sym = ManualGCNLayer(8, 4, norm="sym").double()
    both = ManualGCNLayer(8, 4, norm="both", self_loop_mode="add").double()
    both.load_state_dict(sym.state_dict())
    with torch.no_grad():
        o_sym, o_both = sym(x, edge_index), both(x, edge_index)
        ref_both = reference_numpy_loops(
            x.numpy(), edge_index.numpy(), both.weight.numpy(), both.bias.numpy(),
            norm="both", self_loop_mode="add",
        )
    directed = {
        "max_abs_diff_sym_vs_both": max_abs(o_sym, o_both),
        "max_abs_err_both_vs_numpy_formula": max_abs(o_both, torch.from_numpy(ref_both)),
        "max_abs_err_both_vs_dgl": None,
    }
    print(f"  sym 与 both 输出的最大绝对差：{directed['max_abs_diff_sym_vs_both']:.4f}（非零，说明两种约定在有向图上确实不同）")
    print(f"  both 与 NumPy 公式参考的最大绝对误差：{directed['max_abs_err_both_vs_numpy_formula']:.2e}")
    if have_dgl:
        with torch.no_grad():
            directed["max_abs_err_both_vs_dgl"] = max_abs(
                o_both, reference_dgl_graphconv(x, edge_index, both.weight, both.bias, True)
            )
        print(f"  both 与 DGL GraphConv 的最大绝对误差：{directed['max_abs_err_both_vs_dgl']:.2e}")
    else:
        print("  DGL GraphConv：环境中没有可用的 DGL，【未实测】。")
    return rows, directed


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    assert a.shape == b.shape, f"形状不一致 {tuple(a.shape)} vs {tuple(b.shape)}"
    if a.numel() == 0:
        return 0.0
    return float((a.double() - b.double()).abs().max())


def main() -> None:
    pyg_version, dgl_version = library_versions()
    print(f"torch {torch.__version__} | numpy {np.__version__} | torch_geometric {pyg_version} | dgl {dgl_version}")
    step_by_step_demo()
    rows, directed = comparison_table()
    RESULTS_DIR.mkdir(exist_ok=True)
    payload = {
        "versions": {"torch": torch.__version__, "numpy": np.__version__,
                     "torch_geometric": pyg_version, "dgl": dgl_version},
        "edge_case_comparison": rows,
        "directed_graph_sym_vs_both": directed,
    }
    path = RESULTS_DIR / "verification_results.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    worst = max(
        max(r["max_abs_err_dense_vs_message_passing"], r["max_abs_err_vs_numpy_formula"], r["max_abs_err_vs_pyg"] or 0.0)
        for r in rows if r["dtype"] == "float64"
    )
    print(f"\nfloat64 下所有用例、所有参考实现的最大绝对误差：{worst:.2e}")
    print(f"结果已写入 {path.name}")


if __name__ == "__main__":
    main()
