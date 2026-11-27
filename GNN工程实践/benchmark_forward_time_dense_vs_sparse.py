from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import torch

from gcn_layer_manual import ManualGCNLayer
from gcn_reference_implementations import build_pyg_gcnconv, pyg_is_available

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

CONFIGS = [(1_000, 10_000), (5_000, 50_000), (10_000, 100_000)]  # (节点数, 有向边数)
IN_F, OUT_F = 64, 32
WARMUP, REPEATS = 3, 20
RESULTS_DIR = Path(__file__).parent / "results"


def median_ms(fn) -> float:
    for _ in range(WARMUP):
        fn()
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def main() -> None:
    torch.manual_seed(0)
    have_pyg = pyg_is_available()
    print(f"torch {torch.__version__} | 设备 cpu | 线程数 {torch.get_num_threads()} | 精度 float32 | "
          f"F_in={IN_F}, F_out={OUT_F} | 预热 {WARMUP} 次，计时 {REPEATS} 次取中位数\n")
    print(f"{'节点数':<10}{'边数':<10}{'稠密(ms)':<14}{'消息传递(ms)':<16}{'PyG(ms)':<12}{'三者最大输出差':<16}")
    rows = []
    with torch.no_grad():
        for num_nodes, num_edges in CONFIGS:
            x = torch.randn(num_nodes, IN_F)
            edge_index = torch.randint(0, num_nodes, (2, num_edges))
            sparse = ManualGCNLayer(IN_F, OUT_F)
            dense = ManualGCNLayer(IN_F, OUT_F, implementation="dense")
            dense.load_state_dict(sparse.state_dict())
            out_sparse = sparse(x, edge_index)
            diff = float((out_sparse - dense(x, edge_index)).abs().max())
            t_dense = median_ms(lambda: dense(x, edge_index))
            t_sparse = median_ms(lambda: sparse(x, edge_index))
            t_pyg = None
            if have_pyg:
                conv = build_pyg_gcnconv(sparse.weight, sparse.bias)
                diff = max(diff, float((out_sparse - conv(x, edge_index)).abs().max()))
                t_pyg = median_ms(lambda: conv(x, edge_index))
            rows.append({"num_nodes": num_nodes, "num_edges": num_edges, "dense_ms": t_dense,
                         "message_passing_ms": t_sparse, "pyg_ms": t_pyg, "max_abs_output_diff": diff})
            pyg_text = "未安装" if t_pyg is None else f"{t_pyg:.3f}"
            print(f"{num_nodes:<10}{num_edges:<10}{t_dense:<14.3f}{t_sparse:<16.3f}{pyg_text:<12}{diff:<16.2e}")

    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / "benchmark_results.json"
    path.write_text(
        json.dumps({"device": "cpu", "dtype": "float32", "threads": torch.get_num_threads(),
                    "torch": torch.__version__, "in_features": IN_F, "out_features": OUT_F,
                    "warmup": WARMUP, "repeats": REPEATS, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n结果已写入 {path.name}")


if __name__ == "__main__":
    main()
