from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import networkx as nx
import torch
import torch.nn.functional as F
from torch import nn

from gcn_layer_manual import ManualGCNLayer
from gcn_reference_implementations import pyg_is_available

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SEEDS = list(range(10))
HIDDEN = 16
EPOCHS = 200
LR = 0.01
WEIGHT_DECAY = 5e-4
TRAIN_PER_CLASS = 2
VAL_PER_CLASS = 4
RESULTS_DIR = Path(__file__).parent / "results"


def load_karate_club():
    graph = nx.karate_club_graph()
    num_nodes = graph.number_of_nodes()
    pairs = sorted(graph.edges())
    src = [a for a, b in pairs] + [b for a, b in pairs]
    dst = [b for a, b in pairs] + [a for a, b in pairs]
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    labels = torch.tensor(
        [0 if graph.nodes[i]["club"] == "Mr. Hi" else 1 for i in range(num_nodes)]
    )
    features = torch.eye(num_nodes)
    return features, edge_index, labels


def stratified_split(labels: torch.Tensor, seed: int):
    generator = torch.Generator().manual_seed(seed)
    train, val, test = [], [], []
    for cls in labels.unique().tolist():
        nodes = (labels == cls).nonzero().flatten()
        nodes = nodes[torch.randperm(len(nodes), generator=generator)]
        train += nodes[:TRAIN_PER_CLASS].tolist()
        val += nodes[TRAIN_PER_CLASS : TRAIN_PER_CLASS + VAL_PER_CLASS].tolist()
        test += nodes[TRAIN_PER_CLASS + VAL_PER_CLASS :].tolist()
    return torch.tensor(sorted(train)), torch.tensor(sorted(val)), torch.tensor(sorted(test))


class TwoLayerManualGCN(nn.Module):
    def __init__(self, in_f, hidden, out_f, norm="sym"):
        super().__init__()
        self.layer1 = ManualGCNLayer(in_f, hidden, norm=norm, activation=torch.relu)
        self.layer2 = ManualGCNLayer(hidden, out_f, norm=norm)

    def forward(self, x, edge_index):
        return self.layer2(self.layer1(x, edge_index), edge_index)


class TwoLayerPyGGCN(nn.Module):
    def __init__(self, in_f, hidden, out_f):
        super().__init__()
        from torch_geometric.nn import GCNConv

        self.layer1 = GCNConv(in_f, hidden)
        self.layer2 = GCNConv(hidden, out_f)

    def forward(self, x, edge_index):
        return self.layer2(torch.relu(self.layer1(x, edge_index)), edge_index)

    def copy_parameters_from(self, manual: TwoLayerManualGCN) -> None:
        with torch.no_grad():
            for mine, theirs in ((self.layer1, manual.layer1), (self.layer2, manual.layer2)):
                mine.lin.weight.copy_(theirs.weight.t())
                mine.bias.copy_(theirs.bias)


def accuracy(logits, labels, index) -> float:
    return float((logits[index].argmax(dim=1) == labels[index]).float().mean())


def train(model, x, edge_index, labels, split):
    """返回 (验证集最优 epoch 对应的测试准确率, 该 epoch, 验证准确率, 每个 epoch 的 logits 轨迹末值)。"""
    train_idx, val_idx, test_idx = split
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    best = {"val": -1.0, "test": 0.0, "epoch": 0}
    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x, edge_index)[train_idx], labels[train_idx])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            logits = model(x, edge_index)
        val_acc = accuracy(logits, labels, val_idx)
        if val_acc > best["val"]:  # 严格大于：平局时保留更早的 epoch
            best = {"val": val_acc, "test": accuracy(logits, labels, test_idx), "epoch": epoch}
    return best, float(loss.detach()), logits


def main() -> None:
    x, edge_index, labels = load_karate_club()
    no_edges = torch.empty((2, 0), dtype=torch.long)
    have_pyg = pyg_is_available()
    print(
        f"数据：Zachary 空手道俱乐部 | 节点 {x.shape[0]} | 有向边 {edge_index.shape[1]} | "
        f"类别分布 {torch.bincount(labels).tolist()}"
    )
    print(
        f"划分：每类 {TRAIN_PER_CLASS} 训练 / {VAL_PER_CLASS} 验证 / 其余测试，种子 {SEEDS}；"
        f"hidden={HIDDEN}, epochs={EPOCHS}, lr={LR}, weight_decay={WEIGHT_DECAY}\n"
    )
    header = f"{'seed':<6}{'MLP基线':<12}{'GCN无归一化':<14}{'GCN对称归一化':<16}{'PyG GCNConv':<14}{'手工vsPyG最终logits最大差':<24}"
    print(header)

    records = []
    for seed in SEEDS:
        split = stratified_split(labels, seed)
        row = {"seed": seed, "train_nodes": split[0].tolist(), "val_nodes": split[1].tolist()}

        torch.manual_seed(seed)
        mlp = TwoLayerManualGCN(x.shape[1], HIDDEN, 2, norm="sym")
        row["mlp"], _, _ = train(mlp, x, no_edges, labels, split)

        torch.manual_seed(seed)
        gcn_sum = TwoLayerManualGCN(x.shape[1], HIDDEN, 2, norm="none")
        row["gcn_none"], _, _ = train(gcn_sum, x, edge_index, labels, split)

        torch.manual_seed(seed)
        gcn_sym = TwoLayerManualGCN(x.shape[1], HIDDEN, 2, norm="sym")
        pyg_model = None
        if have_pyg:
            pyg_model = TwoLayerPyGGCN(x.shape[1], HIDDEN, 2)
            pyg_model.copy_parameters_from(gcn_sym)  # 训练前拷贝，保证初始参数相同
        row["gcn_sym"], _, manual_logits = train(gcn_sym, x, edge_index, labels, split)

        if have_pyg:
            row["pyg"], _, pyg_logits = train(pyg_model, x, edge_index, labels, split)
            row["final_logits_max_abs_diff_manual_vs_pyg"] = float((manual_logits - pyg_logits).abs().max())
            pyg_text = f"{row['pyg']['test']:.4f}"
            diff_text = f"{row['final_logits_max_abs_diff_manual_vs_pyg']:.2e}"
        else:
            pyg_text, diff_text = "未安装", "-"
        records.append(row)
        print(
            f"{seed:<6}{row['mlp']['test']:<12.4f}{row['gcn_none']['test']:<14.4f}"
            f"{row['gcn_sym']['test']:<16.4f}{pyg_text:<14}{diff_text:<24}"
        )

    def summarize(key):
        values = [r[key]["test"] for r in records]
        return {"mean": statistics.mean(values), "std": statistics.stdev(values),
                "min": min(values), "max": max(values)}

    summary = {key: summarize(key) for key in ("mlp", "gcn_none", "gcn_sym")}
    if have_pyg:
        summary["pyg"] = summarize("pyg")
        summary["max_final_logits_diff_manual_vs_pyg"] = max(
            r["final_logits_max_abs_diff_manual_vs_pyg"] for r in records
        )
    print(f"\n测试准确率（{len(SEEDS)} 个种子，均值 ± 样本标准差，每次 22 个测试节点）：")
    names = {"mlp": "A. MLP 基线", "gcn_none": "B. GCN 无归一化", "gcn_sym": "C. GCN 对称归一化", "pyg": "D. PyG GCNConv"}
    for key, name in names.items():
        if key in summary:
            s = summary[key]
            print(f"  {name:<18} {s['mean']:.4f} ± {s['std']:.4f}   (min {s['min']:.4f}, max {s['max']:.4f})")
    if have_pyg:
        print(f"  手工层与 PyG 训练 {EPOCHS} 个 epoch 后 logits 的最大绝对差（所有种子）："
              f"{summary['max_final_logits_diff_manual_vs_pyg']:.2e}")

    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / "karate_club_training_results.json"
    path.write_text(
        json.dumps(
            {"config": {"seeds": SEEDS, "hidden": HIDDEN, "epochs": EPOCHS, "lr": LR,
                        "weight_decay": WEIGHT_DECAY, "train_per_class": TRAIN_PER_CLASS,
                        "val_per_class": VAL_PER_CLASS, "dtype": "float32", "device": "cpu"},
             "summary": summary, "per_seed": records},
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )
    print(f"结果已写入 {path.name}")


if __name__ == "__main__":
    main()
