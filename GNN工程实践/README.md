# GNN 工程实践：从公式实现一层 GCN

手工实现 GCN 层的归一化、消息传递与节点更新，并与 NumPy 公式参考、PyTorch Geometric `GCNConv` 逐元素对照；覆盖孤立点、自环、重复边、空图和不同特征维度。

## 目录

| 文件 | 内容 |
|---|---|
| `实验报告.md` | 完整报告：公式、矩阵形状、公式到代码的对应、设计选择、测试结果、差异分析、局限 |
| `提交表单填写内容.md` | 提交页面每个字段可直接粘贴的内容 |
| `gcn_layer_manual.py` | **核心实现**：边预处理、归一化、稠密与消息传递两条前向路径、`ManualGCNLayer` 模块 |
| `gcn_reference_implementations.py` | 参考实现：NumPy 逐元素公式、PyG `GCNConv`、DGL `GraphConv`（可选） |
| `test_gcn_edge_cases_and_reference.py` | 204 个 pytest 用例：边界情况、参考对照、梯度、数学性质、非法输入 |
| `demo_step_by_step_shapes_and_comparison.py` | 在小图上逐步打印每一步的形状与数值，并汇总边界图上的误差表 |
| `train_karate_club_node_classification.py` | 基线（MLP）→ GCN 的训练实验，并与 PyG 核对训练轨迹 |
| `benchmark_forward_time_dense_vs_sparse.py` | 稠密 / 消息传递 / PyG 的前向耗时对比（CPU） |
| `collect_environment_info.py` | 采集硬件与依赖版本 |
| `run_all_experiments_and_save_logs.py` | 一键重跑以上全部并把输出写入 `logs/` |
| `requirements.txt` | 实测使用的依赖版本 |
| `logs/` | 五个步骤的原始终端输出 |
| `results/` | 机器可读的结果（JSON） |

## 复现

环境：Python 3.13.0，Windows 11，CPU（i7-12700H）。

```powershell
pip install -r requirements.txt
```

```powershell
python run_all_experiments_and_save_logs.py
```

单独运行某一步：

```powershell
python -m pytest test_gcn_edge_cases_and_reference.py -v -rs -W ignore::DeprecationWarning
```

```powershell
python demo_step_by_step_shapes_and_comparison.py
```

```powershell
python train_karate_club_node_classification.py
```

```powershell
python benchmark_forward_time_dense_vs_sparse.py
```

随机种子全部写在脚本里。耗时基准的毫秒数每次运行会有波动，其余结果可逐位复现。

## 最小用法

```python
import torch
from gcn_layer_manual import ManualGCNLayer

x = torch.randn(4, 8)                                   # (N, F_in)
edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])  # (2, E)，src -> dst
layer = ManualGCNLayer(8, 16, activation=torch.relu)
out = layer(x, edge_index)                              # (N, F_out) = (4, 16)
```

## 主要结果

- 测试：202 通过，2 跳过（DGL 对照，本机没有可用的 DGL，未实测）。
- float64 下与 NumPy 公式参考、PyG `GCNConv` 的最大绝对误差：8.88e-16。
- 空手道俱乐部节点分类（10 个种子，测试准确率）：MLP 基线 0.536 ± 0.052；手工 GCN 0.891 ± 0.101；PyG GCNConv 0.891 ± 0.101（逐种子相同）。
