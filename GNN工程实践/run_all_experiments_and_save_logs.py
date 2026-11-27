from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent
LOGS = ROOT / "logs"
STEPS = [
    ("01_environment_info.txt", [sys.executable, "collect_environment_info.py"]),
    ("02_pytest_edge_cases_and_reference.txt",
     [sys.executable, "-m", "pytest", "test_gcn_edge_cases_and_reference.py", "-v", "-rs",
      "-p", "no:cacheprovider", "-W", "ignore::DeprecationWarning"]),
    ("03_step_by_step_shapes_and_comparison.txt", [sys.executable, "demo_step_by_step_shapes_and_comparison.py"]),
    ("04_karate_club_training.txt", [sys.executable, "train_karate_club_node_classification.py"]),
    ("05_benchmark_forward_time.txt", [sys.executable, "benchmark_forward_time_dense_vs_sparse.py"]),
]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    LOGS.mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    failed = []
    for log_name, command in STEPS:
        shown = "python " + " ".join(command[1:])
        print(f">>> {shown}")
        result = subprocess.run(
            command, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        header = (
            f"# 命令: {shown}\n# 时间: {datetime.now().isoformat(timespec='seconds')}\n"
            f"# 退出码: {result.returncode}\n\n"
        )
        (LOGS / log_name).write_text(header + result.stdout + result.stderr, encoding="utf-8")
        print(f"    退出码 {result.returncode} -> logs/{log_name}")
        if result.returncode != 0:
            failed.append(log_name)
    print("全部成功" if not failed else f"失败步骤: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
