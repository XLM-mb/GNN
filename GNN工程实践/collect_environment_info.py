from __future__ import annotations

import os
import platform
import subprocess
import sys
from importlib import metadata

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def cpu_name() -> str:
    if platform.system() == "Windows":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except Exception:
            pass
    if platform.system() == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except Exception:
            pass
    if platform.system() == "Darwin":
        try:
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except Exception:
            pass
    return platform.processor() or "未知"


def version_of(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "未安装"


def main() -> None:
    import torch

    print(f"操作系统      : {platform.platform()}")
    print(f"CPU           : {cpu_name()}")
    print(f"逻辑核心数    : {os.cpu_count()}")
    print(f"Python        : {platform.python_version()} ({platform.python_implementation()})")
    print(f"torch         : {torch.__version__}")
    print(f"torch CUDA    : {'可用' if torch.cuda.is_available() else '不可用（全部实验在 CPU 上运行）'}")
    print(f"torch 线程数  : {torch.get_num_threads()}")
    for package in ("numpy", "torch_geometric", "networkx", "pytest", "dgl"):
        print(f"{package:<14}: {version_of(package)}")


if __name__ == "__main__":
    main()
