"""AeroTrack Environment and Hardware Inspection CLI.

Inspects Python version, CPU, RAM, disk space, GPU accelerators, CUDA status,
and key perception dependencies. Formats a clear diagnostic report to guide
resource-aware configuration.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

# Add src to path if running directly from workspace root
workspace_root = Path(__file__).resolve().parent.parent
src_path = workspace_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from aerotrack.utils.device import get_device_info, recommend_execution_settings


CORE_DEPENDENCIES = [
    ("numpy", "Core numerical array manipulation"),
    ("yaml", "PyYAML configuration parsing"),
    ("psutil", "Hardware resource profiling"),
    ("torch", "PyTorch deep learning framework"),
    ("torchvision", "PyTorch computer vision operations"),
    ("ultralytics", "YOLOv8 aerial object detection & tracking"),
    ("cv2", "OpenCV video processing & optical degradations"),
    ("streamlit", "Interactive demonstration interface"),
    ("pandas", "Benchmark data aggregation"),
    ("matplotlib", "Metric & robustness plotting"),
    ("plotly", "Interactive HTML chart generation"),
    ("pytest", "Automated test suite"),
]


def check_dependencies() -> list[dict[str, Any]]:
    """Check availability and versions of critical project packages."""
    results = []
    for pkg_name, description in CORE_DEPENDENCIES:
        status: dict[str, Any] = {
            "package": pkg_name,
            "description": description,
            "installed": False,
            "version": None,
        }
        try:
            mod = importlib.import_module(pkg_name)
            status["installed"] = True
            status["version"] = getattr(mod, "__version__", "unknown")
        except ImportError:
            status["installed"] = False
        results.append(status)
    return results


def format_table_row(col1: str, col2: str, width1: int = 28, width2: int = 50) -> str:
    """Format a two-column row with clean borders."""
    return f"| {col1:<{width1}} | {col2:<{width2}} |"


def main() -> None:
    parser = argparse.ArgumentParser(description="AeroTrack Environment Diagnostic Tool")
    parser.add_argument("--json", action="store_true", help="Output raw JSON diagnostic structure")
    parser.add_argument("--output", type=str, default=None, help="Save diagnostic report to file")
    args = parser.parse_args()

    info = get_device_info()
    recommendation = recommend_execution_settings(info)
    deps = check_dependencies()

    report_payload = {
        "system_info": info,
        "recommendations": recommendation,
        "dependencies": deps,
    }

    if args.json:
        json_output = json.dumps(report_payload, indent=2)
        print(json_output)
        if args.output:
            Path(args.output).write_text(json_output, encoding="utf-8")
        return

    # Print Formatted Human-Readable Terminal Report
    w1, w2 = 28, 52
    sep = "+" + "-" * (w1 + 2) + "+" + "-" * (w2 + 2) + "+"

    print("\n" + "=" * (w1 + w2 + 5))
    print("   AEROTRACK: HARDWARE & ENVIRONMENT DIAGNOSTIC REPORT   ")
    print("=" * (w1 + w2 + 5))

    # 1. System & OS
    print("\n[1] PLATFORM & SYSTEM")
    print(sep)
    print(format_table_row("OS Platform", f"{info['platform']['system']} {info['platform']['release']}", w1, w2))
    print(format_table_row("OS Version", info["platform"]["version"], w1, w2))
    print(format_table_row("Architecture", info["platform"]["machine"], w1, w2))
    print(format_table_row("Python Version", info["python"]["version"], w1, w2))
    print(format_table_row("Python Executable", info["python"]["executable"][:50], w1, w2))
    print(sep)

    # 2. CPU & Memory
    print("\n[2] COMPUTE & MEMORY")
    print(sep)
    cpu_str = f"{info['cpu']['cores_physical']} physical, {info['cpu']['cores_logical']} logical cores"
    print(format_table_row("CPU Topology", cpu_str, w1, w2))
    print(format_table_row("Total RAM", f"{info['memory']['total_ram_gb']} GB", w1, w2))
    print(format_table_row("Available RAM", f"{info['memory']['available_ram_gb']} GB", w1, w2))
    print(format_table_row("Workspace Disk Space", f"{info['disk']['free_gb']} GB free (of {info['disk']['total_gb']} GB)", w1, w2))
    print(sep)

    # 3. Accelerator / GPU
    print("\n[3] HARDWARE ACCELERATORS")
    print(sep)
    acc = info["accelerator"]
    print(format_table_row("PyTorch Installed", str(acc.get("torch_installed", False)), w1, w2))
    print(format_table_row("CUDA Acceleration", str(acc.get("cuda_available", False)), w1, w2))
    if acc.get("cuda_available"):
        print(format_table_row("CUDA Version", str(acc.get("cuda_version")), w1, w2))
        print(format_table_row("GPU Device Count", str(acc.get("device_count")), w1, w2))
        for dev in acc.get("devices", []):
            dev_desc = f"{dev['name']} ({dev['total_memory_gb']} GB VRAM, CC {dev['major']}.{dev['minor']})"
            print(format_table_row(f"GPU {dev['index']}", dev_desc, w1, w2))
        
        cuda_func = acc.get("cuda_functional", False)
        func_str = "Operational" if cuda_func else "Kernel mismatch (CC 12.0; CPU fallback active)"
        print(format_table_row("CUDA Kernel Execution", func_str, w1, w2))
    elif acc.get("mps_available"):
        print(format_table_row("Apple Metal (MPS)", "Available", w1, w2))
    else:
        print(format_table_row("Fallback Accelerator", "CPU Execution Only", w1, w2))
    print(sep)

    # 4. Perception Dependencies
    print("\n[4] DEPENDENCY AUDIT")
    print(sep)
    print(format_table_row("Package", "Status & Version", w1, w2))
    print(sep)
    missing_count = 0
    for d in deps:
        if d["installed"]:
            status_text = f"INSTALLED (v{d['version']})"
        else:
            status_text = "MISSING [Required]"
            missing_count += 1
        print(format_table_row(d["package"], status_text, w1, w2))
    print(sep)

    # 5. Execution Recommendations
    print("\n[5] RECOMMENDED EXECUTION SETTINGS")
    print(sep)
    print(format_table_row("Optimal Device Target", recommendation["device"], w1, w2))
    print(format_table_row("Precision Mode", recommendation["precision"], w1, w2))
    print(format_table_row("Recommended Input Size", f"{recommendation['recommended_imgsz']}x{recommendation['recommended_imgsz']}", w1, w2))
    print(format_table_row("Max Input Resolution", f"{recommendation['max_imgsz']}x{recommendation['max_imgsz']}", w1, w2))
    print(format_table_row("Inference Batch Size", str(recommendation["batch_size_inference"]), w1, w2))
    print(format_table_row("Local Model Training", "Viable" if recommendation["can_train_locally"] else "Not recommended (use Colab GPU)", w1, w2))
    print(sep)

    if missing_count > 0:
        print(f"\n[!] Note: {missing_count} dependencies are currently missing.")
        print("    To install dependencies in your virtual environment:")
        print("    .\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt\n")
    else:
        print("\n[+] All core dependencies are installed and operational!\n")

    if args.output:
        Path(args.output).write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
        print(f"Report saved to: {args.output}")


if __name__ == "__main__":
    main()
