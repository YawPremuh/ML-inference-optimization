import os
import platform
import subprocess
from importlib.metadata import version

import torch
from fastapi import Request


def cpu_name():
    if platform.system() == "Darwin":
        try:
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=2
            ).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or None


def server_info(request: Request):
    state = request.app.state
    runtime = state.runtime
    packages = ["torch", "torchvision", "pillow", "fastapi", "uvicorn"]
    if hasattr(runtime, "session"):
        packages.append("onnxruntime")
        options = runtime.session.get_session_options()
        execution = {
            "providers": runtime.session.get_providers(),
            "intra_threads_configured": options.intra_op_num_threads,
            "inter_threads_configured": options.inter_op_num_threads,
        }
    else:
        execution = {"intra_threads": torch.get_num_threads(),
                     "inter_threads": torch.get_num_interop_threads()}
    return {
        "runtime": type(runtime).__name__,
        "warmup": state.warmup_strategy,
        "system": platform.system(),
        "release": platform.release(),
        "architecture": platform.machine(),
        "cpu": cpu_name(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in packages},
        "execution": execution,
    }
