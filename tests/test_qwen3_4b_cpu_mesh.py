import os
from pathlib import Path
import subprocess
import sys


def test_qwen3_tensor_parallel_on_eight_logical_cpu_devices(tmp_path):
    script = Path(__file__).with_name("qwen3_4b_cpu_validation.py")
    env = os.environ.copy()
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    env["OPENPTS_VALIDATION_TEMP"] = str(tmp_path)
    result = subprocess.run([sys.executable, str(script)], cwd=Path(__file__).resolve().parents[1],
                            env=env, capture_output=True, text=True, timeout=240)
    assert result.returncode == 0, f"CPU distributed validation failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "CPU mesh validation passed" in result.stdout
