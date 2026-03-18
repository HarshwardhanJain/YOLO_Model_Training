import platform
import subprocess
import torch

def get_cuda_version():
    try:
        output = subprocess.check_output("nvcc --version", shell=True, stderr=subprocess.STDOUT).decode()
        for line in output.split("\n"):
            if "release" in line:
                return line.strip()
    except Exception:
        return "nvcc not found (CUDA Toolkit not installed or not in PATH)"

def get_nvidia_driver_version():
    try:
        output = subprocess.check_output("nvidia-smi", shell=True, stderr=subprocess.STDOUT).decode()
        for line in output.split("\n"):
            if "Driver Version" in line:
                return line.strip()
    except Exception:
        return "nvidia-smi not found (NVIDIA driver missing or not in PATH)"

def get_gpu_info():
    try:
        output = subprocess.check_output("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, stderr=subprocess.STDOUT).decode()
        return output.strip()
    except Exception:
        return "nvidia-smi not found or GPU not available"

def get_cudnn_version_torch():
    try:
        version = torch.backends.cudnn.version()
        enabled = torch.backends.cudnn.enabled
        if version:
            return f"cuDNN version (via PyTorch): {version} (enabled: {enabled})"
        else:
            return "cuDNN not available in PyTorch"
    except Exception:
        return "Could not get cuDNN info from PyTorch"

print("===== System Information for TensorRT Compatibility =====")
print(f"OS: {platform.system()} {platform.release()} ({platform.version()})")
print(f"Python version: {platform.python_version()}")
print(f"PyTorch version: {torch.__version__}")
print(f"Torch CUDA version: {torch.version.cuda}")
print(f"CUDA from nvcc: {get_cuda_version()}")
print(f"NVIDIA Driver: {get_nvidia_driver_version()}")
print(f"GPU(s): {get_gpu_info()}")
print(get_cudnn_version_torch())
print("=========================================================")
