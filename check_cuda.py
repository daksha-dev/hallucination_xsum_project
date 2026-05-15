import platform

import torch


def main() -> int:
    print(f"Python version: {platform.python_version()}")
    print(f"torch version: {torch.__version__}")
    print(f"torch.version.cuda: {torch.version.cuda}")
    available = torch.cuda.is_available()
    print(f"torch.cuda.is_available(): {available}")
    print(available)

    if available:
        index = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        print(f"GPU name: {torch.cuda.get_device_name(index)}")
        print(f"Total GPU memory: {props.total_memory / (1024 ** 3):.2f} GB")
        return 0

    print("\nCUDA is not available to PyTorch.")
    print("Likely causes: the NVIDIA driver is missing/outdated, or CPU-only PyTorch is installed.")
    print("First check whether Windows can see the GPU:")
    print("  nvidia-smi")
    print("\nThen reinstall CUDA-enabled PyTorch in a clean environment:")
    print("  python -m venv .venv")
    print("  .venv\\Scripts\\activate")
    print("  python -m pip install --upgrade pip")
    print("  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126")
    print("  pip install -r requirements.txt")
    print("  python -m spacy download en_core_web_sm")
    print("\nIf cu126 fails, use the official PyTorch install selector for Windows/Pip/Python/CUDA.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
