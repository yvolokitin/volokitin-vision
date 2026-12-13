"""Lazy accelerator selection for PyTorch detector adapters."""

def resolve_device(device):
    import torch

    available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available(), "cpu": True}
    if device == "auto":
        return next(key for key, enabled in available.items() if enabled)
    if not available.get(device):
        raise ValueError(f"Device unavailable: {device}. Available: {[k for k, v in available.items() if v]}")
    return device
