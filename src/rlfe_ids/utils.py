"""Tiện ích chung: kiểm tra RAM khả dụng (máy dùng chung), chọn thiết bị."""
import os


def mem_avail_gb():
    """RAM khả dụng (GB) đọc từ /proc/meminfo; trên hệ không phải Linux trả 99 (không chặn)."""
    try:
        for l in open("/proc/meminfo"):
            if l.startswith("MemAvailable"):
                return int(l.split()[1]) / 2**20
    except OSError:
        pass
    return 99.0


def min_gb():
    """ngưỡng RAM tối thiểu: dưới ngưỡng này các job dài tự dừng (mã thoát 4) để chạy tiếp sau"""
    return float(os.environ.get("RLFE_MIN_GB", "8"))


def resolve_device(name):
    import torch
    if name.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)
