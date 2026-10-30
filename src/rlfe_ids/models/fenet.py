"""FE-Net: 4x [Conv1d(k=1) + BN + ReLU] -> AvgPool1d(2) -> FC 4096 -> 2048 -> 1024 (bài, Hình 3).

Số kênh conv (16, 32, 64, 64) là giả định, chọn để khớp kích thước 4.096 mà bài nêu.
"""
import numpy as np
import torch
import torch.nn as nn


class FENet(nn.Module):
    def __init__(self, ch=(16, 32, 64, 64)):
        super().__init__()
        layers = []; cin = 1
        for c in ch:
            layers += [nn.Conv1d(cin, c, kernel_size=1), nn.BatchNorm1d(c), nn.ReLU(inplace=True)]; cin = c
        self.conv = nn.Sequential(*layers)
        self.pool = nn.AvgPool1d(2)            # 64 kênh x 64 = 4096
        self.fc1 = nn.Linear(4096, 2048); self.act = nn.ReLU(inplace=True); self.fc2 = nn.Linear(2048, 1024)

    def forward(self, x):                      # x: (B, 128)
        h = self.pool(self.conv(x.unsqueeze(1))).flatten(1)
        return self.fc2(self.act(self.fc1(h)))


@torch.no_grad()
def embed(model, Xin, dev, bs=4096):
    """embedding 1024 chiều (chế độ eval) theo lô"""
    model.eval(); out = []
    for i in range(0, len(Xin), bs):
        out.append(model(torch.from_numpy(np.ascontiguousarray(Xin[i:i+bs])).to(dev)).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 1024), np.float32)


def load_fenet(path, dev):
    fe = FENet().to(dev)
    fe.load_state_dict(torch.load(path, map_location=dev)["model"]); fe.eval()
    return fe
