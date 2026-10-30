"""Knowledge database: kho vector cấp phát trước; mỗi mục = (vector, chỉ số dòng trong X để lấy văn bản luồng, nhãn).

Khoảng cách: Euclid, hoặc Mahalanobis bằng cách làm trắng (whitening) với ma trận W = U diag(ev^-1/2)
từ hiệp phương sai Σ (Ledoit-Wolf trên KB ban đầu / trên embedding train, hoặc Σ đường chéo).
"""
import numpy as np
import torch


def whitening(S):
    ev, U = np.linalg.eigh(S)
    return (U / np.sqrt(np.maximum(ev, 1e-8))).astype(np.float32)


def mahalanobis_W(V, cov="kb", V_train=None):
    """V: embedding KB ban đầu (numpy). cov: kb | train | diag"""
    from sklearn.covariance import LedoitWolf
    if cov == "train": S = LedoitWolf().fit(V_train).covariance_
    elif cov == "diag": S = np.diag(V.var(0) + 1e-6)
    else: S = LedoitWolf().fit(V).covariance_
    return whitening(S)


class KnowledgeBase:
    def __init__(self, dim, cap, dev, W=None):
        self.dev = dev; self.v = torch.empty((cap, dim), device=dev); self.n = 0; self.src = []; self.lab = []
        self.W = W

    def tf(self, v):
        return v @ self.W if self.W is not None else v

    def add(self, vecs, srcs, labs):
        k = len(srcs)
        if self.n + k > len(self.v): self.v = torch.cat([self.v, torch.empty((max(k, len(self.v)), self.v.shape[1]), device=self.dev)])
        self.v[self.n:self.n + k] = self.tf(vecs); self.n += k; self.src += [int(x) for x in srcs]; self.lab += list(labs)

    def search(self, q, k):
        """chỉ số top-k mục gần nhất (gần nhất trước)"""
        return torch.cdist(self.tf(q), self.v[:self.n]).topk(min(k, self.n), largest=False).indices.cpu().numpy()
