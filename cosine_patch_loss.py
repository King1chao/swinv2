import torch
import torch.nn.functional as F

def cosine_patch_loss(h: torch.Tensor) -> torch.Tensor:
    """
    输入: h [n, d]，n个patch的d维特征
    输出: 所有patch两两之间的余弦相似度均值（去除自身与自身）
    """
    n = h.size(0)
    if n < 2:
        return torch.tensor(0.0, device=h.device)
    h_norm = F.normalize(h, dim=1)  # [n, d]
    cosine_sim_matrix = h_norm @ h_norm.T  # [n, n]
    mask = ~torch.eye(n, dtype=bool, device=h.device)  # [n, n]
    cosine_sum = cosine_sim_matrix[mask].sum()
    loss = cosine_sum / (n * (n - 1))
    return loss

if __name__ == "__main__":
    # demo: 随机生成 8 个 128 维 patch 特征
    h = torch.randn(2, 8)
    print(h)
    loss = cosine_patch_loss(h)
    print(f"Cosine patch loss: {loss.item():.6f}")
