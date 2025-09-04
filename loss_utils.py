import torch
import torch.nn.functional as F

def layerwise_patch_consistency_loss(e, h):
    # 归一化
    e = F.normalize(e, dim=1)
    h = F.normalize(h, dim=1)
    h_mean = h.mean(dim=0, keepdim=True)

    pos = torch.sum(e * h, dim=1)         # [B]
    neg = torch.sum(e * h_mean, dim=1)    # [B]

    stacked = torch.stack([pos, neg], dim=1)  # [B, 2]

    # 打印调试信息
    #print(f"[DEBUG] pos mean: {pos.mean().item():.4f}, std: {pos.std().item():.4f}")
    #print(f"[DEBUG] neg mean: {neg.mean().item():.4f}, std: {neg.std().item():.4f}")
    #print(f"[DEBUG] stacked logits: {stacked[:5]}")  # 打印前5个样本的 logits

    labels = torch.zeros(stacked.size(0), dtype=torch.long, device=stacked.device)
    loss = F.cross_entropy(stacked, labels)

    #print(f"[DEBUG] Patch InfoNCE loss: {loss.item():.6f}")
    return loss


def compute_patch_infonce_loss(all_layer_outputs, layer_i, layer_j):
    x_i = all_layer_outputs[layer_i][:, 1:, :]  # 去掉 cls token
    x_j = all_layer_outputs[layer_j][:, 1:, :]

    #print(f"[DEBUG] x_i shape: {x_i.shape}, x_j shape: {x_j.shape}")
    #print(f"[DEBUG] x_i mean: {x_i.mean().item():.4f}, std: {x_i.std().item():.4f}")
    #print(f"[DEBUG] x_j mean: {x_j.mean().item():.4f}, std: {x_j.std().item():.4f}")

    e = x_i.mean(dim=1)  # 每张图所有 patch 取平均 → [B, D]
    h = x_j.mean(dim=1)

    return layerwise_patch_consistency_loss(e, h)


def compute_patch_infonce_loss_on_patch(all_layer_outputs, layer_i, layer_j, patch_idx):
    e = all_layer_outputs[layer_i][:, 1 + patch_idx, :]  # 取第 patch_idx 个 patch
    h = all_layer_outputs[layer_j][:, 1 + patch_idx, :]

    #print(f"[DEBUG] patch_idx={patch_idx}, e norm mean: {e.norm(dim=1).mean().item():.4f}, h norm mean: {h.norm(dim=1).mean().item():.4f}")

    return layerwise_patch_consistency_loss(e, h)
