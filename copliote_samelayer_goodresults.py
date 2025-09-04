#原版
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from timm import create_model
from torch.utils.data import DataLoader
from tqdm import tqdm
from loss_utils import compute_patch_infonce_loss  # <-- 新增引入

# 设置路径
data_dir = '/home/chaojin/timm_swin/tiny-imagenet-200'
train_dir = os.path.join(data_dir, 'train')
val_dir = os.path.join(data_dir, 'val-split')

# 参数设置
batch_size = 256
num_workers = 4
epochs = 50
lr = 3e-4
num_classes = 200
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 图像预处理
transform_train = transforms.Compose([
    transforms.RandomResizedCrop(256),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])
transform_val = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])

# 加载数据
train_dataset = datasets.ImageFolder(train_dir, transform=transform_train)
val_dataset = datasets.ImageFolder(val_dir, transform=transform_val)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

# 模型加载

# 用于保存 transformer 层输出

# 用于保存 transformer 层输出
layer_outputs = {}

# 用于保存所有层的名字和输出尺寸
layer_names = []
layer_dims = {}

def get_layer_output_hook(name):
    def hook(module, input, output):
        layer_outputs[name] = output
        # 记录输出尺寸
        layer_dims[name] = output.shape
    return hook

model = create_model('swinv2_tiny_window8_256', pretrained=True, num_classes=num_classes)

model = create_model('swinv2_tiny_window8_256', pretrained=True, num_classes=num_classes)
model = nn.DataParallel(model)
model = model.to(device)

# 注册 Swin Transformer 的所有 stage 输出（假设 timm SwinV2 有 layers 属性）
num_layers = len(model.module.layers)
for i in range(num_layers):
    lname = f'layer_{i}'
    layer_names.append(lname)
    model.module.layers[i].register_forward_hook(get_layer_output_hook(lname))

# 损失函数与优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=lr)
# 将所有 PatchProjector 层参数加入 optimizer（只加一次）

# 按 device 分组收集所有 PatchProjector 层参数
def get_all_projector_params_by_device():
    device_param_dict = {}
    for proj in projectors.values():
        for p in proj.parameters():
            dev = p.device
            if dev not in device_param_dict:
                device_param_dict[dev] = []
            device_param_dict[dev].append(p)
    return device_param_dict

projector_params_added = False

# 验证函数
def evaluate(model, dataloader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            preds = outputs.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / total

# 主训练循环

best_acc = 0.0

# 展平 SwinV2 层输出 [B, H, W, C] -> [B, H*W, C]

def flatten_patch(x):
    B, H, W, C = x.shape
    return x.reshape(B, H * W, C)

# Projection 层，自动对齐维度
class PatchProjector(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)
    def forward(self, x):
        # x: [B, N, in_dim] -> [B, N, out_dim]
        B, N, _ = x.shape
        x = x.view(B*N, -1)
        x = self.proj(x)
        return x.view(B, N, -1)

# 选择要对比的层（默认第一层和最后一层）
compare_layer_i = 0
compare_layer_j = num_layers - 1

# 记录 projection 层
projectors = {}

# 记录已加入 optimizer 的 projector 名字
projector_optim_added = set()
def get_projector(in_dim, out_dim, name, dev):
    global optimizer
    main_dev = device  # 强制所有 projector 在主 device 上
    if name not in projectors:
        proj = PatchProjector(in_dim, out_dim).to(main_dev)
        projectors[name] = proj
        if name not in projector_optim_added:
            optimizer.add_param_group({'params': list(proj.parameters())})
            projector_optim_added.add(name)
    else:
        projectors[name] = projectors[name].to(main_dev)
    return projectors[name]

for epoch in range(epochs):

    model.train()
    # 不再每轮批量加入 projector 参数，已在 get_projector 时自动加入
    loop = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
    running_loss = 0.0
    running_infonce_loss = 0.0

    # 打印所有层的输出尺寸，方便选择
    print("[Layer Output Shapes]")
    for lname in layer_names:
        if lname in layer_dims:
            print(f"{lname}: {layer_dims[lname]}")

    print(f"当前对比层: {layer_names[compare_layer_i]} 和 {layer_names[compare_layer_j]}")

    for images, labels in loop:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        layer_outputs.clear()  # 清空 hook 输出
        outputs = model(images)

        # 获取并展平 patch token
        try:
            patch_i = flatten_patch(layer_outputs[layer_names[compare_layer_i]])
            patch_j = flatten_patch(layer_outputs[layer_names[compare_layer_j]])
            #print(f"[InfoNCE] patch_i shape: {patch_i.shape}, patch_j shape: {patch_j.shape}")
            # shape 兼容处理
            if patch_i.dim() == 2 and patch_j.dim() == 2:
                # [N, D]，扩展为 [1, N, D]
                patch_i = patch_i.unsqueeze(0)
                patch_j = patch_j.unsqueeze(0)
            elif patch_i.dim() == 2:
                patch_i = patch_i.unsqueeze(1)  # [B, D] -> [B, 1, D]
            elif patch_j.dim() == 2:
                patch_j = patch_j.unsqueeze(1)
            if patch_i.dim() != 3 or patch_j.dim() != 3:
                print(f"[InfoNCE] Patch shape异常: patch_i {patch_i.shape}, patch_j {patch_j.shape}")
                infonce_loss = 0.0
                continue  # 跳过该 batch

            # 自动对齐维度
            dim_i = patch_i.shape[-1]
            dim_j = patch_j.shape[-1]
            if dim_i != dim_j:
                # 用 projection 层对齐到最大维度，所有 projector 都在主 device
                out_dim = max(dim_i, dim_j)
                projector_i = get_projector(dim_i, out_dim, f"proj_{layer_names[compare_layer_i]}", device)
                projector_j = get_projector(dim_j, out_dim, f"proj_{layer_names[compare_layer_j]}", device)
                patch_i = patch_i.to(device)
                patch_j = patch_j.to(device)
                patch_i = projector_i(patch_i)
                patch_j = projector_j(patch_j)
                #print(f"已映射到统一维度: {out_dim}")

            # 强制将 patch_i 和 patch_j 都迁移到主 device，保证 InfoNCE loss计算时所有tensor在同一张卡
            patch_i = patch_i.to(device)
            patch_j = patch_j.to(device)

            # 遍历所有 patch idx，两两对比后求均值
            B = patch_i.shape[0]
            N = min(patch_i.shape[1], patch_j.shape[1])
            D = patch_i.shape[2]
            infonce_loss_sum = 0.0
            count = 0
            for idx in range(N):
                try:
                    from loss_utils import compute_patch_infonce_loss_on_patch
                    loss_patch = compute_patch_infonce_loss_on_patch(
                        [patch_i, patch_j], 0, 1, idx
                    )
                except Exception:
                    loss_patch = compute_patch_infonce_loss([patch_i, patch_j], 0, 1)
                if isinstance(loss_patch, torch.Tensor):
                    infonce_loss_sum += loss_patch
                else:
                    infonce_loss_sum += torch.tensor(loss_patch, device=device, dtype=torch.float32)
                count += 1
            if count > 0:
                infonce_loss = infonce_loss_sum / count
            else:
                infonce_loss = 0.0
        except Exception as e:
            print(f"[InfoNCE] Failed to compute at epoch {epoch+1}: {e}")
            infonce_loss = 0.0


        loss = criterion(outputs, labels)
        if isinstance(infonce_loss, torch.Tensor):
            infonce_loss = infonce_loss.to(loss.device)
            total_loss = loss + 0.01 * infonce_loss
        else:
            total_loss = loss

        total_loss.backward()
        optimizer.step()

        running_loss += loss.item()
        if isinstance(infonce_loss, torch.Tensor):
            running_infonce_loss += infonce_loss.item()
        loop.set_postfix(loss=running_loss / (loop.n + 1e-8), infonce=running_infonce_loss / (loop.n + 1e-8))

    val_acc = evaluate(model, val_loader)
    print(f"Epoch {epoch+1} Validation Accuracy: {val_acc:.4f}")

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), 'best_swinv2_tiny_imagenet.pth')
        print(f"✅ Saved Best Model (Accuracy: {best_acc:.4f})")
