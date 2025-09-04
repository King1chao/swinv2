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
batch_size = 128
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
model = create_model('swinv2_tiny_window8_256', pretrained=True, num_classes=num_classes)
model = nn.DataParallel(model)
model = model.to(device)

# 损失函数与优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=lr)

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
for epoch in range(epochs):
    model.train()
    loop = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
    running_loss = 0.0
    running_infonce_loss = 0.0

    for images, labels in loop:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)

        # 获取中间层 patch tokens
        if hasattr(model.module, 'patch_embeds'):
            layer_i = 2
            layer_j = 9
            try:
                patch_i = model.module.patch_embeds[layer_i](images)
                patch_j = model.module.patch_embeds[layer_j](images)
                infonce_loss = compute_patch_infonce_loss(patch_i, patch_j)
            except Exception as e:
                print(f"[InfoNCE] Failed to compute at epoch {epoch+1}: {e}")
                infonce_loss = 0.0
        else:
            infonce_loss = 0.0

        loss = criterion(outputs, labels)
        #print("info_loss是",infonce_loss)
        #print("ce_loss是",loss)
        if isinstance(infonce_loss, torch.Tensor):
            total_loss = loss + 0.1 * infonce_loss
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
