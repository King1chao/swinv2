import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from timm import create_model
from torch.utils.data import DataLoader
from tqdm import tqdm
from my_model import SwinTransformerV2

# 设置路径
data_dir = '/home/chaojin/timm_swin/tiny-imagenet-200'
train_dir = os.path.join(data_dir, 'train')
val_dir = os.path.join(data_dir, 'val-split')  # 预处理好的 val

# 参数设置
batch_size = 128
num_workers = 4
epochs = 10
lr = 3e-4
num_classes = 200
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 图像预处理（保持与 swinv2_tiny_window8_256 模型一致）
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

# 模型加载（保持 image_size=256 一致）
model = create_model('swinv2_tiny_window8_256', pretrained=True, num_classes=num_classes)
model = nn.DataParallel(model)  # 多卡训练
model = model.to(device)

# 损失函数与优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=lr)

# 训练与验证函数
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

    for images, labels in loop:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        loop.set_postfix(loss=running_loss / (loop.n + 1e-8))

    val_acc = evaluate(model, val_loader)
    print(f"Epoch {epoch+1} Validation Accuracy: {val_acc:.4f}")

    # 保存最优模型
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), 'best_swinv2_tiny_imagenet.pth')
        print(f"✅ Saved Best Model (Accuracy: {best_acc:.4f})")

