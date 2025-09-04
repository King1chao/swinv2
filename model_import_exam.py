import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from timm import create_model

# 设置路径
val_dir = '/home/chaojin/timm_swin/tiny-imagenet-200/val-split'
model_path = 'best_swinv2_tiny_imagenet.pth'

# 设备选择
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 图像预处理
transform_val = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])

# 加载数据
val_dataset = datasets.ImageFolder(val_dir, transform=transform_val)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=4)

# 加载模型
model = create_model('swinv2_tiny_window8_256', pretrained=False, num_classes=200)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# 验证过程
correct, total = 0, 0
with torch.no_grad():
    for x, y in val_loader:
        x, y = x.to(device), y.to(device)
        outputs = model(x)
        preds = outputs.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)

acc = correct / total
print(f'Final Validation Accuracy of best model: {acc:.4f}')
