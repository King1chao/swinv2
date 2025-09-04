#attentionmap_test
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
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import json
from datetime import datetime

# 内存优化设置
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
torch.backends.cudnn.benchmark = True

# 设置路径
data_dir = '/home/chaojin/timm_swin/tiny-imagenet-200'
train_dir = os.path.join(data_dir, 'train')
val_dir = os.path.join(data_dir, 'val-split')

# 参数设置
batch_size = 128  # 从32增加到128，在单卡内存允许的情况下尽可能大
num_workers = 4
epochs = 10
lr = 1e-4  # 从3e-4降低到1e-4，适应较小的batch size
num_classes = 200

# GPU设备选择 - 可以手动指定使用哪张卡
gpu_id = 1  # 0是第一张卡，1是第二张卡，2是第三张卡，以此类推
device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")

# 设置CUDA设备
if torch.cuda.is_available():
    torch.cuda.set_device(gpu_id)
    print(f"✅ Using GPU {gpu_id}: {torch.cuda.get_device_name(gpu_id)}")
    print(f"   Total Memory: {torch.cuda.get_device_properties(gpu_id).total_memory / 1024**3:.1f} GB")
    
    # 动态调整batch size
    total_memory = torch.cuda.get_device_properties(gpu_id).total_memory / 1024**3  # GB
    if total_memory < 8:  # 如果显存小于8GB
        batch_size = 64
        print(f"   ⚠️ Low memory, adjusting batch_size to: {batch_size}")
    elif total_memory < 16:  # 如果显存小于16GB
        batch_size = 96
        print(f"   ⚠️ Medium memory, adjusting batch_size to: {batch_size}")
    else:
        print(f"   ✅ Sufficient memory, using batch_size: {batch_size}")
    
    print(f"   Current Available Memory: {torch.cuda.memory_allocated(gpu_id) / 1024**3:.1f} GB")
else:
    print("⚠️ Using CPU for training")
accumulation_steps = 2  # 梯度累积步数，相当于batch_size=256

# 训练记录相关
class TrainingLogger:
    def __init__(self):
        self.train_losses = []
        self.val_accuracies = []
        self.attnmap_losses = []
        self.learning_rates = []
        self.epochs = []
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 创建结果文件夹结构
        self.results_dir = "training_results"
        self.experiment_name = f"attentionmap_test_onecard_{self.timestamp}"
        self.experiment_dir = os.path.join(self.results_dir, self.experiment_name)
        
        # 创建文件夹结构
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.experiment_dir, exist_ok=True)
        os.makedirs(os.path.join(self.experiment_dir, "logs"), exist_ok=True)
        os.makedirs(os.path.join(self.experiment_dir, "models"), exist_ok=True)
        os.makedirs(os.path.join(self.experiment_dir, "plots"), exist_ok=True)
        os.makedirs(os.path.join(self.experiment_dir, "configs"), exist_ok=True)
        
        print(f"📁 Created experiment folder: {self.experiment_dir}")
        
    def log_epoch(self, epoch, train_loss, val_acc, attnmap_loss, lr):
        self.epochs.append(epoch)
        self.train_losses.append(train_loss)
        self.val_accuracies.append(val_acc)
        self.attnmap_losses.append(attnmap_loss)
        self.learning_rates.append(lr)
        
    def save_to_csv(self):
        df = pd.DataFrame({
            'epoch': self.epochs,
            'train_loss': self.train_losses,
            'val_accuracy': self.val_accuracies,
            'attnmap_loss': self.attnmap_losses,
            'learning_rate': self.learning_rates
        })
        
        # 生成带最高准确率的文件名
        max_acc = max(self.val_accuracies) if self.val_accuracies else 0
        filename = f"training_log_{self.timestamp}_best{max_acc:.2f}.csv"
        filepath = os.path.join(self.experiment_dir, "logs", filename)
        
        df.to_csv(filepath, index=False)
        print(f"✅ Training log saved to: {filepath}")
        return df, filepath
        
    def plot_training_curves(self):
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Training Loss
        ax1.plot(self.epochs, self.train_losses, 'b-', linewidth=2, label='Training Loss')
        ax1.set_title('Training Loss Curve', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Validation Accuracy
        ax2.plot(self.epochs, self.val_accuracies, 'g-', linewidth=2, label='Validation Accuracy')
        ax2.set_title('Validation Accuracy Curve', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Attention Map Loss
        ax3.plot(self.epochs, self.attnmap_losses, 'r-', linewidth=2, label='Attention Map Loss')
        ax3.set_title('Attention Map Loss Curve', fontsize=14, fontweight='bold')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Loss')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Learning Rate
        ax4.plot(self.epochs, self.learning_rates, 'm-', linewidth=2, label='Learning Rate')
        ax4.set_title('Learning Rate Change', fontsize=14, fontweight='bold')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Learning Rate')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 生成带最高准确率的文件名
        max_acc = max(self.val_accuracies) if self.val_accuracies else 0
        filename = f"training_curves_{self.timestamp}_best{max_acc:.2f}.png"
        filepath = os.path.join(self.experiment_dir, "plots", filename)
        
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"✅ Training curves saved to: {filepath}")
        plt.show()
        
        return filepath
    
    def save_model(self, model, best_acc, epoch, is_final=False):
        """保存模型，文件名包含最高准确率和轮数"""
        max_acc = max(self.val_accuracies) if self.val_accuracies else best_acc
        
        if is_final:
            # 最终保存时，只保留最优模型，并标注轮数
            filename = f"best_model_epoch{epoch}_accuracy{max_acc:.2f}.pth"
            filepath = os.path.join(self.experiment_dir, "models", filename)
            
            # 删除之前保存的所有模型文件
            model_dir = os.path.join(self.experiment_dir, "models")
            for old_file in os.listdir(model_dir):
                if old_file.startswith("model_epoch") and old_file.endswith(".pth"):
                    old_filepath = os.path.join(model_dir, old_file)
                    try:
                        os.remove(old_filepath)
                        print(f"🗑️ Removed old model: {old_file}")
                    except Exception as e:
                        print(f"⚠️ Failed to remove {old_file}: {e}")
        else:
            # 训练过程中保存临时模型
            filename = f"model_epoch{epoch}_best{max_acc:.2f}.pth"
            filepath = os.path.join(self.experiment_dir, "models", filename)
        
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'best_accuracy': max_acc,
            'val_accuracies': self.val_accuracies,
            'train_losses': self.train_losses,
            'attnmap_losses': self.attnmap_losses,
            'learning_rates': self.learning_rates
        }, filepath)
        
        if is_final:
            print(f"✅ Final best model saved to: {filepath}")
        else:
            print(f"✅ Model saved to: {filepath}")
        return filepath
    
    def save_config(self, config_dict):
        """保存训练配置"""
        max_acc = max(self.val_accuracies) if self.val_accuracies else 0
        filename = f"config_{self.timestamp}_best{max_acc:.2f}.json"
        filepath = os.path.join(self.experiment_dir, "configs", filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Training config saved to: {filepath}")
        return filepath
    
    def generate_summary(self):
        """Generate training summary"""
        if not self.val_accuracies:
            return "Training not started yet"
        
        max_acc = max(self.val_accuracies)
        max_acc_epoch = self.epochs[self.val_accuracies.index(max_acc)]
        
        summary = f"""
📊 Training Summary - {self.experiment_name}
{'='*50}
Total Epochs: {len(self.epochs)}
Best Validation Accuracy: {max_acc:.2f}% (Epoch {max_acc_epoch})
Final Training Loss: {self.train_losses[-1]:.4f}
Final Validation Accuracy: {self.val_accuracies[-1]:.2f}%
Final Attention Map Loss: {self.attnmap_losses[-1]:.4f}
Final Learning Rate: {self.learning_rates[-1]:.6f}

📁 Results Folder: {self.experiment_dir}
"""
        return summary

# 创建训练记录器
logger = TrainingLogger()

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
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=True)

# 模型加载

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


model = create_model('swinv2_tiny_window8_256', pretrained=True, num_classes=num_classes).to(device)


# 注册 Swin Transformer 的所有 stage 输出（假设 timm SwinV2 有 layers 属性）
num_layers = len(model.layers)
for i in range(num_layers):
    lname = f'layer_{i}'
    layer_names.append(lname)
    model.layers[i].register_forward_hook(get_layer_output_hook(lname))

# 注册最后一个 PatchMerging 层的 hook，保存 merging 前后特征
merging_in = {}
merging_out = {}
def get_merging_hook(name):
    def hook(module, input, output):
        merging_in[name] = input[0].detach()  # [B, H*W, C]
        merging_out[name] = output.detach()   # [B, H'*W', C']
    return hook

# timm SwinV2 每个 stage 末尾有 patch_merging 层
last_merging = model.layers[-1].downsample
last_merging.register_forward_hook(get_merging_hook('last_merging'))

# 损失函数与优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=lr)
# 添加学习率调度器
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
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
    if name not in projectors:
        proj = PatchProjector(in_dim, out_dim).to(device)
        projectors[name] = proj
        if name not in projector_optim_added:
            optimizer.add_param_group({'params': list(proj.parameters())})
            projector_optim_added.add(name)
    else:
        projectors[name] = projectors[name].to(device)
    return projectors[name]

for epoch in range(epochs):

    model.train()  # 设置为训练模式
    loop = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
    running_loss = 0.0
    running_infonce_loss = 0.0
    num_batches = 0

    # 打印所有层的输出尺寸，方便调试和选择对比层
    print("[Layer Output Shapes]")
    for lname in layer_names:
        if lname in layer_dims:
            print(f"{lname}: {layer_dims[lname]}")
    print(f"Current comparison layers: {layer_names[compare_layer_i]} and {layer_names[compare_layer_j]}")

    for batch_idx, (images, labels) in enumerate(loop):
        images, labels = images.to(device), labels.to(device)  # 数据迁移到GPU
        
        # 梯度累积：只在第一步清零梯度
        if batch_idx % accumulation_steps == 0:
            optimizer.zero_grad()
            
        layer_outputs.clear()  # 清空 transformer 层 hook 输出
        merging_in.clear()     # 清空 merging hook 输入
        merging_out.clear()    # 清空 merging hook 输出
        outputs = model(images)  # 前向传播，自动触发hook，保存各层输出

        # 获取最后一个 PatchMerging 层的输入输出，做空间对齐loss
        try:
            low_feat = merging_in['last_merging']   # PatchMerging前的低层特征 [B, N_low, C]
            high_feat = merging_out['last_merging'] # PatchMerging后的高层特征 [B, N_high, C]
            # 保证特征为 [B, N, D] 形状
            def to_bnd(x):
                if x.dim() == 4:
                    B, H, W, C = x.shape
                    return x.view(B, H*W, C)
                elif x.dim() == 3:
                    return x
                elif x.dim() == 2:
                    N, D = x.shape
                    return x.unsqueeze(0)  # [1, N, D]
                else:
                    raise ValueError(f"Unknown shape: {x.shape}")
            low_feat = to_bnd(low_feat)
            high_feat = to_bnd(high_feat)
            # 自动 projector 对齐维度（如低高层特征维度不同则映射到同一维度）
            dim_low = low_feat.shape[-1]
            dim_high = high_feat.shape[-1]
            if dim_low != dim_high:
                out_dim = max(dim_low, dim_high)
                projector_low = get_projector(dim_low, out_dim, 'proj_low', device)
                projector_high = get_projector(dim_high, out_dim, 'proj_high', device)
                low_feat = projector_low(low_feat.to(device))
                high_feat = projector_high(high_feat.to(device))
            else:
                low_feat = low_feat.to(device)
                high_feat = high_feat.to(device)
            # PatchMerging聚合：每N_high个高层patch对应ratio个低层patch，做平均聚合
            B, N_low, D = low_feat.shape
            B2, N_high, D2 = high_feat.shape
            assert B == B2 and D == D2, f"Batch or dim mismatch: {low_feat.shape}, {high_feat.shape}"
            ratio = N_low // N_high
            if N_low % N_high != 0:
                raise ValueError(f"N_low {N_low} not divisible by N_high {N_high}")
            low_feat_agg = low_feat.view(B, N_high, ratio, D).mean(dim=2)  # [B, N_high, D]
            # 打印聚合后特征和高层特征的 shape，便于定位 batch/dim mismatch
            #print(f"[Debug] low_feat_agg shape: {low_feat_agg.shape}, high_feat shape: {high_feat.shape}")
            # 用 InfoNCE loss 计算空间对齐loss（自定义实现）
            attnmap_loss = compute_patch_infonce_loss([low_feat_agg, high_feat], 0, 1)
        except Exception as e:
            print(f"[AttnMap] Failed to compute at epoch {epoch+1}: {e}")
            attnmap_loss = 0.0

        loss = criterion(outputs, labels)  # 交叉熵主分类loss
        if isinstance(attnmap_loss, torch.Tensor):
            attnmap_loss = attnmap_loss.to(loss.device)
            # Due to smaller batch size, increase attention map loss weight
            total_loss = loss + 0.02 * attnmap_loss  # Total loss = main loss + spatial alignment loss
        else:
            total_loss = loss

        total_loss.backward()  # 反向传播
        
        # 梯度累积：每accumulation_steps步更新一次参数
        if (batch_idx + 1) % accumulation_steps == 0:
            optimizer.step()       # 优化器更新参数

        running_loss += loss.item()  # 累加主loss
        if isinstance(attnmap_loss, torch.Tensor):
            running_infonce_loss += attnmap_loss.item()  # 累加空间对齐loss
        num_batches += 1
        
        # tqdm进度条显示当前平均loss
        loop.set_postfix(loss=running_loss / (num_batches + 1e-8), attnmap=attnmap_loss.item() if isinstance(attnmap_loss, torch.Tensor) else attnmap_loss)

    # 计算epoch平均损失
    avg_train_loss = running_loss / num_batches
    avg_attnmap_loss = running_infonce_loss / num_batches
    current_lr = optimizer.param_groups[0]['lr']

    # 每个epoch结束后做一次验证集评估
    val_acc = evaluate(model, val_loader)
    print(f"Epoch {epoch+1} Validation Accuracy: {val_acc:.4f}")
    
    # 每个epoch结束后更新学习率
    scheduler.step()
    
    # 记录训练数据
    logger.log_epoch(epoch+1, avg_train_loss, val_acc*100, avg_attnmap_loss, current_lr)
    
    # 保存最优模型
    if val_acc > best_acc:
        best_acc = val_acc
        model_path = logger.save_model(model, best_acc, epoch+1)
        print(f"✅ Saved best model (accuracy: {best_acc:.4f})")
        
    # 每10个epoch保存一次训练曲线
    if (epoch + 1) % 10 == 0:
        logger.plot_training_curves()
        logger.save_to_csv()

# 训练结束后的最终保存
print("\n" + "="*50)
print("Training completed!")
print(f"Best validation accuracy: {best_acc:.4f}")

# 保存最终最优模型（删除之前的临时模型）
final_model_path = logger.save_model(model, best_acc, epochs, is_final=True)

# 保存最终训练记录
final_df, log_path = logger.save_to_csv()
plot_path = logger.plot_training_curves()

# 保存训练配置
config = {
    'experiment_name': logger.experiment_name,
    'batch_size': batch_size,
    'learning_rate': lr,
    'epochs': epochs,
    'accumulation_steps': accumulation_steps,
    'gpu_id': gpu_id,
    'best_accuracy': best_acc,
    'final_train_loss': logger.train_losses[-1] if logger.train_losses else 0,
    'final_val_accuracy': logger.val_accuracies[-1] if logger.val_accuracies else 0,
    'final_attnmap_loss': logger.attnmap_losses[-1] if logger.attnmap_losses else 0,
    'log_file': log_path,
    'plot_file': plot_path,
    'final_model_file': final_model_path
}

config_path = logger.save_config(config)

# 打印训练总结
print(logger.generate_summary())
