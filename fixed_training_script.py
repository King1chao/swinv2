# 修复后的训练脚本 - 使用GPU 0
import os
import torch

# 内存优化设置
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
torch.backends.cudnn.benchmark = True

# 设置GPU
gpu_id = 0
device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")

if torch.cuda.is_available():
    torch.cuda.set_device(gpu_id)
    print(f"✅ 使用GPU {gpu_id}: {torch.cuda.get_device_name(gpu_id)}")
    print(f"   显存总量: {torch.cuda.get_device_properties(gpu_id).total_memory / 1024**3:.1f} GB")
    print(f"   当前可用显存: {torch.cuda.memory_allocated(gpu_id) / 1024**3:.1f} GB")

# 动态调整batch size
total_memory = torch.cuda.get_device_properties(gpu_id).total_memory / 1024**3
if total_memory < 8:
    batch_size = 64
    print(f"   ⚠️ 显存较小，调整batch_size为: {batch_size}")
elif total_memory < 16:
    batch_size = 96
    print(f"   ⚠️ 显存中等，调整batch_size为: {batch_size}")
else:
    batch_size = 128
    print(f"   ✅ 显存充足，使用batch_size: {batch_size}")

print("\n🚀 现在可以运行训练了！")
print("python attentionmap_test_onecard.py")
