#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速修复内存问题
"""

import torch
import os

def quick_memory_fix():
    """快速修复内存问题"""
    print("🔧 快速修复内存问题")
    print("="*40)
    
    # 1. 设置内存优化环境变量
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    print("✅ 已设置 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True")
    
    # 2. 检查GPU状态
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        print(f"\n📊 GPU状态检查:")
        
        best_gpu = None
        best_free_memory = 0
        
        for i in range(gpu_count):
            props = torch.cuda.get_device_properties(i)
            total_memory = props.total_memory / 1024**3
            allocated_memory = torch.cuda.memory_allocated(i) / 1024**3
            free_memory = total_memory - allocated_memory
            
            print(f"  GPU {i}: {props.name}")
            print(f"    显存总量: {total_memory:.1f} GB")
            print(f"    已用显存: {allocated_memory:.1f} GB")
            print(f"    可用显存: {free_memory:.1f} GB")
            
            if free_memory > best_free_memory:
                best_free_memory = free_memory
                best_gpu = i
        
        if best_gpu is not None:
            print(f"\n✅ 推荐使用GPU {best_gpu} (可用显存最多: {best_free_memory:.1f} GB)")
            
            # 3. 生成修改后的训练脚本
            generate_fixed_script(best_gpu)
            
            # 4. 设置环境变量
            os.environ['CUDA_VISIBLE_DEVICES'] = str(best_gpu)
            print(f"✅ 已设置CUDA_VISIBLE_DEVICES={best_gpu}")
            
            return best_gpu
    else:
        print("❌ 未发现可用的GPU")
        return None

def generate_fixed_script(gpu_id):
    """生成修复后的训练脚本"""
    script_content = f'''# 修复后的训练脚本 - 使用GPU {gpu_id}
import os
import torch

# 内存优化设置
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
torch.backends.cudnn.benchmark = True

# 设置GPU
gpu_id = {gpu_id}
device = torch.device(f"cuda:{{gpu_id}}" if torch.cuda.is_available() else "cpu")

if torch.cuda.is_available():
    torch.cuda.set_device(gpu_id)
    print(f"✅ 使用GPU {{gpu_id}}: {{torch.cuda.get_device_name(gpu_id)}}")
    print(f"   显存总量: {{torch.cuda.get_device_properties(gpu_id).total_memory / 1024**3:.1f}} GB")
    print(f"   当前可用显存: {{torch.cuda.memory_allocated(gpu_id) / 1024**3:.1f}} GB")

# 动态调整batch size
total_memory = torch.cuda.get_device_properties(gpu_id).total_memory / 1024**3
if total_memory < 8:
    batch_size = 64
    print(f"   ⚠️ 显存较小，调整batch_size为: {{batch_size}}")
elif total_memory < 16:
    batch_size = 96
    print(f"   ⚠️ 显存中等，调整batch_size为: {{batch_size}}")
else:
    batch_size = 128
    print(f"   ✅ 显存充足，使用batch_size: {{batch_size}}")

print("\\n🚀 现在可以运行训练了！")
print("python attentionmap_test_onecard.py")
'''
    
    with open('fixed_training_script.py', 'w', encoding='utf-8') as f:
        f.write(script_content)
    
    print("✅ 已生成修复后的脚本: fixed_training_script.py")

def main():
    best_gpu = quick_memory_fix()
    
    if best_gpu is not None:
        print(f"\n🎯 解决方案:")
        print(f"1. 使用GPU {best_gpu} 进行训练")
        print(f"2. 已设置内存优化参数")
        print(f"3. 已生成修复后的脚本")
        
        print(f"\n📝 下一步操作:")
        print(f"1. 修改 attentionmap_test_onecard.py 中的 gpu_id = {best_gpu}")
        print(f"2. 或者运行: CUDA_VISIBLE_DEVICES={best_gpu} python attentionmap_test_onecard.py")
        print(f"3. 如果仍有内存问题，可以进一步减少batch_size")
        
        # 询问是否要修改原脚本
        try:
            choice = input(f"\n是否要自动修改 attentionmap_test_onecard.py 使用GPU {best_gpu}? (y/n): ").lower()
            if choice in ['y', 'yes', '是']:
                modify_original_script(best_gpu)
        except KeyboardInterrupt:
            print("\n已取消")

def modify_original_script(gpu_id):
    """修改原始训练脚本"""
    try:
        with open('attentionmap_test_onecard.py', 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 替换GPU ID
        import re
        content = re.sub(r'gpu_id = \d+', f'gpu_id = {gpu_id}', content)
        
        with open('attentionmap_test_onecard.py', 'w', encoding='utf-8') as f:
            f.write(content)
        
        print(f"✅ 已修改 attentionmap_test_onecard.py 使用GPU {gpu_id}")
        print("现在可以直接运行: python attentionmap_test_onecard.py")
        
    except Exception as e:
        print(f"❌ 修改失败: {e}")
        print("请手动修改 attentionmap_test_onecard.py 中的 gpu_id 变量")

if __name__ == "__main__":
    main() 