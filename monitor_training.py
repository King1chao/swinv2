#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练监控脚本
实时查看训练进度和结果
"""

import pandas as pd
import matplotlib.pyplot as plt
import glob
import os
import time
from datetime import datetime

def find_latest_training_log():
    """找到最新的训练日志文件"""
    log_files = glob.glob('training_log_*.csv')
    if not log_files:
        return None
    
    # 按修改时间排序，返回最新的
    latest_file = max(log_files, key=os.path.getmtime)
    return latest_file

def plot_latest_training_curves():
    """绘制最新的训练曲线"""
    log_file = find_latest_training_log()
    if not log_file:
        print("❌ 未找到训练日志文件")
        return
    
    print(f"📊 正在绘制训练曲线: {log_file}")
    df = pd.read_csv(log_file)
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # 训练损失
    ax1.plot(df['epoch'], df['train_loss'], 'b-', linewidth=2, label='训练损失')
    ax1.set_title('训练损失曲线', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 验证准确率
    ax2.plot(df['epoch'], df['val_accuracy'], 'g-', linewidth=2, label='验证准确率')
    ax2.set_title('验证准确率曲线', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Attention Map损失
    ax3.plot(df['epoch'], df['attnmap_loss'], 'r-', linewidth=2, label='Attention Map损失')
    ax3.set_title('Attention Map损失曲线', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Loss')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 学习率
    ax4.plot(df['epoch'], df['learning_rate'], 'm-', linewidth=2, label='学习率')
    ax4.set_title('学习率变化', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Learning Rate')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 打印训练统计
    print("\n📈 训练统计:")
    print(f"总训练轮数: {len(df)}")
    print(f"最终训练损失: {df['train_loss'].iloc[-1]:.4f}")
    print(f"最终验证准确率: {df['val_accuracy'].iloc[-1]:.2f}%")
    print(f"最佳验证准确率: {df['val_accuracy'].max():.2f}%")
    print(f"最终Attention Map损失: {df['attnmap_loss'].iloc[-1]:.4f}")

def monitor_training_realtime():
    """实时监控训练进度"""
    print("🔄 开始实时监控训练进度...")
    print("按 Ctrl+C 停止监控")
    
    last_modified = 0
    try:
        while True:
            log_file = find_latest_training_log()
            if log_file and os.path.exists(log_file):
                current_modified = os.path.getmtime(log_file)
                if current_modified > last_modified:
                    df = pd.read_csv(log_file)
                    if len(df) > 0:
                        latest = df.iloc[-1]
                        print(f"\n⏰ {datetime.now().strftime('%H:%M:%S')} - Epoch {latest['epoch']}")
                        print(f"   训练损失: {latest['train_loss']:.4f}")
                        print(f"   验证准确率: {latest['val_accuracy']:.2f}%")
                        print(f"   Attention Map损失: {latest['attnmap_loss']:.4f}")
                        print(f"   学习率: {latest['learning_rate']:.6f}")
                        
                        # 如果准确率有提升，特别标注
                        if len(df) > 1:
                            prev_acc = df.iloc[-2]['val_accuracy']
                            if latest['val_accuracy'] > prev_acc:
                                print(f"   🎉 准确率提升: {prev_acc:.2f}% → {latest['val_accuracy']:.2f}%")
                        
                        last_modified = current_modified
            time.sleep(30)  # 每30秒检查一次
    except KeyboardInterrupt:
        print("\n⏹️ 监控已停止")
        plot_latest_training_curves()

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "plot":
        plot_latest_training_curves()
    else:
        monitor_training_realtime() 