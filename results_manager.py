#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实验结果管理器
帮助查看和管理所有实验结果
"""

import os
import json
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import glob

class ResultsManager:
    def __init__(self, results_dir="training_results"):
        self.results_dir = results_dir
        self.experiments = self.scan_experiments()
    
    def scan_experiments(self):
        """扫描所有实验"""
        experiments = []
        
        if not os.path.exists(self.results_dir):
            print(f"❌ 结果文件夹不存在: {self.results_dir}")
            return experiments
        
        for exp_dir in os.listdir(self.results_dir):
            exp_path = os.path.join(self.results_dir, exp_dir)
            if os.path.isdir(exp_path):
                experiment = self.parse_experiment(exp_path)
                if experiment:
                    experiments.append(experiment)
        
        # 按时间排序
        experiments.sort(key=lambda x: x['timestamp'], reverse=True)
        return experiments
    
    def parse_experiment(self, exp_path):
        """解析单个实验"""
        exp_name = os.path.basename(exp_path)
        
        # 查找配置文件
        config_files = glob.glob(os.path.join(exp_path, "configs", "*.json"))
        if not config_files:
            return None
        
        # 读取最新的配置文件
        config_file = max(config_files, key=os.path.getmtime)
        
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                config = json.load(f)
            
            # 查找日志文件
            log_files = glob.glob(os.path.join(exp_path, "logs", "*.csv"))
            log_file = max(log_files, key=os.path.getmtime) if log_files else None
            
            # 查找模型文件
            model_files = glob.glob(os.path.join(exp_path, "models", "*.pth"))
            model_file = max(model_files, key=os.path.getmtime) if model_files else None
            
            # 查找图片文件
            plot_files = glob.glob(os.path.join(exp_path, "plots", "*.png"))
            plot_file = max(plot_files, key=os.path.getmtime) if plot_files else None
            
            return {
                'name': exp_name,
                'path': exp_path,
                'timestamp': config.get('experiment_name', exp_name).split('_')[-1],
                'config': config,
                'log_file': log_file,
                'model_file': model_file,
                'plot_file': plot_file,
                'best_accuracy': config.get('best_accuracy', 0),
                'final_accuracy': config.get('final_val_accuracy', 0)
            }
        except Exception as e:
            print(f"⚠️ 解析实验失败 {exp_name}: {e}")
            return None
    
    def list_experiments(self):
        """列出所有实验"""
        print(f"📊 实验结果管理器")
        print(f"结果文件夹: {self.results_dir}")
        print(f"发现 {len(self.experiments)} 个实验")
        print("="*80)
        
        for i, exp in enumerate(self.experiments, 1):
            print(f"{i:2d}. {exp['name']}")
            print(f"    时间: {exp['timestamp']}")
            print(f"    最佳准确率: {exp['best_accuracy']:.2f}%")
            print(f"    最终准确率: {exp['final_accuracy']:.2f}%")
            print(f"    路径: {exp['path']}")
            print()
    
    def show_experiment_details(self, exp_index):
        """显示实验详情"""
        if exp_index < 0 or exp_index >= len(self.experiments):
            print("❌ 实验索引无效")
            return
        
        exp = self.experiments[exp_index]
        print(f"📋 实验详情: {exp['name']}")
        print("="*50)
        
        config = exp['config']
        print(f"实验名称: {config.get('experiment_name', 'N/A')}")
        print(f"最佳准确率: {config.get('best_accuracy', 0):.2f}%")
        print(f"最终准确率: {config.get('final_val_accuracy', 0):.2f}%")
        print(f"训练轮数: {config.get('epochs', 0)}")
        print(f"批次大小: {config.get('batch_size', 0)}")
        print(f"学习率: {config.get('learning_rate', 0)}")
        print(f"GPU ID: {config.get('gpu_id', 'N/A')}")
        print(f"梯度累积步数: {config.get('accumulation_steps', 0)}")
        print(f"最终训练损失: {config.get('final_train_loss', 0):.4f}")
        print(f"最终Attention Map损失: {config.get('final_attnmap_loss', 0):.4f}")
        
        print(f"\n📁 文件位置:")
        print(f"  配置: {exp['config_file'] if 'config_file' in exp else 'N/A'}")
        print(f"  日志: {exp['log_file'] if exp['log_file'] else 'N/A'}")
        print(f"  模型: {exp['model_file'] if exp['model_file'] else 'N/A'}")
        print(f"  图片: {exp['plot_file'] if exp['plot_file'] else 'N/A'}")
    
    def plot_experiment(self, exp_index):
        """绘制实验曲线"""
        if exp_index < 0 or exp_index >= len(self.experiments):
            print("❌ 实验索引无效")
            return
        
        exp = self.experiments[exp_index]
        if not exp['log_file']:
            print("❌ 未找到日志文件")
            return
        
        try:
            df = pd.read_csv(exp['log_file'])
            
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 训练损失
            ax1.plot(df['epoch'], df['train_loss'], 'b-', linewidth=2, label='训练损失')
            ax1.set_title(f'训练损失曲线 - {exp["name"]}', fontsize=12, fontweight='bold')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 验证准确率
            ax2.plot(df['epoch'], df['val_accuracy'], 'g-', linewidth=2, label='验证准确率')
            ax2.set_title(f'验证准确率曲线 - {exp["name"]}', fontsize=12, fontweight='bold')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Accuracy (%)')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # Attention Map损失
            ax3.plot(df['epoch'], df['attnmap_loss'], 'r-', linewidth=2, label='Attention Map损失')
            ax3.set_title(f'Attention Map损失曲线 - {exp["name"]}', fontsize=12, fontweight='bold')
            ax3.set_xlabel('Epoch')
            ax3.set_ylabel('Loss')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # 学习率
            ax4.plot(df['epoch'], df['learning_rate'], 'm-', linewidth=2, label='学习率')
            ax4.set_title(f'学习率变化 - {exp["name"]}', fontsize=12, fontweight='bold')
            ax4.set_xlabel('Epoch')
            ax4.set_ylabel('Learning Rate')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            print(f"❌ 绘制失败: {e}")
    
    def compare_experiments(self, exp_indices):
        """比较多个实验"""
        if not exp_indices or len(exp_indices) < 2:
            print("❌ 需要至少2个实验进行比较")
            return
        
        experiments = [self.experiments[i] for i in exp_indices if 0 <= i < len(self.experiments)]
        if len(experiments) < 2:
            print("❌ 有效的实验数量不足")
            return
        
        plt.figure(figsize=(12, 8))
        
        for exp in experiments:
            if exp['log_file']:
                try:
                    df = pd.read_csv(exp['log_file'])
                    plt.plot(df['epoch'], df['val_accuracy'], 
                            linewidth=2, label=f"{exp['name']} (最佳: {exp['best_accuracy']:.2f}%)")
                except Exception as e:
                    print(f"⚠️ 读取实验 {exp['name']} 失败: {e}")
        
        plt.title('实验比较 - 验证准确率', fontsize=14, fontweight='bold')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def find_best_experiment(self):
        """找到最佳实验"""
        if not self.experiments:
            print("❌ 没有找到实验")
            return
        
        best_exp = max(self.experiments, key=lambda x: x['best_accuracy'])
        print(f"🏆 最佳实验: {best_exp['name']}")
        print(f"   最佳准确率: {best_exp['best_accuracy']:.2f}%")
        print(f"   时间: {best_exp['timestamp']}")
        print(f"   路径: {best_exp['path']}")
        
        return best_exp

def main():
    manager = ResultsManager()
    
    if not manager.experiments:
        print("❌ 没有找到实验结果")
        return
    
    while True:
        print("\n🔧 实验结果管理器")
        print("1. 列出所有实验")
        print("2. 查看实验详情")
        print("3. 绘制实验曲线")
        print("4. 比较实验")
        print("5. 找到最佳实验")
        print("6. 退出")
        
        try:
            choice = input("\n请选择操作 (1-6): ").strip()
            
            if choice == '1':
                manager.list_experiments()
            
            elif choice == '2':
                manager.list_experiments()
                exp_idx = input("请输入实验编号: ").strip()
                try:
                    exp_index = int(exp_idx) - 1
                    manager.show_experiment_details(exp_index)
                except ValueError:
                    print("❌ 请输入有效的数字")
            
            elif choice == '3':
                manager.list_experiments()
                exp_idx = input("请输入实验编号: ").strip()
                try:
                    exp_index = int(exp_idx) - 1
                    manager.plot_experiment(exp_index)
                except ValueError:
                    print("❌ 请输入有效的数字")
            
            elif choice == '4':
                manager.list_experiments()
                exp_indices = input("请输入要比较的实验编号 (用空格分隔): ").strip()
                try:
                    indices = [int(x) - 1 for x in exp_indices.split()]
                    manager.compare_experiments(indices)
                except ValueError:
                    print("❌ 请输入有效的数字")
            
            elif choice == '5':
                manager.find_best_experiment()
            
            elif choice == '6':
                print("👋 再见!")
                break
            
            else:
                print("❌ 无效选择")
        
        except KeyboardInterrupt:
            print("\n👋 再见!")
            break
        except Exception as e:
            print(f"❌ 错误: {e}")

if __name__ == "__main__":
    main() 