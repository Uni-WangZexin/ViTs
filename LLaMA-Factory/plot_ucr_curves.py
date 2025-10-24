#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UCR时间序列数据集可视化工具
绘制所有UCR数据集中的时间序列曲线，并用浅红色阴影标注label为1的区域
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def plot_time_series_with_anomalies(data, title, save_path=None):
    """
    绘制时间序列曲线，并用浅红色阴影标注异常区域
    
    Args:
        data: DataFrame，包含'value'和'label'列
        title: 图表标题
        save_path: 保存路径，如果为None则不保存
    """
    fig, ax = plt.subplots(figsize=(15, 6))
    
    # 绘制时间序列曲线
    x = range(len(data))
    y = data['value'].values
    
    ax.plot(x, y, 'b-', linewidth=0.8, alpha=0.8, label='时间序列')
    
    # 找到label为1的区域
    labels = data['label'].values
    anomaly_indices = np.where(labels == 1)[0]
    
    if len(anomaly_indices) > 0:
        # 将连续的异常点分组
        anomaly_groups = []
        current_group = [anomaly_indices[0]]
        
        for i in range(1, len(anomaly_indices)):
            if anomaly_indices[i] - anomaly_indices[i-1] == 1:
                current_group.append(anomaly_indices[i])
            else:
                anomaly_groups.append(current_group)
                current_group = [anomaly_indices[i]]
        anomaly_groups.append(current_group)
        
        # 为每个异常区域添加浅红色阴影
        for group in anomaly_groups:
            start_idx = group[0]
            end_idx = group[-1]
            ax.axvspan(start_idx, end_idx + 1, alpha=0.3, color='red', 
                      label='异常区域' if group == anomaly_groups[0] else "")
    
    # 设置图表属性
    ax.set_title(f'{title}\n(数据点: {len(data)}, 异常点: {len(anomaly_indices)})', 
                fontsize=12, fontweight='bold')
    ax.set_xlabel('时间点', fontsize=10)
    ax.set_ylabel('数值', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"已保存: {save_path}")
    
    plt.close()

def process_ucr_dataset(data_dir, output_dir):
    """
    处理UCR数据集目录中的所有CSV文件
    
    Args:
        data_dir: UCR数据集目录路径
        output_dir: 输出图片目录路径
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取所有CSV文件
    csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    csv_files.sort()  # 按文件名排序
    
    print(f"找到 {len(csv_files)} 个CSV文件")
    
    # 统计信息
    total_files = len(csv_files)
    processed_files = 0
    error_files = []
    
    for i, csv_file in enumerate(csv_files, 1):
        try:
            print(f"正在处理 ({i}/{total_files}): {csv_file}")
            
            # 读取CSV文件
            file_path = os.path.join(data_dir, csv_file)
            data = pd.read_csv(file_path)
            
            # 检查数据格式
            if 'value' not in data.columns or 'label' not in data.columns:
                print(f"  警告: {csv_file} 缺少必要的列 (value, label)")
                continue
            
            # 生成输出文件名
            base_name = os.path.splitext(csv_file)[0]
            output_file = f"{base_name}_plot.png"
            output_path = os.path.join(output_dir, output_file)
            
            # 绘制图表
            plot_time_series_with_anomalies(data, base_name, output_path)
            
            processed_files += 1
            
        except Exception as e:
            print(f"  错误: 处理 {csv_file} 时出错: {str(e)}")
            error_files.append(csv_file)
            continue
    
    # 打印统计信息
    print(f"\n处理完成!")
    print(f"成功处理: {processed_files} 个文件")
    print(f"处理失败: {len(error_files)} 个文件")
    
    if error_files:
        print("失败的文件:")
        for file in error_files:
            print(f"  - {file}")

def create_summary_plot(data_dir, output_dir, max_files=20):
    """
    创建一个包含多个数据集子图的汇总图表
    
    Args:
        data_dir: UCR数据集目录路径
        output_dir: 输出图片目录路径
        max_files: 最多显示的文件数量
    """
    csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    csv_files.sort()
    
    # 限制文件数量
    if len(csv_files) > max_files:
        csv_files = csv_files[:max_files]
        print(f"由于文件数量较多，只显示前 {max_files} 个文件")
    
    # 计算子图布局
    n_files = len(csv_files)
    n_cols = 4
    n_rows = (n_files + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 5 * n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    for i, csv_file in enumerate(csv_files):
        try:
            row = i // n_cols
            col = i % n_cols
            ax = axes[row, col]
            
            # 读取数据
            file_path = os.path.join(data_dir, csv_file)
            data = pd.read_csv(file_path)
            
            if 'value' not in data.columns or 'label' not in data.columns:
                ax.text(0.5, 0.5, f'{csv_file}\n格式错误', 
                       ha='center', va='center', transform=ax.transAxes)
                continue
            
            # 绘制时间序列
            x = range(len(data))
            y = data['value'].values
            ax.plot(x, y, 'b-', linewidth=0.5, alpha=0.8)
            
            # 标注异常区域
            labels = data['label'].values
            anomaly_indices = np.where(labels == 1)[0]
            
            if len(anomaly_indices) > 0:
                # 简化异常区域标注
                for idx in anomaly_indices:
                    ax.axvline(x=idx, color='red', alpha=0.3, linewidth=1)
            
            # 设置子图属性
            ax.set_title(f'{os.path.splitext(csv_file)[0]}\n({len(data)}点, {len(anomaly_indices)}异常)', 
                        fontsize=8)
            ax.grid(True, alpha=0.3)
            ax.tick_params(labelsize=6)
            
        except Exception as e:
            ax.text(0.5, 0.5, f'{csv_file}\n错误: {str(e)[:20]}...', 
                   ha='center', va='center', transform=ax.transAxes, fontsize=6)
    
    # 隐藏多余的子图
    for i in range(n_files, n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        axes[row, col].set_visible(False)
    
    plt.suptitle('UCR时间序列数据集汇总图', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    # 保存汇总图
    summary_path = os.path.join(output_dir, 'UCR_summary_plot.png')
    plt.savefig(summary_path, dpi=300, bbox_inches='tight')
    print(f"已保存汇总图: {summary_path}")
    plt.close()

def main():
    """主函数"""
    # 设置路径
    data_dir = "/root/LLaMA-Factory/public_ts_data/UCR"
    output_dir = "/root/LLaMA-Factory/UCR_plots"
    
    print("UCR时间序列数据集可视化工具")
    print("=" * 50)
    
    # 检查数据目录是否存在
    if not os.path.exists(data_dir):
        print(f"错误: 数据目录不存在: {data_dir}")
        return
    
    # 处理所有CSV文件
    print("开始处理UCR数据集...")
    process_ucr_dataset(data_dir, output_dir)
    
    # 创建汇总图
    print("\n创建汇总图...")
    create_summary_plot(data_dir, output_dir, max_files=20)
    
    print(f"\n所有图片已保存到: {output_dir}")

if __name__ == "__main__":
    main()




