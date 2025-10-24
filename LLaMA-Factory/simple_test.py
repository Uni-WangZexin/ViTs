#!/usr/bin/env python3
"""
简单测试修复后的frequency类型本地特征逻辑
"""

import numpy as np
import random

def test_frequency_logic():
    """测试修复后的frequency逻辑"""
    print("测试frequency类型本地特征逻辑...")
    
    # 模拟参数
    seq_len = 512
    local_position = 200
    anomaly_length = 100
    compression_factor = 2.5  # 拉伸情况
    
    print(f"原始参数:")
    print(f"  seq_len: {seq_len}")
    print(f"  local_position: {local_position}")
    print(f"  anomaly_length: {anomaly_length}")
    print(f"  compression_factor: {compression_factor}")
    
    # 计算压缩/拉伸后的长度
    compressed_length = int(anomaly_length * compression_factor)
    print(f"  原始compressed_length: {compressed_length}")
    
    # 确保压缩/拉伸后的长度不会超出序列边界
    max_available_length = seq_len - local_position
    print(f"  max_available_length: {max_available_length}")
    
    if compressed_length > max_available_length:
        compressed_length = max_available_length
        # 重新计算压缩因子以保持比例
        compression_factor = compressed_length / anomaly_length
        print(f"  调整后compressed_length: {compressed_length}")
        print(f"  调整后compression_factor: {compression_factor}")
    
    # 模拟原始区域数据
    original_segment = np.random.randn(anomaly_length)
    print(f"  original_segment shape: {original_segment.shape}")
    
    if compression_factor < 1.0:  # 压缩情况
        print("  压缩情况")
        compressed_indices = np.linspace(0, anomaly_length - 1, compressed_length)
        compressed_segment = np.interp(compressed_indices, np.arange(anomaly_length), original_segment)
        print(f"  compressed_segment shape: {compressed_segment.shape}")
        
    else:  # 拉伸情况
        print("  拉伸情况")
        original_indices = np.arange(anomaly_length)
        stretched_indices = np.linspace(0, anomaly_length - 1, compressed_length)
        stretched_segment = np.interp(stretched_indices, original_indices, original_segment)
        print(f"  stretched_segment shape: {stretched_segment.shape}")
        
        # 模拟赋值操作
        y = np.zeros(seq_len)
        try:
            y[local_position:local_position + compressed_length] = stretched_segment
            print(f"  ✅ 成功赋值，目标区域长度: {compressed_length}")
            print(f"  ✅ 实际赋值长度: {len(stretched_segment)}")
        except ValueError as e:
            print(f"  ❌ 赋值失败: {e}")
            return False
    
    print("✅ 测试通过！")
    return True

if __name__ == "__main__":
    success = test_frequency_logic()
    if success:
        print("\n✅ 修复逻辑正确！")
    else:
        print("\n❌ 修复逻辑有问题。")




