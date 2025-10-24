#!/usr/bin/env python3
"""
测试修复后的ts_generator.py中的frequency类型本地特征
"""

import sys
import os
sys.path.append('/root/LLaMA-Factory/ts_new')

import numpy as np
import random
from ts_generator import generate_time_series, generate_random_attributes

def test_frequency_local_char():
    """测试frequency类型的本地特征是否还会出现广播错误"""
    print("开始测试frequency类型本地特征...")
    
    # 设置随机种子以便复现
    random.seed(42)
    np.random.seed(42)
    
    # 测试多次以确保修复有效
    for i in range(10):
        print(f"测试第 {i+1} 次...")
        
        try:
            # 生成属性，强制包含frequency类型的本地特征
            attribute_pool = generate_random_attributes(
                overall_attribute={
                    "seasonal": {"no periodic fluctuation": 1.0},
                    "trend": {"keep steady": 1.0},
                    "frequency": {"high frequency": 0.5, "low frequency": 0.5},
                    "noise": {"almost no noise": 1.0},
                },
                change_attribute={"frequency": 1.0},  # 只生成frequency类型
                change_positions=[(None, None)],  # 随机位置
                seq_len=512
            )
            
            # 生成时间序列
            y, updated_attribute_pool = generate_time_series(attribute_pool, seq_len=512)
            
            print(f"  成功生成时间序列，长度: {len(y)}")
            
            # 检查是否有frequency类型的本地特征
            local_chars = updated_attribute_pool.get("local", [])
            frequency_chars = [char for char in local_chars if char["type"] == "frequency"]
            
            if frequency_chars:
                print(f"  发现 {len(frequency_chars)} 个frequency类型特征")
                for char in frequency_chars:
                    print(f"    位置: {char['position_start']}-{char['position_end']}")
            
        except Exception as e:
            print(f"  测试失败: {e}")
            return False
    
    print("所有测试通过！")
    return True

if __name__ == "__main__":
    success = test_frequency_local_char()
    if success:
        print("\n✅ 修复成功！frequency类型本地特征不再出现广播错误。")
    else:
        print("\n❌ 修复失败，仍有问题需要解决。")




