#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修改metric_set.json文件中的change.attributes字段
从所有可用的类型中随机选择指定数量的类型来替换原有的attributes

使用方法：
python modify_metric_set.py [选择数量] [随机种子]

参数：
- 选择数量：要随机选择的类型数量（默认：3）
- 随机种子：用于确保结果可重现（默认：42）
"""

import json
import random
import os
import sys
from typing import List, Dict, Any


def get_all_change_types() -> List[str]:
    """
    从ts_generator.py中提取所有可用的change类型
    """
    change_types = [
        "shake",
        "upward spike", 
        "downward spike",
        "continuous upward spike",
        "continuous downward spike",
        "upward convex",
        "downward convex",
        "sudden increase",
        "sudden decrease",
        "rapid rise followed by slow decline",
        "slow rise followed by rapid decline", 
        "rapid decline followed by slow rise",
        "slow decline followed by rapid rise",
        "decrease after upward spike",
        "increase after downward spike",
        "increase after upward spike",
        "decrease after downward spike",
        "wide upward spike",
        "wide downward spike",
        "frequency",
        "trend"
    ]
    return change_types


def modify_change_attributes(data: List[Dict[str, Any]], change_types: List[str], num_selections: int) -> None:
    """
    修改数据中所有change字段的attributes
    从所有可用类型中随机选择指定数量的类型
    """
    modified_count = 0
    
    for category_data in data:
        if "attributes" in category_data:
            for metric_name, metric_info in category_data["attributes"].items():
                if isinstance(metric_info, dict) and "change" in metric_info:
                    # 随机选择指定数量的类型
                    selected_types = random.sample(change_types, num_selections)
                    metric_info["change"]["attributes"] = selected_types
                    modified_count += 1
    
    print(f"总共修改了 {modified_count} 个指标的change attributes")


def main():
    """
    主函数：读取、修改并保存metric_set.json文件
    """
    # 解析命令行参数
    num_selections = 3  # 默认选择3个类型
    random_seed = 42     # 默认随机种子
    
    if len(sys.argv) > 1:
        try:
            num_selections = int(sys.argv[1])
        except ValueError:
            print("错误：选择数量必须是整数")
            return
    
    if len(sys.argv) > 2:
        try:
            random_seed = int(sys.argv[2])
        except ValueError:
            print("错误：随机种子必须是整数")
            return
    
    # 文件路径
    input_file = "/root/LLaMA-Factory/ts_new/config/metric_set.json"
    output_file = "/root/LLaMA-Factory/ts_new/config/metric_set_modified.json"
    
    # 检查输入文件是否存在
    if not os.path.exists(input_file):
        print(f"错误：找不到文件 {input_file}")
        return
    
    try:
        # 读取原始JSON文件
        print(f"正在读取 {input_file}...")
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 获取所有可用的change类型
        change_types = get_all_change_types()
        print(f"找到 {len(change_types)} 种可用的change类型")
        
        # 检查选择数量是否合理
        if num_selections > len(change_types):
            print(f"错误：选择数量 ({num_selections}) 不能超过可用类型数量 ({len(change_types)})")
            return
        
        # 设置随机种子
        random.seed(random_seed)
        print(f"使用随机种子: {random_seed}")
        print(f"每个指标将随机选择 {num_selections} 个类型")
        
        # 修改change attributes
        print("正在修改change attributes...")
        modify_change_attributes(data, change_types, num_selections)
        
        # 保存修改后的文件
        print(f"正在保存修改后的文件到 {output_file}...")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
        
        print("修改完成！")
        print(f"原始文件：{input_file}")
        print(f"修改后文件：{output_file}")
        
    except json.JSONDecodeError as e:
        print(f"JSON解析错误：{e}")
    except Exception as e:
        print(f"发生错误：{e}")


if __name__ == "__main__":
    main()
