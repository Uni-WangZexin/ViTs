#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修改metric_set.json文件中的change.attributes字段
从所有可用的类型中随机选择3个类型来替换原有的attributes
"""

import json
import random
import os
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
        "frequency"
    ]
    return change_types


def modify_change_attributes(data: List[Dict[str, Any]], change_types: List[str]) -> None:
    """
    修改数据中所有change字段的attributes
    从所有可用类型中随机选择3个
    """
    for category_data in data:
        if "attributes" in category_data:
            for metric_name, metric_info in category_data["attributes"].items():
                if isinstance(metric_info, dict) and "change" in metric_info:
                    # 随机选择3个类型
                    selected_types = random.sample(change_types, 3)
                    metric_info["change"]["attributes"] = selected_types
                    print(f"已修改 {category_data['category']} -> {metric_name}: {selected_types}")


def main():
    """
    主函数：读取、修改并保存metric_set.json文件
    """
    # 文件路径
    input_file = "/root/LLaMA-Factory/ts_new/config/metric_set.json"
    output_file = "/root/LLaMA-Factory/ts_new/config/metric_set_modified.json"
    
    # 检查输入文件是否存在
    if not os.path.exists(input_file):
        print(f"错误：找不到文件 {input_file}")
        return
    
    try:
        # 读取原始JSON文件
        print("正在读取metric_set.json文件...")
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 获取所有可用的change类型
        change_types = get_all_change_types()
        print(f"找到 {len(change_types)} 种可用的change类型")
        
        # 设置随机种子以确保结果可重现（可选）
        random.seed(42)
        
        # 修改change attributes
        print("正在修改change attributes...")
        modify_change_attributes(data, change_types)
        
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
