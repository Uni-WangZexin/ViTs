# Metric Set 修改工具使用说明

## 概述
这个工具用于修改 `metric_set.json` 文件中的 `change.attributes` 字段，从所有可用的类型中随机选择指定数量的类型来替换原有的 attributes。

## 文件说明

### 1. modify_metric_set.py
基础版本，固定选择3个类型，使用随机种子42。

### 2. modify_metric_set_advanced.py  
高级版本，支持自定义参数：
- 选择数量：要随机选择的类型数量
- 随机种子：用于确保结果可重现

## 使用方法

### 基础版本
```bash
python modify_metric_set.py
```

### 高级版本
```bash
# 使用默认参数（选择3个类型，随机种子42）
python modify_metric_set_advanced.py

# 选择5个类型，使用随机种子123
python modify_metric_set_advanced.py 5 123

# 选择2个类型，使用随机种子999
python modify_metric_set_advanced.py 2 999
```

## 可用的Change类型
工具会从以下20种类型中随机选择：
1. shake
2. upward spike
3. downward spike
4. continuous upward spike
5. continuous downward spike
6. upward convex
7. downward convex
8. sudden increase
9. sudden decrease
10. rapid rise followed by slow decline
11. slow rise followed by rapid decline
12. rapid decline followed by slow rise
13. slow decline followed by rapid rise
14. decrease after upward spike
15. increase after downward spike
16. increase after upward spike
17. decrease after downward spike
18. wide upward spike
19. wide downward spike
20. frequency

## 输出文件
- 原始文件：`/root/LLaMA-Factory/ts_new/config/metric_set.json`
- 修改后文件：`/root/LLaMA-Factory/ts_new/config/metric_set_modified.json`

## 注意事项
- 选择数量不能超过可用类型数量（20个）
- 使用相同的随机种子会产生相同的结果
- 修改会覆盖原有的 attributes 数组
- 建议在运行前备份原始文件
