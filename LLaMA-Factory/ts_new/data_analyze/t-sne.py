import sys
sys.path.append("./")
from ts_generator import (
    generate_controlled_attributes,
    generate_time_series,
    attribute_to_text,
)
from encoding_utils import timeseries_encoding
from attribute_utils import metric_to_controlled_attributes

import random
import json
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from tqdm import tqdm

# Font size configuration
FONT_CONFIG = {
    'title': 12,
    'axis_label': 10,
    'tick_label': 7,
    'legend': 7,
    'value_label': 7,
    'difference_annotation': 7
}

# Set font for better display
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

sample_num = 10000
samples = []
local_flags = []  # 存储每个样本的local信息
for i in tqdm(range(sample_num)):
    try:
        current_seq_len = 200
        metric_config = json.load(open("config/metric_set.json", "rt"))
        sample = random.choice(list(metric_config))
        category = sample["category"]
        metric = random.choice(sample["metrics"])

        position_start = []
        while len(position_start) < 3:
            num = random.randint(1, int(current_seq_len * 0.85))
            if all(
                [abs(num - existing) > current_seq_len / 8 for existing in position_start]
            ):
                position_start.append(num)

        # Choose a metric and generate
        attribute_set = metric_to_controlled_attributes(metric)
        attribute_set["change"]["position_start"] = position_start
        attribute_pool = generate_controlled_attributes(attribute_set)
        timeseries, attribute_pool = generate_time_series(attribute_pool, current_seq_len)
        scaled_timeseries, cur_ts_prompt, feature = timeseries_encoding(
                timeseries, "z-score"
            )
        samples.append(np.array(scaled_timeseries))
        
        # 检查local是否为空
        has_local = 'local' in attribute_pool and attribute_pool['local'] is not None and len(attribute_pool['local']) > 0
        local_flags.append(has_local)
    except Exception as e:
        print(e)
        continue

# 使用t-SNE进行降维
tsne = TSNE(n_components=2, random_state=42, perplexity=5)
X_tsne = tsne.fit_transform(np.array(samples))

fig_size = (6, 4)
fig, ax = plt.subplots(figsize=fig_size)

# 分离有local和无local的数据点
has_local_indices = [i for i, flag in enumerate(local_flags) if flag]
no_local_indices = [i for i, flag in enumerate(local_flags) if not flag]

# 绘制有local的数据点（圆形）
if has_local_indices:
    ax.scatter(X_tsne[has_local_indices, 0], X_tsne[has_local_indices, 1], 
               c='#2E86AB', s=5, marker='o', label='With Anomalies', alpha=0.8)

# 绘制无local的数据点（三角形）
if no_local_indices:
    ax.scatter(X_tsne[no_local_indices, 0], X_tsne[no_local_indices, 1], 
               c='#A23B72', s=5, marker='^', label='Without Anomalies', alpha=0.8)

# for i, (x, y) in enumerate(X_tsne):
#     ax.text(x+0.02, y+0.02, f'TS{i}', fontsize=9)  # 标记每条时序
ax.set_title("t-SNE Visualization of Time Series Diversity", fontsize=FONT_CONFIG['title'], fontweight='bold')
ax.set_xlabel("t-SNE Dim 1", fontsize=FONT_CONFIG['axis_label'], fontweight='bold')
ax.set_ylabel("t-SNE Dim 2", fontsize=FONT_CONFIG['axis_label'], fontweight='bold')
ax.legend(fontsize=FONT_CONFIG['legend'])
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("t-sne.pdf", dpi=1000, bbox_inches="tight")
plt.close()
