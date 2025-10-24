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
from scipy.spatial.distance import euclidean
from scipy.optimize import linear_sum_assignment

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

def dtw_distance(ts1, ts2):
    """
    Calculate DTW distance between two time series
    """
    n, m = len(ts1), len(ts2)
    dtw_matrix = np.full((n + 1, m + 1), np.inf)
    dtw_matrix[0, 0] = 0
    
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(ts1[i-1] - ts2[j-1])
            dtw_matrix[i, j] = cost + min(
                dtw_matrix[i-1, j],      # insertion
                dtw_matrix[i, j-1],      # deletion
                dtw_matrix[i-1, j-1]     # match
            )
    
    return dtw_matrix[n, m]

def calculate_all_dtw_distances(samples, max_pairs=1000):
    """
    Calculate DTW distances between all sample pairs
    Limit max pairs for computational efficiency
    """
    n_samples = len(samples)
    distances = []
    
    # Randomly select sample pairs for computation
    if n_samples * (n_samples - 1) // 2 > max_pairs:
        print(f"Too many samples, randomly selecting {max_pairs} pairs for DTW distance calculation")
        pairs = []
        while len(pairs) < max_pairs:
            i, j = random.sample(range(n_samples), 2)
            if i != j and (i, j) not in pairs and (j, i) not in pairs:
                pairs.append((i, j))
    else:
        pairs = [(i, j) for i in range(n_samples) for j in range(i+1, n_samples)]
    
    print(f"Calculating DTW distances for {len(pairs)} sample pairs...")
    for i, j in tqdm(pairs):
        try:
            dist = dtw_distance(samples[i], samples[j])
            distances.append(dist)
        except Exception as e:
            print(f"Error calculating DTW distance for samples {i} and {j}: {e}")
            continue
    
    return distances

sample_num = 100
samples = []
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
    except Exception as e:
        print(e)
        continue

print(f"Successfully generated {len(samples)} time series samples")

# Calculate DTW distances
dtw_distances = calculate_all_dtw_distances(samples, max_pairs=2000)

if len(dtw_distances) > 0:
    # Convert to numpy array for analysis
    dtw_distances = np.array(dtw_distances)
    
    # Print statistical information
    print(f"\nDTW Distance Statistics:")
    print(f"Number of sample pairs: {len(dtw_distances)}")
    print(f"Mean distance: {np.mean(dtw_distances):.4f}")
    print(f"Standard deviation: {np.std(dtw_distances):.4f}")
    print(f"Min distance: {np.min(dtw_distances):.4f}")
    print(f"Max distance: {np.max(dtw_distances):.4f}")
    print(f"Median distance: {np.median(dtw_distances):.4f}")
    
    # Plot DTW distance density distribution
    fig_size = (6, 4)
    fig, ax = plt.subplots(figsize=fig_size)
    ax.hist(dtw_distances, bins=50, alpha=0.7, color='#2E86AB', density=True, edgecolor='black', linewidth=0.5)
    ax.set_title('DTW Distance Density Distribution', fontsize=FONT_CONFIG['title'], fontweight='bold')
    ax.set_xlabel('DTW Distance', fontsize=FONT_CONFIG['axis_label'], fontweight='bold')
    ax.set_ylabel('Density', fontsize=FONT_CONFIG['axis_label'], fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('dtw_distance_density.pdf', dpi=1000, bbox_inches='tight')
    plt.close()
    
    # Plot DTW distance cumulative distribution function
    fig_size = (6, 4)
    fig, ax = plt.subplots(figsize=fig_size)
    sorted_distances = np.sort(dtw_distances)
    cumulative_prob = np.arange(1, len(sorted_distances) + 1) / len(sorted_distances)
    ax.plot(sorted_distances, cumulative_prob, linewidth=2, color='#A23B72')
    ax.set_title('DTW Distance Cumulative Distribution Function', fontsize=FONT_CONFIG['title'], fontweight='bold')
    ax.set_xlabel('DTW Distance', fontsize=FONT_CONFIG['axis_label'], fontweight='bold')
    ax.set_ylabel('Cumulative Probability', fontsize=FONT_CONFIG['axis_label'], fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('dtw_distance_cdf.pdf', dpi=1000, bbox_inches='tight')
    plt.close()
else:
    print("No DTW distances were successfully calculated, please check the data generation process")