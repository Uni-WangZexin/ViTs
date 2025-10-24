import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patches as mpatches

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

dynamic = {
  "average": {
    "f1": 0.7589926565157864,
    "precision": 0.9590563564875492,
    "recall": 0.627990800178504,
    "tp": 18294,
    "fp": 781,
    "fn": 10837
  },
  "category_wise": {
    "spike": {
      "f1": 0.8648324254454807,
      "precision": 0.962297102938155,
      "recall": 0.7852951039570758,
      "tp": 9367,
      "fp": 367,
      "fn": 2561,
      "count": 498
    },
    "trend": {
      "f1": 0.326524046967991,
      "precision": 0.9593572778827977,
      "recall": 0.19674355495251017,
      "tp": 1015,
      "fp": 43,
      "fn": 4144,
      "count": 89
    },
    "frequency": {
      "f1": 0.6063947078280044,
      "precision": 0.9806418746816098,
      "recall": 0.43889648882808935,
      "tp": 1925,
      "fp": 38,
      "fn": 2461,
      "count": 79
    },
    "level shift": {
      "f1": 0.9005886200130804,
      "precision": 0.9470426409903714,
      "recall": 0.8584788029925187,
      "tp": 4131,
      "fp": 231,
      "fn": 681,
      "count": 245
    },
    "mixed": {
      "f1": 0.6946229286438959,
      "precision": 0.9096545615589017,
      "recall": 0.561816192560175,
      "tp": 1027,
      "fp": 102,
      "fn": 801,
      "count": 28
    },
  }
}

fixed ={
  "average": {
    "f1": 0.7596829730445589,
    "precision": 0.9344862155388471,
    "recall": 0.6399711647385946,
    "tp": 18643,
    "fp": 1307,
    "fn": 10488
  },
  "category_wise": {
    "spike": {
      "f1": 0.8737274513305947,
      "precision": 0.9346580053496369,
      "recall": 0.8202548625083836,
      "tp": 9784,
      "fp": 684,
      "fn": 2144,
      "count": 498
    },
    "trend": {
      "f1": 0.2649359294391746,
      "precision": 0.9364705882352942,
      "recall": 0.15429346772630353,
      "tp": 796,
      "fp": 54,
      "fn": 4363,
      "count": 89
    },
    "frequency": {
      "f1": 0.63498270416604,
      "precision": 0.932832523199293,
      "recall": 0.48130414956680345,
      "tp": 2111,
      "fp": 152,
      "fn": 2275,
      "count": 79
    },
    "level shift": {
      "f1": 0.9081478279662848,
      "precision": 0.9459702836560108,
      "recall": 0.8732335827098919,
      "tp": 4202,
      "fp": 240,
      "fn": 610,
      "count": 245
    },
    "mixed": {
      "f1": 0.6469968387776607,
      "precision": 0.9038272816486752,
      "recall": 0.5038293216630197,
      "tp": 921,
      "fp": 98,
      "fn": 907,
      "count": 28
    },
  }
}

fig_size = (6, 3)

# Extract data
categories = ['spike', 'trend', 'frequency', 'level shift', 'mixed', 'average']
category_labels = ['Spike', 'Trend', 'Frequency', 'Level Shift', 'Mixed', 'Average']

# Extract metrics
f1_dynamic = [dynamic['category_wise'][cat]['f1'] for cat in categories[:-1]] + [dynamic['average']['f1']]
f1_fixed = [fixed['category_wise'][cat]['f1'] for cat in categories[:-1]] + [fixed['average']['f1']]
precision_dynamic = [dynamic['category_wise'][cat]['precision'] for cat in categories[:-1]] + [dynamic['average']['precision']]
precision_fixed = [fixed['category_wise'][cat]['precision'] for cat in categories[:-1]] + [fixed['average']['precision']]
recall_dynamic = [dynamic['category_wise'][cat]['recall'] for cat in categories[:-1]] + [dynamic['average']['recall']]
recall_fixed = [fixed['category_wise'][cat]['recall'] for cat in categories[:-1]] + [fixed['average']['recall']]

# Set bar parameters with spacing
x = np.arange(len(category_labels)) * 2  # Add spacing between categories
width = 0.6

# Function to add value labels
def add_value_labels(ax, bars):
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom', fontsize=FONT_CONFIG['value_label'], fontweight='bold')

# Function to add performance difference annotations
def add_difference_annotations(ax, dyn_vals, fix_vals, x_positions):
    for i, (dyn_val, fix_val) in enumerate(zip(dyn_vals, fix_vals)):
        diff = fix_val - dyn_val
        # Always show difference annotations for better visibility
        color = 'green' if diff > 0 else 'red' if diff < 0 else 'black'
        ax.annotate(f'{diff:+.3f}', xy=(x_positions[i], max(dyn_val, fix_val) + 0.05), 
                   ha='center', va='bottom', color=color, fontweight='bold', fontsize=FONT_CONFIG['difference_annotation'])

# Chart 1: Precision
fig1, ax1 = plt.subplots(figsize=fig_size)
bars1 = ax1.bar(x - width/2, precision_dynamic, width, label='Dynamic Length', color='#2E86AB', alpha=0.8)
bars2 = ax1.bar(x + width/2, precision_fixed, width, label='Fixed Length', color='#A23B72', alpha=0.8)

ax1.set_xlabel('Anomaly Types', fontsize=FONT_CONFIG['axis_label'], fontweight='bold')
ax1.set_ylabel('Precision', fontsize=FONT_CONFIG['axis_label'], fontweight='bold')
ax1.set_title('Precision Comparison', fontsize=FONT_CONFIG['title'], fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(category_labels, fontsize=FONT_CONFIG['tick_label'])
ax1.legend(fontsize=FONT_CONFIG['legend'])
ax1.grid(True, alpha=0.3, axis='y')
ax1.set_ylim(0.5, 1.0)

add_value_labels(ax1, bars1)
add_value_labels(ax1, bars2)
add_difference_annotations(ax1, precision_dynamic, precision_fixed, x)

plt.tight_layout()
plt.savefig('precision_comparison.pdf', dpi=300, bbox_inches='tight')
plt.close()
print("Precision comparison chart saved as 'precision_comparison.png'")

# Chart 2: Recall
fig2, ax2 = plt.subplots(figsize=fig_size)
bars3 = ax2.bar(x - width/2, recall_dynamic, width, label='Dynamic Length', color='#2E86AB', alpha=0.8)
bars4 = ax2.bar(x + width/2, recall_fixed, width, label='Fixed Length', color='#A23B72', alpha=0.8)

ax2.set_xlabel('Anomaly Types', fontsize=FONT_CONFIG['axis_label'], fontweight='bold')
ax2.set_ylabel('Recall', fontsize=FONT_CONFIG['axis_label'], fontweight='bold')
ax2.set_title('Recall Comparison', fontsize=FONT_CONFIG['title'], fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(category_labels, fontsize=FONT_CONFIG['tick_label'])
ax2.legend(fontsize=FONT_CONFIG['legend'])
ax2.grid(True, alpha=0.3, axis='y')
ax2.set_ylim(0.5, 1.0)

add_value_labels(ax2, bars3)
add_value_labels(ax2, bars4)
add_difference_annotations(ax2, recall_dynamic, recall_fixed, x)

plt.tight_layout()
plt.savefig('recall_comparison.pdf', dpi=300, bbox_inches='tight')
plt.close()
print("Recall comparison chart saved as 'recall_comparison.png'")

# Chart 3: F1 Score
fig3, ax3 = plt.subplots(figsize=fig_size)
bars5 = ax3.bar(x - width/2, f1_dynamic, width, label='Dynamic Length', color='#2E86AB', alpha=0.8)
bars6 = ax3.bar(x + width/2, f1_fixed, width, label='Fixed Length', color='#A23B72', alpha=0.8)

ax3.set_xlabel('Anomaly Types', fontsize=FONT_CONFIG['axis_label'], fontweight='bold')
ax3.set_ylabel('F1 Score', fontsize=FONT_CONFIG['axis_label'], fontweight='bold')
ax3.set_title('F1 Score Comparison', fontsize=FONT_CONFIG['title'], fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(category_labels, fontsize=FONT_CONFIG['tick_label'])
ax3.legend(fontsize=FONT_CONFIG['legend'])
ax3.grid(True, alpha=0.3, axis='y')
ax3.set_ylim(0.2, 1.0)

add_value_labels(ax3, bars5)
add_value_labels(ax3, bars6)
add_difference_annotations(ax3, f1_dynamic, f1_fixed, x)

plt.tight_layout()
plt.savefig('f1_score_comparison.pdf', dpi=1000, bbox_inches='tight')
plt.close()
print("F1 Score comparison chart saved as 'f1_score_comparison.png'")

# Print detailed comparison results
print("=" * 80)
print("Fixed Length vs Dynamic Length Performance Comparison")
print("=" * 80)
print(f"{'Anomaly Type':<15} {'Dynamic F1':<12} {'Fixed F1':<12} {'Difference':<12} {'Improvement':<12}")
print("-" * 80)

for i, cat in enumerate(categories):
    dyn_f1 = f1_dynamic[i]
    fix_f1 = f1_fixed[i]
    diff = fix_f1 - dyn_f1
    improvement = "Fixed ↑" if diff > 0 else "Dynamic ↑" if diff < 0 else "Equal"
    print(f"{category_labels[i]:<15} {dyn_f1:<12.4f} {fix_f1:<12.4f} {diff:<+12.4f} {improvement:<12}")

print("-" * 80)
overall_diff = fixed['average']['f1'] - dynamic['average']['f1']
overall_improvement = "Fixed ↑" if overall_diff > 0 else "Dynamic ↑" if overall_diff < 0 else "Equal"
print(f"{'Overall F1':<15} {dynamic['average']['f1']:<12.4f} {fixed['average']['f1']:<12.4f} {overall_diff:<+12.4f} {overall_improvement:<12}")
print("=" * 80)