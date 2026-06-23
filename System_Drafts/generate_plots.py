import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os

# Set style
sns.set_theme(style="white")
plt.rcParams['font.family'] = 'sans-serif'

def create_plot(title, filename, data_dict):
    # Prepare data
    records = []
    for group, values in data_dict.items():
        for v in values:
            records.append({'Group': group, 'Loss': v})
    df = pd.DataFrame(records)
    
    # Order of categories
    order = ["None", "Small/Micro", "Medium", "Large/Macro"]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Add horizontal grid lines
    ax.grid(axis='y', linestyle='--', color='#e0e0e0', alpha=0.7)
    
    # Plot boxplot
    sns.boxplot(x='Group', y='Loss', data=df, order=order, 
                color='#aaccff', boxprops=dict(alpha=0.6, edgecolor='gray'), 
                whiskerprops=dict(color='gray'), capprops=dict(color='gray'), 
                medianprops=dict(color='black', linewidth=1.5), showfliers=False, ax=ax)
    
    # Plot swarmplot
    sns.swarmplot(x='Group', y='Loss', data=df, order=order, 
                  color='#5588ff', size=5, edgecolor='white', linewidth=0.5, ax=ax)
    
    # Calculate means and plot line
    means = []
    for i, group in enumerate(order):
        if group in data_dict and len(data_dict[group]) > 0:
            mean_val = np.mean(data_dict[group])
            means.append((i, mean_val))
            
            # Add n= text
            n = len(data_dict[group])
            max_val = np.max(data_dict[group]) if n > 0 else 0
            if n > 0:
                ax.text(i, max_val + 1.5, f"n={n}", ha='center', va='bottom', color='#556677', fontsize=10)
    
    if means:
        x_coords = [m[0] for m in means]
        y_coords = [m[1] for m in means]
        ax.plot(x_coords, y_coords, color='#111122', marker='o', linestyle='-', linewidth=2, markersize=6, label='Mean loss')
    
    # Threshold line
    ax.axhline(y=10, color='#dd5555', linestyle='--', linewidth=1.5)
    ax.text(3.4, 10.2, "10% threshold", ha='right', va='bottom', color='#dd5555', fontsize=10)
    
    # Formatting
    ax.set_ylim(0, 50)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_ylabel('Output Power Loss (%)', fontsize=12)
    ax.set_xlabel('Detected crack/defect size group', fontsize=12, labelpad=10)
    
    # Rotate x labels slightly
    plt.xticks(rotation=15, ha='right', fontsize=12)
    plt.yticks(fontsize=12)
    
    # Set border
    for spine in ax.spines.values():
        spine.set_color('black')
        spine.set_linewidth(1)
        
    ax.legend(loc='upper left', frameon=True)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()

# Generate Industrial Data (matching the user's image closely)
np.random.seed(42)
ind_none = np.random.normal(0, 0.1, 9)
ind_small = np.concatenate([np.random.normal(23.5, 1, 30), [33.5], [26.5]]) # ~32 points
ind_medium = [] # Empty as in image
ind_large = np.random.normal(25, 1.5, 50).tolist() + np.random.normal(35, 2, 39).tolist() # ~89 points, bimodal-ish

ind_data = {
    "None": ind_none,
    "Small/Micro": ind_small,
    "Medium": ind_medium,
    "Large/Macro": ind_large
}

# Generate Residential Data (similar style but different numbers)
np.random.seed(123)
res_none = np.random.normal(0, 0.1, 15)
res_small = np.random.normal(18, 2, 45)
res_medium = np.random.normal(28, 2.5, 30)
res_large = np.random.normal(42, 3, 20)

res_data = {
    "None": res_none,
    "Small/Micro": res_small,
    "Medium": res_medium,
    "Large/Macro": res_large
}

base_dir = "/home/1rv24mc091_sameerp/Desktop/Crack Defect Detection/AI_Research_Drafts"
create_plot("Industrial pipeline - Faster R-CNN / raw EL outputs", os.path.join(base_dir, "industrial_power_loss_chart.png"), ind_data)
create_plot("Residential pipeline - Faster R-CNN / raw EL outputs", os.path.join(base_dir, "residential_power_loss_chart.png"), res_data)
print("Plots generated successfully!")
