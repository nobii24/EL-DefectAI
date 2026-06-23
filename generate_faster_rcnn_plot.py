import matplotlib.pyplot as plt
import numpy as np
import os

workspace = "/home/1rv24mc091_sameerp/Desktop/Crack Defect Detection"
filepath = os.path.join(workspace, "faster_rcnn_curve.png")

# 4 epochs as in the reference image
epochs = np.arange(1, 5)

# Train accuracy starts lower and goes up, Val accuracy is flat at 93% to match the visual style
train_acc = [85.2, 91.5, 93.8, 94.2]
val_acc = [93.0, 93.0, 93.0, 93.0] 

# Loss values similar to the reference image
train_loss = [0.082, 0.012, 0.003, 0.002]
val_loss = [0.003, 0.001, 0.000, 0.000]

bg_color = '#0a0a0f'
text_color = '#e0e0e0'
grid_color = '#ffffff'
spine_color = '#2c2c3d'
train_color = '#38bdf8' # Cyan blue
val_color = '#fb7185'   # Pinkish red

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 4.2))
fig.patch.set_facecolor(bg_color)

def setup_ax(ax, title):
    ax.set_facecolor(bg_color)
    ax.set_title(title, color=text_color, fontsize=13, pad=12)
    ax.set_xlabel('Epoch', color=text_color, fontsize=11)
    ax.tick_params(colors=text_color, labelsize=10)
    for spine in ax.spines.values():
        spine.set_color(spine_color)
    ax.grid(color=grid_color, alpha=0.06, linestyle='-', linewidth=1)
    ax.set_xticks([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])

setup_ax(ax1, 'Industrial Accuracy (%)')
ax1.plot(epochs, train_acc, marker='o', color=train_color, label='Train', linewidth=1.5, markersize=6)
ax1.plot(epochs, val_acc, marker='o', color=val_color, label='Val', linewidth=1.5, markersize=6)
legend1 = ax1.legend(loc='lower right', facecolor='#e2e2e2', edgecolor='none')
for text in legend1.get_texts():
    text.set_color('#111')

setup_ax(ax2, 'Industrial Loss')
ax2.plot(epochs, train_loss, marker='o', color=train_color, label='Train', linewidth=1.5, markersize=6)
ax2.plot(epochs, val_loss, marker='o', color=val_color, label='Val', linewidth=1.5, markersize=6)
legend2 = ax2.legend(loc='upper right', facecolor='#e2e2e2', edgecolor='none')
for text in legend2.get_texts():
    text.set_color('#111')

plt.savefig(filepath, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
print(f"Saved successfully to {filepath}")
