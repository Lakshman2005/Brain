
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def draw_3d_box(ax, center, size, color='lightblue', label='', zorder=1):
    x, y = center
    w, h = size
    # Front face
    rect = patches.Rectangle((x - w/2, y - h/2), w, h, linewidth=1, edgecolor='black', facecolor=color, zorder=zorder)
    ax.add_patch(rect)
    # Top face
    poly_top = patches.Polygon([(x - w/2, y + h/2), (x - w/2 + 0.5, y + h/2 + 0.5), (x + w/2 + 0.5, y + h/2 + 0.5), (x + w/2, y + h/2)], closed=True, linewidth=1, edgecolor='black', facecolor=color, alpha=0.8, zorder=zorder-1)
    ax.add_patch(poly_top)
    # Side face
    poly_side = patches.Polygon([(x + w/2, y - h/2), (x + w/2 + 0.5, y - h/2 + 0.5), (x + w/2 + 0.5, y + h/2 + 0.5), (x + w/2, y + h/2)], closed=True, linewidth=1, edgecolor='black', facecolor=color, alpha=0.6, zorder=zorder-1)
    ax.add_patch(poly_side)
    
    if label:
        ax.text(x, y, label, ha='center', va='center', fontsize=9, fontweight='bold', zorder=zorder+1)

def generate_architecture():
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 8)
    ax.axis('off')
    
    # 1. Input
    draw_3d_box(ax, (2, 4), (2, 2), color='#e0e0e0', label="Input MRI\n(121x145x121)")
    
    # Arrow 1
    ax.arrow(3.5, 4, 1, 0, head_width=0.2, head_length=0.3, fc='k', ec='k')
    
    # 2. Preprocessing
    draw_3d_box(ax, (6, 4), (2.5, 2), color='#ffcc99', label="Preprocessing\n(HD-BET + Norm)")
    
    # Arrow 2
    ax.arrow(7.5, 4, 1, 0, head_width=0.2, head_length=0.3, fc='k', ec='k')
    
    # 3. ResNet Backbone (Represented as stacks)
    # Stage 1
    draw_3d_box(ax, (10, 4), (1.5, 3), color='#99ccff', label="Conv1\n(7x7x7)", zorder=2)
    draw_3d_box(ax, (10.5, 4), (1.5, 2.5), color='#99ccff', label="", zorder=3) # Layer visual effect
    
    # Stage 2-4
    draw_3d_box(ax, (12.5, 4), (1.2, 2.5), color='#66b3ff', label="ResBlocks\n(x4 Stages)")
    draw_3d_box(ax, (13.0, 4), (1.2, 2.0), color='#3399ff', label="")
    draw_3d_box(ax, (13.5, 4), (1.2, 1.5), color='#0080ff', label="")
    
    # SE label annotation
    ax.text(12.5, 1.5, "With SE Attention", ha='center', fontsize=8, color='darkblue', style='italic')

    # Arrow 3
    ax.arrow(14.5, 4, 1, 0, head_width=0.2, head_length=0.3, fc='k', ec='k')

    # 4. Global Average Pooling & FC
    draw_3d_box(ax, (16.5, 4), (1, 4), color='#ff9999', label="GAP + FC")
    
    # Arrow 4
    ax.arrow(17.5, 4, 1, 0, head_width=0.2, head_length=0.3, fc='k', ec='k')
    
    # 5. Output
    draw_3d_box(ax, (19.5, 4), (1, 1), color='#99ff99', label="Age\n(Years)")
    
    plt.title("System Architecture for Brain Age Estimation", fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('system_architecture.png', dpi=300, bbox_inches='tight')
    print("Generated system_architecture.png")

if __name__ == "__main__":
    generate_architecture()
