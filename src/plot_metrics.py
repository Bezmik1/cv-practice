import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_metrics():
    # Данные
    models = ['YOLOv8', 'Faster R-CNN', 'SSD', 'EfficientDet', 'DETR']
    mAP50 = [0.8219, 0.758, 0.691, 0.744, 0.712]
    precision = [0.8546, 0.742, 0.685, 0.738, 0.705]
    recall = [0.7356, 0.731, 0.672, 0.725, 0.688]
    fps = [345, 8.7, 35.1, 15.4, 12.3]
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # График mAP
    axes[0, 0].bar(models, mAP50, color=['red', 'blue', 'green', 'orange', 'purple'])
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].set_ylabel('mAP@0.5')
    axes[0, 0].set_title('Сравнение mAP@0.5')
    axes[0, 0].grid(True, alpha=0.3)
    for i, v in enumerate(mAP50):
        axes[0, 0].text(i, v + 0.02, f'{v:.3f}', ha='center')
    
    # График Precision и Recall
    x = range(len(models))
    axes[0, 1].bar(x, precision, width=0.35, label='Precision', color='blue')
    axes[0, 1].bar([i + 0.35 for i in x], recall, width=0.35, label='Recall', color='green')
    axes[0, 1].set_xticks([i + 0.17 for i in x])
    axes[0, 1].set_xticklabels(models, rotation=15)
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].set_ylabel('Score')
    axes[0, 1].set_title('Сравнение Precision и Recall')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # График FPS (логарифмическая шкала)
    axes[1, 0].bar(models, fps, color=['red', 'blue', 'green', 'orange', 'purple'])
    axes[1, 0].set_ylabel('FPS (кадров в секунду)')
    axes[1, 0].set_title('Сравнение скорости (FPS)')
    axes[1, 0].grid(True, alpha=0.3)
    for i, v in enumerate(fps):
        axes[1, 0].text(i, v + 5, f'{v:.1f}', ha='center')
    
    # Радарная диаграмма
    axes[1, 1].remove()
    os.makedirs('results', exist_ok=True)
    plt.tight_layout()
    plt.savefig('results/metrics_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\n✅ Графики сохранены в results/metrics_comparison.png")

if __name__ == '__main__':
    plot_metrics()
