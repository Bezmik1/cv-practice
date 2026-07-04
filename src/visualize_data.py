import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
import random
from matplotlib.patches import Rectangle

def visualize_dataset():
    # Пути к данным
    image_dir = 'data/training/image_2/'
    label_dir = 'data/training/labels/'
    
    # Классы KITTI
    class_names = ['Car', 'Van', 'Truck', 'Pedestrian', 'Person_sitting', 'Cyclist', 'Tram', 'Misc']
    class_colors = ['red', 'blue', 'green', 'yellow', 'orange', 'purple', 'pink', 'brown']
    
    # Проверяем, что папки существуют
    if not os.path.exists(image_dir):
        print(f"❌ Папка {image_dir} не найдена!")
        return
    
    # Получаем список изображений
    images = [f for f in os.listdir(image_dir) if f.endswith('.png')]
    
    if len(images) == 0:
        print("❌ Нет изображений в папке!")
        return
    
    print(f"✅ Найдено {len(images)} изображений")
    
    # Выбираем случайные изображения для визуализации
    num_samples = min(8, len(images))
    sample_images = random.sample(images, num_samples)
    
    # Создаем сетку для отображения
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    
    for idx, img_name in enumerate(sample_images):
        # Загружаем изображение
        img_path = os.path.join(image_dir, img_name)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        
        # Загружаем разметку
        label_path = os.path.join(label_dir, img_name.replace('.png', '.txt'))
        
        boxes = []
        labels = []
        
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls = int(parts[0])
                        x_c = float(parts[1]) * w
                        y_c = float(parts[2]) * h
                        box_w = float(parts[3]) * w
                        box_h = float(parts[4]) * h
                        
                        x1 = int(x_c - box_w/2)
                        y1 = int(y_c - box_h/2)
                        x2 = int(x_c + box_w/2)
                        y2 = int(y_c + box_h/2)
                        
                        boxes.append([x1, y1, x2, y2])
                        labels.append(cls)
        
        # Рисуем рамки на изображении
        for box, cls in zip(boxes, labels):
            x1, y1, x2, y2 = box
            color = class_colors[cls % len(class_colors)]
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image, class_names[cls], (x1, y1-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Отображаем
        axes[idx].imshow(image)
        axes[idx].axis('off')
        axes[idx].set_title(f'{img_name[:10]}... ({len(boxes)} объектов)', fontsize=10)
    
    # Скрываем пустые подграфики
    for idx in range(len(sample_images), 8):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    # Сохраняем
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/data_visualization.png', dpi=150, bbox_inches='tight')
    print("✅ Визуализация сохранена в results/data_visualization.png")
    
    # Показываем статистику
    print("\n📊 СТАТИСТИКА ПО КЛАССАМ:")
    print("-" * 40)
    
    # Подсчитываем объекты по классам
    class_counts = {i: 0 for i in range(8)}
    
    for img_name in images[:100]:  # Берем первые 100 для быстроты
        label_path = os.path.join(label_dir, img_name.replace('.png', '.txt'))
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls = int(parts[0])
                        if cls in class_counts:
                            class_counts[cls] += 1
    
    for cls_id, count in class_counts.items():
        print(f"  {class_names[cls_id]:<15}: {count}")
    
    plt.show()

if __name__ == '__main__':
    visualize_dataset()
