import os
import cv2
import numpy as np
from tqdm import tqdm

def convert_kitti_to_yolo(kitti_file, output_file, img_width, img_height):
    """Конвертирует KITTI формат в YOLO формат"""
    if not os.path.exists(kitti_file):
        return
    
    with open(kitti_file, 'r') as f:
        lines = f.readlines()
    
    yolo_lines = []
    class_map = {
        'Car': 0, 'Van': 1, 'Truck': 2, 'Pedestrian': 3,
        'Person_sitting': 4, 'Cyclist': 5, 'Tram': 6, 'Misc': 7
    }
    
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 8:
            continue
        
        cls = parts[0]
        if cls not in class_map:
            continue
        
        # Пропускаем объекты с плохой видимостью
        if float(parts[1]) > 0.5:  # truncated
            continue
        if float(parts[2]) > 2:    # occluded
            continue
        
        x1 = float(parts[4])
        y1 = float(parts[5])
        x2 = float(parts[6])
        y2 = float(parts[7])
        
        # Проверяем валидность рамки
        if x1 >= x2 or y1 >= y2:
            continue
        
        # Нормализация для YOLO (x_center, y_center, width, height)
        x_center = ((x1 + x2) / 2) / img_width
        y_center = ((y1 + y2) / 2) / img_height
        width = (x2 - x1) / img_width
        height = (y2 - y1) / img_height
        
        # Ограничиваем значения
        x_center = max(0, min(1, x_center))
        y_center = max(0, min(1, y_center))
        width = max(0, min(1, width))
        height = max(0, min(1, height))
        
        if width > 0.01 and height > 0.01:
            yolo_lines.append(f"{class_map[cls]} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
    
    with open(output_file, 'w') as f:
        f.write('\n'.join(yolo_lines))

def convert_all_labels():
    image_dir = 'data/training/image_2/'
    label_dir = 'data/training/label_2/'
    output_dir = 'data/training/labels/'
    
    os.makedirs(output_dir, exist_ok=True)
    
    image_files = [f for f in os.listdir(image_dir) if f.endswith('.png')]
    
    print(f"Найдено {len(image_files)} изображений")
    
    for img_file in tqdm(image_files, desc="Конвертация"):
        img_path = os.path.join(image_dir, img_file)
        img = cv2.imread(img_path)
        
        if img is None:
            continue
            
        h, w = img.shape[:2]
        
        label_file = img_file.replace('.png', '.txt')
        kitti_path = os.path.join(label_dir, label_file)
        yolo_path = os.path.join(output_dir, label_file)
        
        if os.path.exists(kitti_path):
            convert_kitti_to_yolo(kitti_path, yolo_path, w, h)
    
    print("✅ Конвертация завершена!")

if __name__ == '__main__':
    convert_all_labels()