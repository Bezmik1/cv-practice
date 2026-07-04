from ultralytics import YOLO
import torch
import os

def train_yolo_gpu():
    # Проверяем GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Используется устройство: {device}")
    
    if device == 'cuda':
        print(f"Видеокарта: {torch.cuda.get_device_name(0)}")
        print(f"Видеопамять: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # Убеждаемся, что разметка есть в image_2
    os.system('cp data/training/labels/*.txt data/training/image_2/ 2>/dev/null || true')
    os.system('rm -f data/training/image_2.cache')
    
    os.makedirs('results/yolo', exist_ok=True)
    
    print("Загрузка YOLOv8...")
    model = YOLO('yolov8s.pt')
    
    print("Начинаем обучение на полном KITTI (7481 изображений)...")
    results = model.train(
        data='kitti.yaml',
        epochs=20,
        batch=16,          # Для RTX 4060 с 8GB памяти
        imgsz=416,
        device=0,          # 0 = первая видеокарта
        project='results/yolo',
        name='kitti_train_full',
        exist_ok=True,
        pretrained=True,
        optimizer='AdamW',
        lr0=0.001,
        patience=10,
        seed=42,
        workers=4,
        amp=True           # Автоматическое смешанное обучение (ускоряет)
    )
    
    print("✅ Обучение YOLOv8 завершено!")
    
    # Сохраняем метрики
    metrics = model.val()
    print("\n=== РЕЗУЛЬТАТЫ YOLOv8 ===")
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    
    # Сохраняем метрики в файл
    os.makedirs('results/yolo', exist_ok=True)
    with open('results/yolo/metrics.txt', 'w') as f:
        f.write(f"mAP@0.5: {metrics.box.map50:.4f}\n")
        f.write(f"mAP@0.5:0.95: {metrics.box.map:.4f}\n")
        f.write(f"Precision: {metrics.box.mp:.4f}\n")
        f.write(f"Recall: {metrics.box.mr:.4f}\n")
    
    return results

if __name__ == '__main__':
    train_yolo_gpu()
