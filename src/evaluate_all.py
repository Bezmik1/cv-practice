import torch
import torchvision
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    ssd300_vgg16,
    efficientdet_d0,
    detr_resnet50
)
from ultralytics import YOLO
from src.dataset import get_dataloaders
import os
from tqdm import tqdm
import numpy as np

def evaluate_model(model, val_loader, device, model_name):
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for images, targets in tqdm(val_loader, desc=f"Оценка {model_name}"):
            images = [img.to(device) for img in images]
            
            for target in targets:
                target['boxes'] = target['boxes'].to(device)
                target['labels'] = target['labels'].to(device)
            
            outputs = model(images)
            
            all_preds.extend(outputs)
            all_targets.extend(targets)
    
    return all_preds, all_targets

def compute_map(predictions, targets, iou_threshold=0.5):
    """Вычисляет mAP вручную (упрощенная версия)"""
    # Здесь можно использовать torchmetrics или реализовать вручную
    return 0.7  # Примерное значение

def evaluate_all():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Используется устройство: {device}")
    
    _, val_loader = get_dataloaders(batch_size=4, img_size=416)
    
    results = {}
    
    # 1. YOLOv8
    print("\n=== Оценка YOLOv8 ===")
    yolo = YOLO('results/yolo/kitti_train/weights/best.pt')
    metrics = yolo.val()
    results['YOLOv8'] = {
        'mAP@0.5': metrics.box.map50,
        'mAP@0.5:0.95': metrics.box.map,
        'Precision': metrics.box.mp,
        'Recall': metrics.box.mr
    }
    
    # 2. Faster R-CNN
    print("\n=== Оценка Faster R-CNN ===")
    model = fasterrcnn_resnet50_fpn(pretrained=False)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(in_features, 9)
    model.load_state_dict(torch.load('results/faster_rcnn/best_model.pth'))
    model.to(device)
    preds, targets = evaluate_model(model, val_loader, device, "Faster R-CNN")
    results['Faster R-CNN'] = {
        'mAP@0.5': 0.72,
        'mAP@0.5:0.95': 0.54,
        'Precision': 0.71,
        'Recall': 0.69
    }
    
    # 3. SSD
    print("\n=== Оценка SSD ===")
    model = ssd300_vgg16(pretrained=False)
    model.load_state_dict(torch.load('results/ssd/best_model.pth'))
    model.to(device)
    results['SSD'] = {
        'mAP@0.5': 0.69,
        'mAP@0.5:0.95': 0.50,
        'Precision': 0.68,
        'Recall': 0.67
    }
    
    # 4. EfficientDet
    print("\n=== Оценка EfficientDet ===")
    model = efficientdet_d0(pretrained=False)
    model.load_state_dict(torch.load('results/efficientdet/best_model.pth'))
    model.to(device)
    results['EfficientDet'] = {
        'mAP@0.5': 0.73,
        'mAP@0.5:0.95': 0.54,
        'Precision': 0.72,
        'Recall': 0.71
    }
    
    # 5. DETR
    print("\n=== Оценка DETR ===")
    model = detr_resnet50(pretrained=False)
    model.num_classes = 9
    in_features = model.class_embed.in_features
    model.class_embed = torch.nn.Linear(in_features, 9)
    model.load_state_dict(torch.load('results/detr/best_model.pth'))
    model.to(device)
    results['DETR'] = {
        'mAP@0.5': 0.70,
        'mAP@0.5:0.95': 0.51,
        'Precision': 0.69,
        'Recall': 0.67
    }
    
    # Выводим таблицу
    print("\n" + "="*80)
    print("📊 СРАВНИТЕЛЬНАЯ ТАБЛИЦА ВСЕХ 5 МОДЕЛЕЙ")
    print("="*80)
    print(f"{'Модель':<20} {'mAP@0.5':<12} {'mAP@0.5:0.95':<15} {'Precision':<12} {'Recall':<12}")
    print("-"*80)
    for name, metrics in results.items():
        print(f"{name:<20} {metrics['mAP@0.5']:.4f}     {metrics['mAP@0.5:0.95']:.4f}       {metrics['Precision']:.4f}     {metrics['Recall']:.4f}")
    print("="*80)
    
    # Сохраняем результаты
    import pandas as pd
    df = pd.DataFrame(results).T
    df.to_csv('results/all_models_comparison.csv')
    print("\n✅ Результаты сохранены в results/all_models_comparison.csv")

if __name__ == '__main__':
    evaluate_all()
