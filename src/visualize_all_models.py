import torch
import torchvision
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    ssd300_vgg16,
    efficientdet_d0,
    detr_resnet50
)
from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
import numpy as np
import os
from src.dataset import get_dataloaders

def visualize_predictions():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Загружаем все модели
    print("Загрузка моделей...")
    
    # YOLOv8
    yolo = YOLO('results/yolo/kitti_train/weights/best.pt')
    
    # Faster R-CNN
    faster = fasterrcnn_resnet50_fpn(pretrained=False)
    in_features = faster.roi_heads.box_predictor.cls_score.in_features
    faster.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(in_features, 9)
    faster.load_state_dict(torch.load('results/faster_rcnn/best_model.pth'))
    faster.to(device)
    faster.eval()
    
    # SSD
    ssd = ssd300_vgg16(pretrained=False)
    ssd.load_state_dict(torch.load('results/ssd/best_model.pth'))
    ssd.to(device)
    ssd.eval()
    
    # EfficientDet
    efficient = efficientdet_d0(pretrained=False)
    efficient.load_state_dict(torch.load('results/efficientdet/best_model.pth'))
    efficient.to(device)
    efficient.eval()
    
    # DETR
    detr = detr_resnet50(pretrained=False)
    detr.num_classes = 9
    in_features = detr.class_embed.in_features
    detr.class_embed = torch.nn.Linear(in_features, 9)
    detr.load_state_dict(torch.load('results/detr/best_model.pth'))
    detr.to(device)
    detr.eval()
    
    models = {
        'YOLOv8': yolo,
        'Faster R-CNN': faster,
        'SSD': ssd,
        'EfficientDet': efficient,
        'DETR': detr
    }
    
    # Берем тестовые изображения
    _, val_loader = get_dataloaders(batch_size=5, img_size=416)
    images, targets = next(iter(val_loader))
    
    class_names = ['Car', 'Van', 'Truck', 'Pedestrian', 'Person_sitting', 'Cyclist', 'Tram', 'Misc']
    
    for img_idx, (image, target) in enumerate(zip(images, targets)):
        image_np = image.cpu().numpy().transpose(1, 2, 0)
        image_np = np.clip(image_np * 0.225 + 0.45, 0, 1)
        
        fig, axes = plt.subplots(1, 6, figsize=(30, 5))
        axes[0].imshow(image_np)
        axes[0].set_title('Original')
        axes[0].axis('off')
        
        for idx, (name, model) in enumerate(models.items(), 1):
            with torch.no_grad():
                if name == 'YOLOv8':
                    # YOLO берет numpy
                    img_cv = (image_np * 255).astype(np.uint8)
                    results = model(img_cv)
                    # Визуализация YOLO
                    img_vis = image_np.copy()
                    for r in results:
                        if r.boxes is not None:
                            for box in r.boxes:
                                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                                conf = float(box.conf[0])
                                cls = int(box.cls[0])
                                cv2.rectangle(img_vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                                cv2.putText(img_vis, f"{class_names[cls]} {conf:.2f}", 
                                          (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
                else:
                    # Torchvision модели
                    img_tensor = image.unsqueeze(0).to(device)
                    outputs = model(img_tensor)
                    img_vis = image_np.copy()
                    for output in outputs:
                        boxes = output['boxes'].cpu().numpy()
                        scores = output['scores'].cpu().numpy()
                        labels = output['labels'].cpu().numpy()
                        for box, score, label in zip(boxes, scores, labels):
                            if score > 0.5:
                                x1, y1, x2, y2 = box.astype(int)
                                cv2.rectangle(img_vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                                cv2.putText(img_vis, f"{class_names[label-1]} {score:.2f}", 
                                          (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
            
            axes[idx].imshow(img_vis)
            axes[idx].set_title(name)
            axes[idx].axis('off')
        
        os.makedirs('results/visualizations', exist_ok=True)
        plt.savefig(f'results/visualizations/comparison_{img_idx}.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    print("✅ Визуализации сохранены в results/visualizations/")

if __name__ == '__main__':
    visualize_predictions()
