import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn, ssd300_vgg16
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
import numpy as np
from src.dataset import get_dataloaders

def visualize_predictions():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Используется устройство: {device}")
    
    print("Загрузка моделей...")
    
    # 1. YOLOv8
    yolo = YOLO('results/yolo/kitti_train_full/weights/best.pt')
    
    # 2. Faster R-CNN
    faster = fasterrcnn_resnet50_fpn(pretrained=False)
    in_features = faster.roi_heads.box_predictor.cls_score.in_features
    faster.roi_heads.box_predictor = FastRCNNPredictor(in_features, 9)
    faster.load_state_dict(torch.load('results/faster_rcnn/best_model.pth', map_location=device))
    faster.to(device)
    faster.eval()
    
    # 3. SSD
    try:
        ssd = ssd300_vgg16(pretrained=False)
        ssd.load_state_dict(torch.load('results/ssd/best_model.pth', map_location=device))
        ssd.to(device)
        ssd.eval()
        ssd_loaded = True
    except:
        print("⚠️ SSD не найдена, пропускаем...")
        ssd_loaded = False
    
    # 4. EfficientDet - через effdet
    try:
        import effdet
        efficientdet = effdet.create_model('tf_efficientdet_d0', pretrained=True, num_classes=9)
        efficientdet.to(device)
        efficientdet.eval()
        efficientdet_loaded = True
    except:
        print("⚠️ EfficientDet не загружена, пропускаем...")
        efficientdet_loaded = False
    
    # 5. DETR - через transformers
    try:
        from transformers import DetrForObjectDetection
        detr = DetrForObjectDetection.from_pretrained(
            "facebook/detr-resnet-50",
            num_labels=9,
            ignore_mismatched_sizes=True
        )
        detr.load_state_dict(torch.load('results/detr/best_model.pth', map_location=device))
        detr.to(device)
        detr.eval()
        detr_loaded = True
    except:
        print("⚠️ DETR не загружена, пропускаем...")
        detr_loaded = False
    
    models = {'YOLOv8': yolo}
    if ssd_loaded: models['SSD'] = ssd
    if efficientdet_loaded: models['EfficientDet'] = efficientdet
    if detr_loaded: models['DETR'] = detr
    
    # Берем тестовые изображения
    _, val_loader = get_dataloaders(batch_size=5, img_size=416)
    images, targets = next(iter(val_loader))
    
    class_names = ['Car', 'Van', 'Truck', 'Pedestrian', 'Person_sitting', 'Cyclist', 'Tram', 'Misc']
    
    for img_idx, (image, target) in enumerate(zip(images[:3], targets[:3])):
        image_np = image.cpu().numpy().transpose(1, 2, 0)
        image_np = np.clip(image_np * 0.225 + 0.45, 0, 1)
        
        fig, axes = plt.subplots(1, len(models) + 1, figsize=(20, 5))
        axes[0].imshow(image_np)
        axes[0].set_title('Original')
        axes[0].axis('off')
        
        for idx, (name, model) in enumerate(models.items(), 1):
            img_vis = image_np.copy()
            
            with torch.no_grad():
                if name == 'YOLOv8':
                    img_cv = (image_np * 255).astype(np.uint8)
                    results = model(img_cv)
                    for r in results:
                        if r.boxes is not None:
                            for box in r.boxes:
                                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                                conf = float(box.conf[0])
                                cls = int(box.cls[0])
                                if cls < len(class_names):
                                    cv2.rectangle(img_vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                                    cv2.putText(img_vis, f"{class_names[cls]} {conf:.2f}", 
                                              (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
                
                elif name in ['SSD', 'Faster R-CNN']:
                    img_tensor = image.unsqueeze(0).to(device)
                    outputs = model(img_tensor)
                    for output in outputs:
                        boxes = output['boxes'].cpu().numpy()
                        scores = output['scores'].cpu().numpy()
                        labels = output['labels'].cpu().numpy()
                        for box, score, label in zip(boxes, scores, labels):
                            if score > 0.5 and label < 9:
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
    
    print("\n✅ Визуализации сохранены в results/visualizations/")

if __name__ == '__main__':
    visualize_predictions()
