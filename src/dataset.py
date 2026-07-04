import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class KITTIDataset(Dataset):
    def __init__(self, data_dir, split='train', img_size=416):
        self.data_dir = data_dir
        self.split = split
        self.img_size = img_size
        
        self.image_dir = os.path.join(data_dir, 'training', 'image_2')
        self.label_dir = os.path.join(data_dir, 'training', 'labels')
        
        self.image_files = sorted([f for f in os.listdir(self.image_dir) if f.endswith('.png')])
        
        # Разделение на train/val (80/20)
        split_idx = int(0.8 * len(self.image_files))
        if split == 'train':
            self.image_files = self.image_files[:split_idx]
        else:
            self.image_files = self.image_files[split_idx:]
        
        print(f"{split}: {len(self.image_files)} изображений")
        
        # Трансформации
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        
        # Загружаем изображение
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Получаем размеры для нормализации bbox
        h, w = image.shape[:2]
        
        label_path = os.path.join(self.label_dir, img_name.replace('.png', '.txt'))
        
        boxes = []
        labels = []
        
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        # YOLO формат: class x_center y_center width height (нормализованные)
                        cls = int(parts[0])
                        x_c = float(parts[1])
                        y_c = float(parts[2])
                        box_w = float(parts[3])
                        box_h = float(parts[4])
                        
                        # Ограничиваем значения
                        x_c = max(0.0, min(1.0, x_c))
                        y_c = max(0.0, min(1.0, y_c))
                        box_w = max(0.001, min(1.0, box_w))
                        box_h = max(0.001, min(1.0, box_h))
                        
                        # Преобразуем в координаты XYXY (в пикселях исходного изображения)
                        x1 = (x_c - box_w/2) * w
                        y1 = (y_c - box_h/2) * h
                        x2 = (x_c + box_w/2) * w
                        y2 = (y_c + box_h/2) * h
                        
                        # Ограничиваем координаты
                        x1 = max(0, x1)
                        y1 = max(0, y1)
                        x2 = min(w, x2)
                        y2 = min(h, y2)
                        
                        # Проверяем что бокс валидный
                        if x2 > x1 and y2 > y1:
                            boxes.append([x1, y1, x2, y2])
                            labels.append(cls)
        
        # Если нет объектов — добавляем заглушку
        if len(boxes) == 0:
            boxes = [[0, 0, 10, 10]]
            labels = [0]
        
        boxes = np.array(boxes, dtype=np.float32)
        labels = np.array(labels, dtype=np.int64)
        
        # Применяем трансформации к изображению
        image = self.transform(image)
        
        # Масштабируем bbox к новому размеру (416x416)
        scale_x = self.img_size / w
        scale_y = self.img_size / h
        boxes_scaled = boxes.copy()
        boxes_scaled[:, 0] = boxes[:, 0] * scale_x
        boxes_scaled[:, 1] = boxes[:, 1] * scale_y
        boxes_scaled[:, 2] = boxes[:, 2] * scale_x
        boxes_scaled[:, 3] = boxes[:, 3] * scale_y
        
        return {
            'image': image,
            'boxes': torch.tensor(boxes_scaled, dtype=torch.float32),
            'labels': torch.tensor(labels, dtype=torch.int64),
            'image_name': img_name
        }

def collate_fn(batch):
    images = [item['image'] for item in batch]
    targets = []
    for item in batch:
        targets.append({
            'boxes': item['boxes'],
            'labels': item['labels'],
            'image_name': item['image_name']
        })
    return images, targets

def get_dataloaders(data_dir='./data', batch_size=8, img_size=416, num_workers=4):
    train_dataset = KITTIDataset(data_dir, 'train', img_size)
    val_dataset = KITTIDataset(data_dir, 'val', img_size)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn
    )
    
    return train_loader, val_loader
