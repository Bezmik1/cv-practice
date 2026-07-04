import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import DetrForObjectDetection
import cv2
import numpy as np
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

class DETR_Dataset(Dataset):
    def __init__(self, data_dir, split='train', img_size=416):
        self.data_dir = data_dir
        self.split = split
        self.img_size = img_size
        
        self.image_dir = os.path.join(data_dir, 'training', 'image_2')
        self.label_dir = os.path.join(data_dir, 'training', 'labels')
        
        self.image_files = sorted([f for f in os.listdir(self.image_dir) if f.endswith('.png')])
        
        split_idx = int(0.8 * len(self.image_files))
        if split == 'train':
            self.image_files = self.image_files[:split_idx]
        else:
            self.image_files = self.image_files[split_idx:]
        
        # Фильтруем файлы с пустой разметкой
        self.valid_images = []
        for img_name in self.image_files:
            label_path = os.path.join(self.label_dir, img_name.replace('.png', '.txt'))
            if os.path.exists(label_path):
                with open(label_path, 'r') as f:
                    lines = f.readlines()
                    if len(lines) > 0:
                        self.valid_images.append(img_name)
        
        self.image_files = self.valid_images
        print(f"{split}: {len(self.image_files)} изображений (с разметкой)")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        
        image = cv2.imread(img_path)
        if image is None:
            return self.__getitem__((idx + 1) % len(self.image_files))
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        
        image_resized = cv2.resize(image, (self.img_size, self.img_size))
        image_tensor = torch.tensor(image_resized, dtype=torch.float32).permute(2, 0, 1) / 255.0
        
        label_path = os.path.join(self.label_dir, img_name.replace('.png', '.txt'))
        
        boxes = []
        labels = []
        
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls = int(parts[0])
                        if cls >= 8:
                            continue
                        
                        x_c = float(parts[1]) * w
                        y_c = float(parts[2]) * h
                        box_w = float(parts[3]) * w
                        box_h = float(parts[4]) * h
                        
                        x1 = max(0, x_c - box_w/2)
                        y1 = max(0, y_c - box_h/2)
                        x2 = min(w, x_c + box_w/2)
                        y2 = min(h, y_c + box_h/2)
                        
                        if x2 > x1 + 5 and y2 > y1 + 5:
                            x1_norm = max(0.0, min(1.0, x1 / w))
                            y1_norm = max(0.0, min(1.0, y1 / h))
                            x2_norm = max(0.0, min(1.0, x2 / w))
                            y2_norm = max(0.0, min(1.0, y2 / h))
                            
                            if x2_norm > x1_norm and y2_norm > y1_norm:
                                boxes.append([x1_norm, y1_norm, x2_norm, y2_norm])
                                labels.append(cls)
        
        if len(boxes) == 0:
            boxes = [[0.45, 0.45, 0.55, 0.55]]
            labels = [0]
        
        boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
        labels_tensor = torch.tensor(labels, dtype=torch.int64)
        
        # HuggingFace DETR ожидает 'class_labels'
        target = {
            'boxes': boxes_tensor,
            'class_labels': labels_tensor
        }
        
        return {
            'pixel_values': image_tensor,
            'labels': target
        }

def collate_fn(batch):
    pixel_values = torch.stack([item['pixel_values'] for item in batch])
    labels = [item['labels'] for item in batch]
    return {'pixel_values': pixel_values, 'labels': labels}

def get_detr_dataloaders(data_dir='./data', batch_size=2, img_size=416, num_workers=0):
    train_dataset = DETR_Dataset(data_dir, 'train', img_size)
    val_dataset = DETR_Dataset(data_dir, 'val', img_size)
    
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

def train_detr_clean():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Используется устройство: {device}")
    
    if device == 'cuda':
        print(f"Видеокарта: {torch.cuda.get_device_name(0)}")
        print(f"Видеопамять: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    os.makedirs('results/detr', exist_ok=True)
    
    print("Загрузка DETR из HuggingFace...")
    model = DetrForObjectDetection.from_pretrained(
        "facebook/detr-resnet-50",
        num_labels=9,
        ignore_mismatched_sizes=True
    )
    model.to(device)
    
    print("Загрузка данных для DETR...")
    train_loader, val_loader = get_detr_dataloaders(batch_size=2, img_size=416, num_workers=0)
    
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.0001)
    
    print("="*80)
    print("Начинаем обучение DETR (10 эпох)...")
    print("⚠️ DETR обучается дольше других моделей (~4-5 часов)")
    print("="*80)
    
    for epoch in range(10):
        model.train()
        epoch_loss = 0
        batch_count = 0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/10"):
            pixel_values = batch['pixel_values'].to(device)
            labels = batch['labels']
            
            for label in labels:
                label['boxes'] = label['boxes'].to(device)
                label['class_labels'] = label['class_labels'].to(device)
            
            try:
                outputs = model(pixel_values=pixel_values, labels=labels)
                loss = outputs.loss
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                batch_count += 1
                
            except Exception as e:
                print(f"⚠️ Ошибка: {e}")
                continue
        
        avg_loss = epoch_loss / batch_count if batch_count > 0 else 0
        print(f"Epoch {epoch+1}/10, Loss: {avg_loss:.4f}")
        
        torch.save(model.state_dict(), f'results/detr/epoch_{epoch+1}.pth')
    
    torch.save(model.state_dict(), 'results/detr/best_model.pth')
    print("\n" + "="*80)
    print("✅ Обучение DETR завершено!")
    print("="*80)

if __name__ == '__main__':
    train_detr_clean()
