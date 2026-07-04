import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torchvision
from torchvision.models.detection import efficientdet_d0
from src.dataset import get_dataloaders
from tqdm import tqdm

def train_efficientdet_gpu():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Используется устройство: {device}")
    
    if device == 'cuda':
        print(f"Видеокарта: {torch.cuda.get_device_name(0)}")
        print(f"Видеопамять: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    os.makedirs('results/efficientdet', exist_ok=True)
    
    print("Загрузка EfficientDet...")
    model = efficientdet_d0(pretrained=True)
    model.head.classification_head = torch.nn.Conv2d(
        model.head.classification_head.in_channels,
        9 * len(model.head.anchor_generator.aspect_ratios),
        kernel_size=3,
        padding=1
    )
    model.to(device)
    
    train_loader, val_loader = get_dataloaders(batch_size=4, img_size=512)
    
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.001)
    
    print("Начинаем обучение EfficientDet (20 эпох)...")
    
    for epoch in range(20):
        model.train()
        epoch_loss = 0
        
        for images, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/20"):
            images = [img.to(device) for img in images]
            
            for target in targets:
                target['boxes'] = target['boxes'].to(device)
                target['labels'] = target['labels'].to(device)
            
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            
            optimizer.zero_grad()
            losses.backward()
            optimizer.step()
            
            epoch_loss += losses.item()
        
        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch+1}/20, Loss: {avg_loss:.4f}")
    
    torch.save(model.state_dict(), 'results/efficientdet/best_model.pth')
    print("✅ Обучение EfficientDet завершено!")

if __name__ == '__main__':
    train_efficientdet_gpu()
