import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torchvision
from torchvision.models.detection import ssd300_vgg16
from torchvision.models.detection.ssd import SSDClassificationHead
from src.dataset import get_dataloaders
from tqdm import tqdm

def train_ssd_gpu():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Используется устройство: {device}")
    
    if device == 'cuda':
        print(f"Видеокарта: {torch.cuda.get_device_name(0)}")
        print(f"Видеопамять: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    os.makedirs('results/ssd', exist_ok=True)
    
    print("Загрузка SSD...")
    model = ssd300_vgg16(pretrained=True)
    
    # Адаптируем под 8 классов
    num_classes = 9  # 8 классов + фон
    in_channels = model.head.classification_head.module_list[0].in_channels
    num_anchors = model.head.anchor_generator.num_anchors_per_location()
    
    model.head.classification_head = SSDClassificationHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
        num_classes=num_classes
    )
    model.to(device)
    
    train_loader, val_loader = get_dataloaders(batch_size=8, img_size=300)
    
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.001)
    
    print("="*80)
    print("Начинаем обучение SSD (10 эпох)...")
    print("="*80)
    
    for epoch in range(10):
        model.train()
        epoch_loss = 0
        
        for images, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/10"):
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
        print(f"Epoch {epoch+1}/10, Loss: {avg_loss:.4f}")
        
        # Сохраняем чекпоинт
        torch.save(model.state_dict(), f'results/ssd/epoch_{epoch+1}.pth')
    
    torch.save(model.state_dict(), 'results/ssd/best_model.pth')
    print("\n" + "="*80)
    print("✅ Обучение SSD завершено!")
    print("="*80)

if __name__ == '__main__':
    train_ssd_gpu()
