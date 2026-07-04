import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torchvision
from torchvision.models.detection import ssd300_vgg16
from src.dataset import get_dataloaders
from tqdm import tqdm

def train_ssd_simple():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Используется устройство: {device}")
    
    if device == 'cuda':
        print(f"Видеокарта: {torch.cuda.get_device_name(0)}")
        print(f"Видеопамять: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    os.makedirs('results/ssd', exist_ok=True)
    
    print("Загрузка SSD...")
    model = ssd300_vgg16(pretrained=True)
    
    # Получаем информацию о слоях
    print("Адаптация SSD под 8 классов...")
    
    # Просто заменяем последний классификационный слой
    # SSD имеет 6 уровней, берем последний
    num_classes = 9  # 8 + фон
    
    # Находим последний сверточный слой в classification_head
    if hasattr(model.head, 'classification_head'):
        # Получаем количество каналов из последнего слоя
        if isinstance(model.head.classification_head, torch.nn.ModuleList):
            last_layer = model.head.classification_head[-1]
            if hasattr(last_layer, 'in_channels'):
                in_channels = last_layer.in_channels
            else:
                in_channels = 512  # Стандартное значение для SSD
        else:
            in_channels = 512
        
        # Создаем новый классификационный слой
        num_anchors = 6  # SSD300 использует 6 anchor boxes
        model.head.classification_head = torch.nn.Conv2d(
            in_channels,
            num_anchors * num_classes,
            kernel_size=3,
            padding=1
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
    train_ssd_simple()
