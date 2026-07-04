import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import timm
from src.dataset import get_dataloaders
from tqdm import tqdm

def train_efficientdet_timm():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Используется устройство: {device}")
    
    if device == 'cuda':
        print(f"Видеокарта: {torch.cuda.get_device_name(0)}")
        print(f"Видеопамять: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    os.makedirs('results/efficientdet', exist_ok=True)
    
    print("Загрузка EfficientDet через timm...")
    model = timm.create_model('efficientdet_d0', pretrained=True, num_classes=9)
    
    model.to(device)
    
    train_loader, val_loader = get_dataloaders(batch_size=4, img_size=512)
    
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.001)
    
    print("="*80)
    print("Начинаем обучение EfficientDet (10 эпох)...")
    print("="*80)
    
    for epoch in range(10):
        model.train()
        epoch_loss = 0
        
        for images, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/10"):
            images = [img.to(device) for img in images]
            
            for target in targets:
                target['boxes'] = target['boxes'].to(device)
                target['labels'] = target['labels'].to(device)
            
            # Для EfficientDet из timm
            try:
                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
                
                optimizer.zero_grad()
                losses.backward()
                optimizer.step()
                
                epoch_loss += losses.item()
            except Exception as e:
                print(f"⚠️ Ошибка в батче: {e}")
                continue
        
        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch+1}/10, Loss: {avg_loss:.4f}")
        
        torch.save(model.state_dict(), f'results/efficientdet/epoch_{epoch+1}.pth')
    
    torch.save(model.state_dict(), 'results/efficientdet/best_model.pth')
    print("\n" + "="*80)
    print("✅ Обучение EfficientDet завершено!")
    print("="*80)

if __name__ == '__main__':
    train_efficientdet_timm()
