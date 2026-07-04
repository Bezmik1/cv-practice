import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torchvision
from torchvision.models.detection import detr_resnet50
from src.dataset import get_dataloaders
from tqdm import tqdm

def train_detr_gpu():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Используется устройство: {device}")
    
    if device == 'cuda':
        print(f"Видеокарта: {torch.cuda.get_device_name(0)}")
        print(f"Видеопамять: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    os.makedirs('results/detr', exist_ok=True)
    
    print("Загрузка DETR...")
    model = detr_resnet50(pretrained=True)
    model.num_classes = 9
    in_features = model.class_embed.in_features
    model.class_embed = torch.nn.Linear(in_features, 9)
    model.to(device)
    
    train_loader, val_loader = get_dataloaders(batch_size=2, img_size=416)
    
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.0001)
    
    print("Начинаем обучение DETR (20 эпох)...")
    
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
    
    torch.save(model.state_dict(), 'results/detr/best_model.pth')
    print("✅ Обучение DETR завершено!")

if __name__ == '__main__':
    train_detr_gpu()
