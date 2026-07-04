import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import DetrForObjectDetection
from src.dataset import get_dataloaders
from tqdm import tqdm

def train_detr_hf():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Используется устройство: {device}")
    
    if device == 'cuda':
        print(f"Видеокарта: {torch.cuda.get_device_name(0)}")
        print(f"Видеопамять: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    os.makedirs('results/detr', exist_ok=True)
    
    print("Загрузка DETR из HuggingFace...")
    # Добавляем ignore_mismatched_sizes=True для игнорирования несоответствия размеров
    model = DetrForObjectDetection.from_pretrained(
        "facebook/detr-resnet-50",
        num_labels=9,
        ignore_mismatched_sizes=True  # Важно!
    )
    model.to(device)
    
    train_loader, val_loader = get_dataloaders(batch_size=2, img_size=416)
    
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.0001)
    
    print("="*80)
    print("Начинаем обучение DETR (10 эпох)...")
    print("⚠️ DETR обучается дольше других моделей")
    print("="*80)
    
    for epoch in range(10):
        model.train()
        epoch_loss = 0
        batch_count = 0
        
        for images, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/10"):
            images = [img.to(device) for img in images]
            
            # Преобразуем targets в формат DETR
            for target in targets:
                target['boxes'] = target['boxes'].to(device)
                target['labels'] = target['labels'].to(device)
            
            try:
                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
                
                optimizer.zero_grad()
                losses.backward()
                optimizer.step()
                
                epoch_loss += losses.item()
                batch_count += 1
                
            except Exception as e:
                print(f"⚠️ Ошибка в батче: {e}")
                continue
        
        avg_loss = epoch_loss / batch_count if batch_count > 0 else 0
        print(f"Epoch {epoch+1}/10, Loss: {avg_loss:.4f}")
        
        # Сохраняем чекпоинт
        torch.save(model.state_dict(), f'results/detr/epoch_{epoch+1}.pth')
    
    torch.save(model.state_dict(), 'results/detr/best_model.pth')
    print("\n" + "="*80)
    print("✅ Обучение DETR завершено!")
    print("="*80)

if __name__ == '__main__':
    train_detr_hf()
