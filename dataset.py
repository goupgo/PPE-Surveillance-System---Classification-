import torch
import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from .config import C_MAP, H_MAP, IMG_DIR

class PPEDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None, mode_heads=2):
        """
        mode_heads: 2 (Cũ) hoặc 4 (Mới - Attribute)
        """
        if isinstance(csv_file, str):
            self.data = pd.read_csv(csv_file)
        else:
            self.data = csv_file
            
        self.img_dir = img_dir
        self.transform = transform
        self.mode_heads = mode_heads
        
        # Mapping default cho mode 2 heads
        self.c_none_id = C_MAP.get('c-none', 11)
        self.h_none_id = H_MAP.get('h-none', 12)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        # Tên cột filename có thể khác nhau
        img_name = row.get('crop_image', row.get('filename'))
        img_path = os.path.join(self.img_dir, img_name)
        
        try:
            image = Image.open(img_path).convert('RGB')
        except:
            image = Image.new('RGB', (224, 224)) # Fallback ảnh đen

        if self.transform:
            image = self.transform(image)

        # --- LOGIC CHỌN LABEL ---
        if self.mode_heads == 2:
            # Mode cũ: c_class, h_class
            c_val = row.get('c_class', 'c-none')
            h_val = row.get('h_class', 'h-none')
            
            # Chuẩn hóa nhanh
            c_val = str(c_val).replace('_', '-')
            h_val = str(h_val).replace('_', '-')
            
            c_label = torch.tensor(C_MAP.get(c_val, self.c_none_id), dtype=torch.long)
            h_label = torch.tensor(H_MAP.get(h_val, self.h_none_id), dtype=torch.long)
            
            return image, c_label, h_label, img_name
            
        elif self.mode_heads == 4:
            # Mode mới: c_type, c_color, h_type, h_color (Số int)
            c_type = torch.tensor(int(row['c_type']), dtype=torch.long)
            c_color = torch.tensor(int(row['c_color']), dtype=torch.long)
            h_type = torch.tensor(int(row['h_type']), dtype=torch.long)
            h_color = torch.tensor(int(row['h_color']), dtype=torch.long)
            
            # Trả về 4 labels + tên ảnh
            return image, c_type, c_color, h_type, h_color, img_name

def get_transforms(is_train=False, img_size=384):
    if is_train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.5, hue=0.05),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.4, scale=(0.02, 0.25), ratio=(0.3, 3.3))
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
