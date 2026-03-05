import torch
import torch.nn as nn
import timm
from .config import C_CLASSES, H_CLASSES, TYPE_CLASSES_C, TYPE_CLASSES_H, COLOR_CLASSES

class MultiTaskModel(nn.Module):
    def __init__(self, model_name, pretrained=True, num_heads=2):
        super().__init__()
        
        self.num_heads = num_heads
        print(f"🏗️ Khởi tạo Model: {model_name} | Heads Mode: {num_heads}")
        
        # 1. Load Backbone
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        
        if hasattr(self.backbone, 'num_features'):
            self.in_features = self.backbone.num_features
        else:
            self.in_features = self.backbone.head.in_features
            
        self.dropout = nn.Dropout(p=0.3)
            
        # 2. Khởi tạo Heads
        if self.num_heads == 2:
            # Mode cũ: 2 đầu ra class phẳng
            self.head_c = nn.Linear(self.in_features, len(C_CLASSES)) 
            self.head_h = nn.Linear(self.in_features, len(H_CLASSES))
            
        elif self.num_heads == 4:
            HIDDEN_DIM = 512
            # 1. Head cho Áo (Coat)
            self.head_c_type = nn.Linear(self.in_features, len(TYPE_CLASSES_C)) # Giữ đơn giản để bảo vệ tri thức cũ

            self.head_c_color = nn.Sequential(
                nn.Linear(self.in_features, HIDDEN_DIM),
                nn.BatchNorm1d(HIDDEN_DIM), # Ổn định phân phối, giúp tăng Confidence
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),            # Chống Overfit vào độ nét của ảnh AI
                nn.Linear(HIDDEN_DIM, len(COLOR_CLASSES))
            )

            # 2. Head cho Mũ (Helmet)
            self.head_h_type = nn.Linear(self.in_features, len(TYPE_CLASSES_H))

            self.head_h_color = nn.Sequential(
                nn.Linear(self.in_features, HIDDEN_DIM),
                nn.BatchNorm1d(HIDDEN_DIM),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(HIDDEN_DIM, len(COLOR_CLASSES))
            )
        else:
            raise ValueError("num_heads phải là 2 hoặc 4")

    def forward(self, x):
        features = self.backbone(x)
        features = self.dropout(features)
        
        if self.num_heads == 2:
            c_out = self.head_c(features)
            h_out = self.head_h(features)
            return c_out, h_out
            
        elif self.num_heads == 4:
            c_type = self.head_c_type(features)
            c_color = self.head_c_color(features)
            h_type = self.head_h_type(features)
            h_color = self.head_h_color(features)
            return c_type, c_color, h_type, h_color