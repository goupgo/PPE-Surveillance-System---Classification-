import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

def get_optimizer(model, optimizer_name, lr, backbone_lr=None):
    """
    Factory function hỗ trợ Discriminative Learning Rates.
    - lr: Learning rate cho các classification heads.
    - backbone_lr: Learning rate thấp hơn cho backbone (ví dụ: lr / 5).
    """
    opt_name = optimizer_name.upper()
    
    # Tách tham số: Backbone vs Heads
    if backbone_lr is not None:
        # Lấy tất cả tham số thuộc backbone
        backbone_params = list(model.backbone.parameters())
        backbone_param_ids = set(id(p) for p in backbone_params)
        
        # Lấy tất cả tham số còn lại (các heads)
        head_params = [p for p in model.parameters() if id(p) not in backbone_param_ids]
        
        model_params = [
            {'params': backbone_params, 'lr': backbone_lr},
            {'params': head_params, 'lr': lr}
        ]
        print(f"⚖️ DLR Enabled: Backbone LR={backbone_lr:.2e} | Heads LR={lr:.2e}")
    else:
        model_params = model.parameters()
        print(f"🎯 Standard LR Enabled: LR={lr:.2e}")

    if opt_name == 'ADAMW':
        # Tăng weight_decay lên 0.01 để kiểm soát 1.000 ảnh AI tốt hơn
        return optim.AdamW(model_params, lr=lr, weight_decay=0.01)
    
    elif opt_name == 'SGD':
        return optim.SGD(model_params, lr=lr, momentum=0.9, weight_decay=1e-4)
            
    else:
        print(f"⚠️ Optimizer '{optimizer_name}' chưa hỗ trợ. Default: AdamW")
        return optim.AdamW(model_params, lr=lr)

def get_scheduler(optimizer, total_epochs):
    # Giữ nguyên CosineAnnealingLR để giảm dần LR về cuối, giúp hội tụ sâu
    return CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=1e-6)