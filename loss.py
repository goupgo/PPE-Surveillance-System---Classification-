import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0, reduction='mean'):
        """
        Focal Loss cho bài toán Multi-class Classification.
        Args:
            weight (Tensor, optional): Trọng số cho từng class (Class Weights).
            gamma (float): Hệ số tập trung. Gamma càng lớn, model càng ít quan tâm đến các ca dễ.
            reduction (str): 'mean' | 'sum' | 'none'.
        """
        super(FocalLoss, self).__init__()
        self.weight = weight
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # inputs: [N, C] (logits từ model)
        # targets: [N] (class index)
        
        # Tính Cross Entropy Loss chuẩn (chưa reduce) để lấy log_prob
        ce_loss = F.cross_entropy(inputs, targets, weight=self.weight, reduction='none')
        
        # Tính xác suất pt = exp(-ce_loss)
        pt = torch.exp(-ce_loss)
        
        # Công thức Focal Loss: (1 - pt)^gamma * CE
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss
