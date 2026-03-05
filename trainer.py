import torch
import torch.nn as nn
import gc
import os
import time
import shutil 
import pandas as pd
import numpy as np
import uuid
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from torch.nn.parallel import DataParallel
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import WeightedRandomSampler
from sklearn.metrics import f1_score, matthews_corrcoef, confusion_matrix

try:
    from timm.utils import ModelEmaV2
except ImportError:
    print("⚠️ Warning: 'timm' library not found. EMA will be disabled.")
    ModelEmaV2 = None

from .model import MultiTaskModel
from .dataset import PPEDataset, get_transforms
from .utils import get_optimizer, get_scheduler 
from .loss import FocalLoss 
from .config import C_CLASSES, H_CLASSES, TYPE_CLASSES_C, TYPE_CLASSES_H, COLOR_CLASSES

def decode_4head_pred(type_idx, color_idx, prefix='c'):
    if type_idx == 0:
        return f"{prefix}-none"
    elif type_idx == 2:
        return f"{prefix}-other"
    else: 
        try:
            color_name = COLOR_CLASSES[color_idx]
        except:
            color_name = "unknown"
        return f"{prefix}-{color_name}"

def save_error_log(c_true_str, c_pred_str, h_true_str, h_pred_str, img_name, save_dir, img_src_dir, phase="val"):
    c_status = "OK" if c_true_str == c_pred_str else "SAI"
    h_status = "OK" if h_true_str == h_pred_str else "SAI"
    
    log_content = f"Image: {img_name}\n"
    log_content += f"Phase  : {phase.upper()}\n"
    log_content += f"COAT   : {c_status:<3} | True: {c_true_str:<15} | Pred: {c_pred_str}\n"
    log_content += f"HELMET : {h_status:<3} | True: {h_true_str:<15} | Pred: {h_pred_str}\n"
    
    txt_name = os.path.splitext(os.path.basename(img_name))[0] + ".txt"
    with open(os.path.join(save_dir, "labels", txt_name), "w") as f:
        f.write(log_content)
        
    src_path = os.path.join(img_src_dir, img_name)
    dst_path = os.path.join(save_dir, "images", img_name)
    if os.path.exists(src_path):
        shutil.copy(src_path, dst_path)

def save_confusion_matrix(all_true, all_pred, classes, title, save_path):
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(all_true, all_pred, labels=list(range(len(classes))))
    cm_sum = np.sum(cm, axis=1, keepdims=True)
    cm_perc = cm / (cm_sum + 1e-6) * 100
    
    annot_labels = []
    for count, perc in zip(cm.flatten(), cm_perc.flatten()):
        annot_labels.append(f"{count}\n({perc:.1f}%)")
    annot_labels = np.array(annot_labels).reshape(cm.shape)

    sns.heatmap(cm, annot=annot_labels, fmt='', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.ylabel('True Label'); plt.xlabel('Predicted Label')
    plt.tight_layout(); plt.savefig(save_path); plt.close()

def calculate_weights(labels, num_classes, device, max_weight=3.0):
    """
    Dựa trên công thức 'balanced' của sklearn: 
    W = n_samples / (n_classes_present * counts)
    """
    labels = np.array(labels)
    unique_classes, counts = np.unique(labels, return_counts=True)
    n_samples = len(labels)
    
    # Khởi tạo weight bằng 0 cho tất cả num_classes (Triệt tiêu lớp ma)
    weights_tensor = torch.zeros(num_classes).to(device)
    
    if n_samples == 0:
        return torch.ones(num_classes).to(device)

    counts_dict = dict(zip(unique_classes, counts))
    
    # Số lượng class thực tế xuất hiện trong dữ liệu
    n_classes_present = len(unique_classes)
    
    for i in range(num_classes):
        if i in counts_dict:
            # Áp dụng công thức chuẩn từ mã nguồn sklearn bạn gửi
            w = n_samples / (n_classes_present * counts_dict[i])
            # Chặn trên (Capping) để tránh vỡ Gradient nếu lớp quá hiếm (1-2 mẫu)
            weights_tensor[i] = min(w, max_weight)
        else:
            # Lớp không có trong data (như c-other) -> Weight = 0
            weights_tensor[i] = 0.0
            
    # Chuẩn hóa để giữ ổn định Gradient cho Backbone
    active_mask = weights_tensor > 0
    if active_mask.any():
        weights_tensor = weights_tensor / weights_tensor[active_mask].mean()
    
    return weights_tensor.to(device)

def get_weighted_sampler(df, target_column='strat_col'):
    """
    Tính toán WeightedRandomSampler dựa trên phân bổ thực tế của tập Train.
    """
    # 1. Tính tần suất xuất hiện của mỗi tổ hợp nhãn
    class_counts = df[target_column].value_counts().to_dict()
    
    # 2. Trọng số của mỗi lớp = 1 / số lượng mẫu (Công bằng tuyệt đối)
    class_weights = {cls: 1.0 / count for cls, count in class_counts.items()}
    
    # 3. Gán trọng số tương ứng cho từng dòng trong dataframe
    weights = df[target_column].map(class_weights).values
    
    # 4. Khởi tạo Sampler
    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(weights),
        num_samples=len(weights),
        replacement=True  # Cho phép lặp lại các mẫu hiếm
    )
    return sampler

def plot_training_history(log_path, output_img_path):
    if not os.path.exists(log_path): return
    try:
        df = pd.read_csv(log_path)
        if len(df) < 1: return
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(21, 6))

        ax1.plot(df['epoch'], df['train_loss'], label='Train Loss', color='salmon', linestyle='--')
        if 'val_loss' in df.columns: ax1.plot(df['epoch'], df['val_loss'], label='Val Loss', color='red', linewidth=2)
        ax1.set_title('Loss History'); ax1.legend(); ax1.grid(True, alpha=0.3)

        if 'train_acc_combo' in df.columns: ax2.plot(df['epoch'], df['train_acc_combo'], label='Train Combo', color='lightblue', linestyle='--')
        if 'val_acc_combo' in df.columns: ax2.plot(df['epoch'], df['val_acc_combo'], label='Val Combo', color='blue', linewidth=2)
        ax2.set_title('Combo Accuracy'); ax2.legend(); ax2.grid(True, alpha=0.3)

        if 'val_f1_h' in df.columns:
            ax3.plot(df['epoch'], df['val_f1_h'], label='F1 Helmet', color='green')
            ax3.plot(df['epoch'], df['val_mcc_h'], label='MCC Helmet', color='orange', linestyle='--')
        ax3.set_title('Quality Metrics (Helmet)'); ax3.legend(); ax3.grid(True, alpha=0.3)

        plt.tight_layout(); plt.savefig(output_img_path); plt.close(fig) 
    except Exception as e: print(f"⚠️ Lỗi vẽ biểu đồ: {e}")

def train_one_model(model_name, weight_path, csv_path, img_dir, 
                    epochs=50, batch_size=32, device='cuda', img_size=384, 
                    optimizer_name='ADAMW', init_lr=1e-4, scheduler_name='COSINE',
                    patience=15, save_checkpoint=True, use_ema=True,
                    model_head=4): 
    
    if isinstance(device, str) and ',' in device:
        device_ids = [int(x) for x in device.split(':')[-1].split(',')]
        primary_device = torch.device(f'cuda:{device_ids[0]}')
        multi_gpu = True
    else:
        primary_device = torch.device(device)
        multi_gpu = False

    # --- DATA SPLIT ---
    df = pd.read_csv(csv_path)
    # Tạo cột combo để stratify đồng đều cả 4 đầu ra
    if model_head == 2:
        # Phân tầng dựa trên tổ hợp Áo + Mũ bản phẳng
        df['strat_col'] = df['c_class'].astype(str) + "_" + df['h_class'].astype(str)
    else:
        df['strat_col'] = df['c_type'].astype(str) + "_" + df['c_color'].astype(str) + "_" + \
                        df['h_type'].astype(str) + "_" + df['h_color'].astype(str)

    # Kiểm tra các nhóm chỉ có 1 mẫu (không thể chia stratify)
    v_counts = df['strat_col'].value_counts()
    rare_combos = v_counts[v_counts < 5].index

    # Gán các nhóm siêu hiếm vào một nhóm chung 'rare' để stratify không bị lỗi
    df.loc[df['strat_col'].isin(rare_combos), 'strat_col'] = 'rare_group'

    # Thực hiện chia tách
    train_idx, val_idx = train_test_split(
        list(range(len(df))), 
        test_size=0.2, 
        stratify=df['strat_col'], 
        random_state=7777
    )
    train_df = df.iloc[train_idx].copy()
    
    if model_head == 2:
        from .config import C_MAP, H_MAP
        c_labels = train_df['c_class'].astype(str).apply(lambda x: C_MAP.get(x.replace('_','-'), 11)).values
        h_labels = train_df['h_class'].astype(str).apply(lambda x: H_MAP.get(x.replace('_','-'), 12)).values
        w_c = calculate_weights(c_labels, len(C_CLASSES), primary_device)
        w_h = calculate_weights(h_labels, len(H_CLASSES), primary_device)
    else:
        w_ct = calculate_weights(train_df['c_type'].values, len(TYPE_CLASSES_C), primary_device)
        w_cc = calculate_weights(train_df['c_color'].values, len(COLOR_CLASSES), primary_device)
        w_ht = calculate_weights(train_df['h_type'].values, len(TYPE_CLASSES_H), primary_device)
        w_hc = calculate_weights(train_df['h_color'].values, len(COLOR_CLASSES), primary_device)

    train_ds = Subset(PPEDataset(csv_path, img_dir, transform=get_transforms(True, img_size), mode_heads=model_head), train_idx)
    val_ds = Subset(PPEDataset(csv_path, img_dir, transform=get_transforms(False, img_size), mode_heads=model_head), val_idx)
    train_sampler = get_weighted_sampler(train_df, 'strat_col')
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=train_sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # --- MODEL SETUP ---
    model = MultiTaskModel(model_name, pretrained=True, num_heads=model_head).to(primary_device)
    
    start_epoch = 0
    checkpoint = None
    if os.path.exists(weight_path):
        print(f" 💾 Load checkpoint: {weight_path}")
        checkpoint = torch.load(weight_path, map_location='cpu')
        
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            start_epoch = checkpoint.get('epoch', 0)
            print(f"   ⏩ Resuming from epoch {start_epoch}")
        elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
             model.load_state_dict(checkpoint['state_dict'], strict=False)
        else:
            model.load_state_dict(checkpoint, strict=False)
    
    if multi_gpu: model = DataParallel(model, device_ids=device_ids)
    
    model_ema = None
    if use_ema and ModelEmaV2 is not None:
        model_ema = ModelEmaV2(model, decay=0.999, device=primary_device)
        print("✅ EMA Enabled (Active from Epoch 10)")
        
        if checkpoint is not None and isinstance(checkpoint, dict) and 'ema_state_dict' in checkpoint:
            print("   📥 Loading EMA state from checkpoint...")
            model_ema.load_state_dict(checkpoint['ema_state_dict'], strict=False)
            if start_epoch >= 10:
                print("   🔄 EMA is ready for immediate use.")

    backbone_lr = init_lr / 5

    # Chú ý: Truyền toàn bộ đối tượng 'model' thay vì 'model.parameters()'
    optimizer = get_optimizer(
        model, 
        optimizer_name, 
        lr=init_lr, 
        backbone_lr=backbone_lr
    )

    scheduler = get_scheduler(optimizer, epochs)
    
    if start_epoch > 0:
        for _ in range(start_epoch): scheduler.step()

    scaler = torch.amp.GradScaler('cuda')

    # Cấu hình lại trong trainer.py
    if model_head == 2:
        # Bỏ tham số weight=w_c, w_h
        crit_c = nn.CrossEntropyLoss().to(primary_device)
        crit_h = nn.CrossEntropyLoss().to(primary_device)
    else:
        # Nếu vẫn muốn dùng FocalLoss cho các ca khó, hãy để weight=None
        # Nhưng khuyến khích dùng CrossEntropy cho sự công bằng tuyệt đối
        crit_ct = nn.CrossEntropyLoss().to(primary_device)
        crit_ht = nn.CrossEntropyLoss(weight=w_ht).to(primary_device)
        
        # Riêng phần Màu sắc, có thể giữ FocalLoss (không weight) để trị lỗi nhầm màu Cam/Đỏ
        crit_cc = FocalLoss(weight=w_cc, gamma=2.0).to(primary_device)
        crit_hc = FocalLoss(weight=None, gamma=2.0).to(primary_device)

    OUTPUT_BASE = "/home/public/giangnd17/ppe/classification_data_use/ppe_classifer"
    VAL_DIR = os.path.join(OUTPUT_BASE, "model_val")
    ERROR_LOG_DIR = os.path.join(VAL_DIR, f"{model_name}_h{model_head}_errors")
    log_csv_path = os.path.join(VAL_DIR, f"{model_name}_h{model_head}_history.csv")
    chart_png_path = os.path.join(VAL_DIR, f"{model_name}_h{model_head}_chart.png")
    cm_ctype_path = os.path.join(VAL_DIR, f"{model_name}_h{model_head}_cm_ctype.png")
    cm_htype_path = os.path.join(VAL_DIR, f"{model_name}_h{model_head}_cm_htype.png")
    
    # --- [SỬA] Khai báo thêm path cho Confusion Matrix Màu ---
    cm_ccolor_path = os.path.join(VAL_DIR, f"{model_name}_h{model_head}_cm_ccolor.png")
    cm_hcolor_path = os.path.join(VAL_DIR, f"{model_name}_h{model_head}_cm_hcolor.png")
    
    os.makedirs(os.path.join(OUTPUT_BASE, "outputs"), exist_ok=True)

    best_score = 0.0
    patience_cnt = 0
    history = []
    
    if start_epoch > 0 and os.path.exists(log_csv_path):
        try:
            old_df = pd.read_csv(log_csv_path)
            history = old_df.to_dict('records')
            if len(history) > 0:
                best_score = max([h.get('val_acc_combo', 0) for h in history])
            print(f"   📈 Loaded history. Best Acc: {best_score:.1%}")
        except:
            print("   ⚠️ Could not load old history CSV.")

    for epoch in range(start_epoch, epochs):
        freeze_limit = 5
            
        # Lấy model gốc (unwrapped) để truy cập backbone/heads dễ dàng
        current_model = model.module if multi_gpu else model

        if epoch < freeze_limit:
            # 1. Đóng băng Backbone
            current_model.requires_grad_(False)
            for name, child in current_model.named_children():
                if name != 'backbone':
                    child.requires_grad_(True)
            print(f"❄️ Epoch {epoch+1}: Backbone Frozen - Training Heads Only (LR: {init_lr})")
        else:
            # Sau 5 epoch mở khóa tất cả
            current_model.requires_grad_(True)
            print(f"🔥 Epoch {epoch+1}: Backbone Unfrozen - Fine-tuning All (Backbone LR: {backbone_lr})")

        if os.path.exists(ERROR_LOG_DIR): shutil.rmtree(ERROR_LOG_DIR)
        os.makedirs(os.path.join(ERROR_LOG_DIR, "train", "images"), exist_ok=True); os.makedirs(os.path.join(ERROR_LOG_DIR, "train", "labels"), exist_ok=True)
        os.makedirs(os.path.join(ERROR_LOG_DIR, "val", "images"), exist_ok=True); os.makedirs(os.path.join(ERROR_LOG_DIR, "val", "labels"), exist_ok=True)

        model.train()
        t_loss = 0; t_total = 0; t_corr_combo = 0; t_wrong = 0
        train_loop = tqdm(train_loader, desc=f"Ep {epoch+1}")

        for batch in train_loop:
            imgs = batch[0].to(primary_device)
            lbls = [b.to(primary_device) for b in batch[1:-1]]
            paths = batch[-1]

            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                outs = model(imgs)
                if model_head == 2:
                    loss = crit_c(outs[0], lbls[0]) + crit_h(outs[1], lbls[1])
                else:
                    loss_ct = crit_ct(outs[0], lbls[0])
                    loss_ht = crit_ht(outs[2], lbls[2])
                    mask_c = (lbls[0] == 1)
                    mask_h = (lbls[2] == 1)
                    if mask_c.any():
                        loss_cc = crit_cc(outs[1][mask_c], lbls[1][mask_c])
                    else:
                        loss_cc = torch.tensor(0.0, device=primary_device)
                    if mask_h.any():
                        loss_hc = crit_hc(outs[3][mask_h], lbls[3][mask_h])
                    else:
                        loss_hc = torch.tensor(0.0, device=primary_device)
                    loss = (loss_ct + 2.0 * loss_ht) + (2.0 * loss_cc + loss_hc)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if model_ema: model_ema.update(model)
            t_loss += loss.item()
            t_total += imgs.size(0)
            
            with torch.no_grad():
                preds = [o.argmax(1).cpu() for o in outs]; lbls_cpu = [l.cpu() for l in lbls]
                if model_head == 2: 
                    c_match, h_match = (preds[0] == lbls_cpu[0]), (preds[1] == lbls_cpu[1])
                    c_ts_str = [C_CLASSES[i] for i in lbls_cpu[0].numpy()]
                    c_ps_str = [C_CLASSES[i] for i in preds[0].numpy()]
                    h_ts_str = [H_CLASSES[i] for i in lbls_cpu[1].numpy()]
                    h_ps_str = [H_CLASSES[i] for i in preds[1].numpy()]
                else:
                    c_match = ((preds[0] == 0) & (lbls_cpu[0] == 0)) | ((preds[0] == 2) & (lbls_cpu[0] == 2)) | ((preds[0] == 1) & (lbls_cpu[0] == 1) & (preds[1] == lbls_cpu[1]))
                    h_match = ((preds[2] == 0) & (lbls_cpu[2] == 0)) | ((preds[2] == 2) & (lbls_cpu[2] == 2)) | ((preds[2] == 1) & (lbls_cpu[2] == 1) & (preds[3] == lbls_cpu[3]))
                    c_ts_str = [decode_4head_pred(t, c, 'c') for t, c in zip(lbls_cpu[0], lbls_cpu[1])]
                    c_ps_str = [decode_4head_pred(t, c, 'c') for t, c in zip(preds[0], preds[1])]
                    h_ts_str = [decode_4head_pred(t, c, 'h') for t, c in zip(lbls_cpu[2], lbls_cpu[3])]
                    h_ps_str = [decode_4head_pred(t, c, 'h') for t, c in zip(preds[2], preds[3])]
                match = (c_match & h_match); t_corr_combo += match.sum().item() 
                for i in range(len(match)):
                    if not match[i]:
                        t_wrong += 1
                        save_error_log(c_ts_str[i], c_ps_str[i], h_ts_str[i], h_ps_str[i], paths[i], os.path.join(ERROR_LOG_DIR, "train"), img_dir, "train")

        use_ema_eval = (model_ema is not None) and (epoch >= 5)
        eval_m = model_ema.module if use_ema_eval else (model.module if multi_gpu else model)
        eval_m.eval()
        if epoch == 5: print("\n⚠️ SWITCHING TO EMA MODEL FOR VALIDATION")

        v_total = 0; v_corr_combo = 0; v_loss_sum = 0; num_v_batches = 0; v_wrong = 0 
        ctype_true, ctype_pred = [], []; htype_true, htype_pred = [], []; h_true_strs, h_pred_strs = [], []
        
        # --- [SỬA] Khởi tạo list chứa kết quả màu để vẽ CM ---
        ccolor_true, ccolor_pred = [], []
        hcolor_true, hcolor_pred = [], []

        with torch.no_grad():
            for batch in val_loader:
                imgs = batch[0].to(primary_device); lbls = [b.to(primary_device) for b in batch[1:-1]]; paths = batch[-1]
                outs = eval_m(imgs)
                if model_head == 2: loss = crit_c(outs[0], lbls[0]) + crit_h(outs[1], lbls[1])
                else:
                    loss_ct = crit_ct(outs[0], lbls[0])
                    loss_ht = crit_ht(outs[2], lbls[2])
                    mask_c = (lbls[0] == 1)
                    mask_h = (lbls[2] == 1)
                    if mask_c.any():
                        loss_cc = crit_cc(outs[1][mask_c], lbls[1][mask_c])
                    else:
                        loss_cc = torch.tensor(0.0, device=primary_device)
                    if mask_h.any():
                        loss_hc = crit_hc(outs[3][mask_h], lbls[3][mask_h])
                    else:
                        loss_hc = torch.tensor(0.0, device=primary_device)
                    loss = (loss_ct + 2.0 * loss_ht) + (2.0 * loss_cc + loss_hc)
                v_loss_sum += loss.item(); num_v_batches += 1
                preds = [o.argmax(1).cpu() for o in outs]; lbls_cpu = [l.cpu() for l in lbls]

                if model_head == 2:
                    c_match = (preds[0] == lbls_cpu[0]); h_match = (preds[1] == lbls_cpu[1])
                    c_ts_str = [C_CLASSES[i] for i in lbls_cpu[0].numpy()]; c_ps_str = [C_CLASSES[i] for i in preds[0].numpy()]
                    h_ts_str = [H_CLASSES[i] for i in lbls_cpu[1].numpy()]; h_ps_str = [H_CLASSES[i] for i in preds[1].numpy()]
                else:
                    c_match = ((preds[0] == 0) & (lbls_cpu[0] == 0)) | ((preds[0] == 2) & (lbls_cpu[0] == 2)) | ((preds[0] == 1) & (lbls_cpu[0] == 1) & (preds[1] == lbls_cpu[1]))
                    h_match = ((preds[2] == 0) & (lbls_cpu[2] == 0)) | ((preds[2] == 2) & (lbls_cpu[2] == 2)) | ((preds[2] == 1) & (lbls_cpu[2] == 1) & (preds[3] == lbls_cpu[3]))
                    ctype_true.extend(lbls_cpu[0].numpy()); ctype_pred.extend(preds[0].numpy())
                    htype_true.extend(lbls_cpu[2].numpy()); htype_pred.extend(preds[2].numpy())
                    
                    # --- [SỬA] Tận dụng lbls_cpu và preds có sẵn để gom màu (chỉ khi type == 1) ---
                    mask_c_val = (lbls_cpu[0] == 1)
                    if mask_c_val.any():
                        ccolor_true.extend(lbls_cpu[1][mask_c_val].numpy())
                        ccolor_pred.extend(preds[1][mask_c_val].numpy())
                    
                    mask_h_val = (lbls_cpu[2] == 1)
                    if mask_h_val.any():
                        hcolor_true.extend(lbls_cpu[3][mask_h_val].numpy())
                        hcolor_pred.extend(preds[3][mask_h_val].numpy())

                    c_ts_str = [decode_4head_pred(t, c, 'c') for t, c in zip(lbls_cpu[0], lbls_cpu[1])]; c_ps_str = [decode_4head_pred(t, c, 'c') for t, c in zip(preds[0], preds[1])]
                    h_ts_str = [decode_4head_pred(t, c, 'h') for t, c in zip(lbls_cpu[2], lbls_cpu[3])]; h_ps_str = [decode_4head_pred(t, c, 'h') for t, c in zip(preds[2], preds[3])]

                if model_head == 4: h_true_strs.extend(h_ts_str); h_pred_strs.extend(h_ps_str)
                match = (c_match & h_match); v_corr_combo += match.sum().item(); v_total += imgs.size(0)
                for i in range(imgs.size(0)):
                    if not match[i]:
                        v_wrong += 1
                        save_error_log(c_ts_str[i], c_ps_str[i], h_ts_str[i], h_ps_str[i], paths[i], os.path.join(ERROR_LOG_DIR, "val"), img_dir, "val")

        avg_train_loss = t_loss / len(train_loader) if len(train_loader) > 0 else 0
        avg_val_loss = v_loss_sum / num_v_batches if num_v_batches > 0 else 0
        train_acc_combo = t_corr_combo / t_total if t_total > 0 else 0
        val_acc = v_corr_combo / v_total if v_total > 0 else 0
        f1_h = f1_score(h_true_strs, h_pred_strs, average='macro') if model_head == 4 else 0
        mcc_h = matthews_corrcoef(h_true_strs, h_pred_strs) if model_head == 4 else 0
        
        print(f"Ep {epoch+1} {'[EMA]' if use_ema_eval else ''} | Loss: {avg_train_loss:.3f}/{avg_val_loss:.3f} | Acc: {val_acc:.1%} | F1-H: {f1_h:.2f} | Errs: {t_wrong}/{v_wrong}")

        history.append({"epoch": epoch + 1, "train_loss": avg_train_loss, "val_loss": avg_val_loss, "train_acc_combo": train_acc_combo, "val_acc_combo": val_acc, "val_f1_h": f1_h, "val_mcc_h": mcc_h, "train_wrong_count": t_wrong, "val_wrong_count": v_wrong})
        pd.DataFrame(history).to_csv(log_csv_path, index=False)
        plot_training_history(log_csv_path, chart_png_path)

        save_dict = {
            'ema_state_dict': model_ema.state_dict() if model_ema else None,
        }

        if val_acc > best_score:
            best_score = val_acc; patience_cnt = 0
            if save_checkpoint:
                torch.save(save_dict, os.path.join(OUTPUT_BASE, "outputs", f"{model_name}_head{model_head}_best.pth"))
                if model_head == 4:
                    save_confusion_matrix(ctype_true, ctype_pred, TYPE_CLASSES_C, f"Coat Type CM ({val_acc:.2f})", cm_ctype_path)
                    save_confusion_matrix(htype_true, htype_pred, TYPE_CLASSES_H, f"Helmet Type CM ({val_acc:.2f})", cm_htype_path)
                    
                    # --- [SỬA] Gọi hàm vẽ Confusion Matrix cho Màu khi đạt Best ---
                    save_confusion_matrix(ccolor_true, ccolor_pred, COLOR_CLASSES, f"Coat Color CM ({val_acc:.2f})", cm_ccolor_path)
                    save_confusion_matrix(hcolor_true, hcolor_pred, COLOR_CLASSES, f"Helmet Color CM ({val_acc:.2f})", cm_hcolor_path)
                    
                print(" 🔥 Saved Best!")
        else:
            patience_cnt += 1
            if patience_cnt >= patience: print("🛑 Early Stopping"); break
        
        if save_checkpoint:
            torch.save(save_dict, os.path.join(OUTPUT_BASE, "outputs", f"{model_name}_head{model_head}_last.pth"))
        
        if scheduler: scheduler.step()

    return {"status": "Completed", "best_acc": best_score}