import pandas as pd
import torch
import traceback
import os
from src.trainer import train_one_model
from src.config import IMG_DIR

# 1. Khai báo Model
MODEL_ID = "efficientnetv2_rw_m"

# 2. CẤU HÌNH MODE (2 hoặc 4)
# MODEL_HEAD_CONFIG = 2
MODEL_HEAD_CONFIG = 4

# Logic chọn file CSV tương ứng
if MODEL_HEAD_CONFIG == 2:
    # CSV cũ (Flat classes)
    CSV_DATA_PATH = "/home/public/giangnd17/ppe/classification_data_use/ppe_classifer/data/person_c_h_2heads_final.csv" 
    # Weight cũ nếu có
    WEIGHT_PATH = "/home/public/giangnd17/ppe/classification_data_use/ppe_classifer/outputs/efficientnetv2_rw_m_head2_best_.pth"
elif MODEL_HEAD_CONFIG == 4:
    # CSV mới (Attributes)
    CSV_DATA_PATH = "/home/public/giangnd17/ppe/classification_data_use/ppe_classifer/data/person_c_h_4heads.csv"
    # Weight cũ (có thể load weight 2 head để finetune backbone, strict=False sẽ lo phần head lệch) (nếu có) (hoặc weight pretrained)
    WEIGHT_PATH = "/home/public/giangnd17/ppe/classification_data_use/ppe_classifer/outputs/efficientnetv2_rw_m_head2_best_.pth"
else:
    raise ValueError("Config chỉ hỗ trợ 2 hoặc 4 heads")

TRAIN_CONFIG = {
    "epochs": 35,
    "batch_size": 32,
    "device": "cuda:0",
    "patience": 10
    ,
    "optimizer_name": "ADAMW",
    "init_lr": 1e-4,
    "scheduler_name": "COSINE",
    "save_checkpoint": True,
    "use_ema": True
}

def main():
    print(f"=== BENCHMARK STARTING ===")
    print(f"Mode: {MODEL_HEAD_CONFIG} HEADS")
    print(f"CSV : {CSV_DATA_PATH}")
    
    if not os.path.exists(CSV_DATA_PATH):
        print(f"❌ Lỗi: Không tìm thấy file CSV: {CSV_DATA_PATH}")
        return

    try:
        result = train_one_model(
            model_name=MODEL_ID,
            weight_path=WEIGHT_PATH, 
            csv_path=CSV_DATA_PATH,
            img_dir=IMG_DIR,
            
            # Tham số mới
            model_head=MODEL_HEAD_CONFIG,
            
            # Các tham số cũ
            img_size=384, 
            epochs=TRAIN_CONFIG["epochs"],
            batch_size=TRAIN_CONFIG["batch_size"],
            device=TRAIN_CONFIG["device"],
            patience=TRAIN_CONFIG["patience"],
            optimizer_name=TRAIN_CONFIG["optimizer_name"],
            init_lr=TRAIN_CONFIG["init_lr"],          
            scheduler_name=TRAIN_CONFIG["scheduler_name"],
            save_checkpoint=TRAIN_CONFIG["save_checkpoint"],
            use_ema=TRAIN_CONFIG["use_ema"]           
        )
        print("✅ Training hoàn tất.")
        print(result)
        
    except Exception as e:
        print(f"❌ Lỗi fatal:")
        traceback.print_exc()

if __name__ == "__main__":
    main()