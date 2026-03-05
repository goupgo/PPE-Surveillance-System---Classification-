import os

# ================= ĐƯỜNG DẪN DỮ LIỆU =================
IMG_DIR = "/home/public/giangnd17/ppe/classification_data_use/ppe_classifer/data/train"

# --- 1. CẤU HÌNH CHO MODEL 2 HEADS (CŨ - FLAT CLASS) ---
# C_CLASSES: Áo (Gồm 12 màu)
C_CLASSES = [
    'c-none',   # Index 0  -> (Type 0, Color 0)
    'c-orange', # Index 1  -> (Type 1, Color 1)
    'c-yellow', # Index 2  -> (Type 1, Color 2)
    'c-green',  # Index 3  -> (Type 1, Color 3)
    'c-blue',   # Index 4  -> (Type 1, Color 4)
    'c-white',  # Index 5  -> (Type 1, Color 5)
    'c-red',    # Index 6  -> (Type 1, Color 6)
    'c-grey',   # Index 7  -> (Type 1, Color 7)
    'c-black',  # Index 8  -> (Type 1, Color 8)
    'c-brown',  # Index 9  -> (Type 1, Color 9)
    'c-pink',   # Index 10 -> (Type 1, Color 10)
    'c-purple', # Index 11 -> (Type 1, Color 11)
]

# H_CLASSES: Mũ (Tương tự áo để nhất quán)
H_CLASSES = [
    'h-none', 'h-orange', 'h-yellow', 'h-green', 'h-blue', 'h-white', 
    'h-red', 'h-grey', 'h-black', 'h-brown', 'h-pink', 'h-purple', 'h-other'
]
C_MAP = {name: idx for idx, name in enumerate(C_CLASSES)}
H_MAP = {name: idx for idx, name in enumerate(H_CLASSES)}

# --- 2. CẤU HÌNH CHO MODEL 4 HEADS (MỚI - ATTRIBUTES) ---
# TYPE (LOẠI): Dùng chung cho cả Áo và Mũ
# 0: Not PPE (Áo thường/Đầu trần), 1: PPE (Đồ bảo hộ)
TYPE_CLASSES_C = ['not_ppe', 'ppe']
TYPE_CLASSES_H = ['not_ppe', 'ppe', 'other_hat']
TYPE_CLASSES = ['not_ppe', 'ppe', 'other_hat'] # for infer
#TYPE_MAP = {name: idx for idx, name in enumerate(TYPE_CLASSES)}

# COLOR (MÀU SẮC): Dùng chung cho cả Áo và Mũ
# Index 0 ('none') dành cho trường hợp Type = 0
COLOR_CLASSES = [
    'none',   # ID: 0
    'orange', # ID: 1
    'yellow', # ID: 2
    'green',  # ID: 3
    'blue',   # ID: 4
    'white',  # ID: 5
    'red',    # ID: 6
    'grey',   # ID: 7
    'black',  # ID: 8
    'brown',  # ID: 9
    'pink',   # ID: 10
    'purple'  # ID: 11
]
COLOR_MAP = {name: idx for idx, name in enumerate(COLOR_CLASSES)}

# ================= TRAINING CONSTANTS =================
IMG_SIZE = 384
BATCH_SIZE = 32
NUM_WORKERS = 4
