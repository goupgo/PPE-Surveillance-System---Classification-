import os
import sys
import cv2
import torch
import numpy as np
from PIL import Image
import torch.nn.functional as F
from torchvision import transforms

# ================= CẤU HÌNH ĐƯỜNG DẪN (GIỮ NGUYÊN TỪ VIDEO SCRIPT) =================
YOLO_ROOT_DIR = "/home/public/giangnd17/ppe/yolov9"
YOLO_WEIGHTS = "/home/public/giangnd17/ppe/coco_pretrained/yolov9c.pt" 
CLS_WEIGHTS = "/home/public/giangnd17/ppe/classification_data_use/ppe_classifer/outputs/efficientnetv2_rw_m_head4_best.pth"

# Đường dẫn ảnh test và folder kết quả
IMAGE_TEST_PATH = "/home/public/giangnd17/ppe/d3214458-8b07-4cbf-b45a-34a6a02ce512.jpg" 
OUTPUT_RESULT_DIR = "/home/public/giangnd17/ppe/test_video_gemini"

DEVICE = 'cuda:1' if torch.cuda.is_available() else 'cpu'
CONF_THRES = 0.35
IOU_THRES = 0.45
IMG_SIZE_YOLO = 784
INPUT_SIZE_CLS = (384, 384)

# --- BƯỚC 1: SETUP MÔI TRƯỜNG YOLO (Y hệt script video) ---
if YOLO_ROOT_DIR not in sys.path:
    sys.path.insert(0, YOLO_ROOT_DIR)

from models.experimental import attempt_load
from utils.general import non_max_suppression, check_img_size
try:
    from utils.general import scale_boxes as scale_coords
except ImportError:
    from utils.general import scale_coords
from utils.augmentations import letterbox

# --- IMPORT MODEL & CONFIG 4 HEADS ---
from src.model import MultiTaskModel
from src.config import TYPE_CLASSES, COLOR_CLASSES

def get_cls_transform():
    return transforms.Compose([
        transforms.Resize(INPUT_SIZE_CLS),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def preprocess_yolo(img0, img_size, stride, device):
    img = letterbox(img0, img_size, stride=stride, auto=True)[0]
    img = img.transpose((2, 0, 1))[::-1] # BGR to RGB
    img = np.ascontiguousarray(img) # Fix lỗi Negative Stride
    img = torch.from_numpy(img).to(device)
    img = img.float() / 255.0 
    if img.ndimension() == 3:
        img = img.unsqueeze(0)
    return img

def main():
    os.makedirs(OUTPUT_RESULT_DIR, exist_ok=True)
    
    # 1. Load YOLO (Dùng local source yolov9)
    print("⏳ Loading YOLOv9...")
    yolo_model = attempt_load(YOLO_WEIGHTS, device=DEVICE)
    stride = int(yolo_model.stride.max())
    imgsz_yolo = check_img_size(IMG_SIZE_YOLO, s=stride)

    # 2. Load Classification Model 4 Heads
    print("⏳ Loading EfficientNet 4-Heads...")
    cls_model = MultiTaskModel('efficientnetv2_rw_m', pretrained=False, num_heads=4)
    checkpoint = torch.load(CLS_WEIGHTS, map_location=DEVICE)
    
    # Ưu tiên load EMA để ổn định
    state_dict = checkpoint.get('ema_state_dict') or checkpoint.get('model_state_dict')
    if any(k.startswith('module.') for k in state_dict.keys()):
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    cls_model.load_state_dict(state_dict, strict=True)
    cls_model.to(DEVICE).eval()
    cls_transform = get_cls_transform()

    # 3. Đọc ảnh
    if not os.path.exists(IMAGE_TEST_PATH):
        print(f"❌ Không tìm thấy ảnh: {IMAGE_TEST_PATH}")
        return
    frame_bgr = cv2.imread(IMAGE_TEST_PATH)
    orig_shape = frame_bgr.shape

    # --- BƯỚC 4: YOLO DETECT ---
    img_tensor = preprocess_yolo(frame_bgr, imgsz_yolo, stride, DEVICE)
    with torch.no_grad():
        pred = yolo_model(img_tensor)[0]
        det = non_max_suppression(pred, CONF_THRES, IOU_THRES, classes=[0])[0]

    if len(det) == 0:
        print("🔍 Không tìm thấy người.")
        return

    det[:, :4] = scale_coords(img_tensor.shape[2:], det[:, :4], orig_shape).round()

    # --- BƯỚC 5: CROP & PHÂN LOẠI CHI TIẾT ---
    print(f"\n✅ Phát hiện {len(det)} người. Bắt đầu phân tích...")

    for i, (*xyxy, conf_yolo, cls_id) in enumerate(det):
        x1, y1, x2, y2 = map(int, xyxy)
        roi_bgr = frame_bgr[y1:y2, x1:x2]
        if roi_bgr.size == 0: continue
        
        roi_pil = Image.fromarray(cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB))
        input_cls = cls_transform(roi_pil).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outs = cls_model(input_cls) # [c_type, c_color, h_type, h_color]
            
            # Tính xác suất chi tiết bằng Softmax
            probs = [F.softmax(o, dim=1)[0] for o in outs]

        def get_top_pred(p_tensor, classes):
            score, idx = torch.max(p_tensor, dim=0)
            return classes[idx.item()], score.item() * 100

        res = {
            "Coat": get_top_pred(probs[0], TYPE_CLASSES),
            "C-Color": get_top_pred(probs[1], COLOR_CLASSES),
            "Helmet": get_top_pred(probs[2], TYPE_CLASSES),
            "H-Color": get_top_pred(probs[3], COLOR_CLASSES)
        }

        # Log bảng kết quả ra Console
        print(f"\n👤 Person {i+1} (YOLO Conf: {conf_yolo:.2f}):")
        for k, v in res.items():
            print(f"  {k:10}: {v[0]:12} | {v[1]:.1f}%")

        # Vẽ lên ảnh
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        info_text = f"P{i+1}: {res['C-Color'][0]} {res['Coat'][0]}"
        cv2.putText(frame_bgr, info_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # Lưu kết quả
    save_path = os.path.join(OUTPUT_RESULT_DIR, "result_" + os.path.basename(IMAGE_TEST_PATH))
    cv2.imwrite(save_path, frame_bgr)
    print(f"\n💾 Xong! Kết quả lưu tại: {save_path}")

if __name__ == "__main__":
    main()