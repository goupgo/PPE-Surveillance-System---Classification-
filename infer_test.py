import os
import sys
import cv2
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
import time

# ================= CẤU HÌNH (CHECK LẠI ĐƯỜNG DẪN CỦA BẠN) =================
# 1. Đường dẫn Source Code YOLOv9
YOLO_ROOT_DIR = "/home/public/giangnd17/ppe/yolov9"

# 2. Đường dẫn Weights
YOLO_WEIGHTS = "/home/public/giangnd17/ppe/coco_pretrained/yolov9c.pt" 
# Lưu ý: Trỏ đến file weight 4 heads mới train của bạn
CLS_WEIGHTS = "/home/public/giangnd17/ppe/classification_data_use/ppe_classifer/outputs/efficientnetv2_rw_m_head4_best.pth"

# 3. Input / Output
INPUT_SOURCE = "/home/public/giangnd17/ppe/Construction_Site_PPE_Compliance_Prompts.mp4"
OUTPUT_PATH = "/home/public/giangnd17/ppe/test_video_gemini/output/4.mp4"

# 4. Config
DEVICE = 'cuda:1' if torch.cuda.is_available() else 'cpu'
CONF_THRES = 0.35     # Ngưỡng YOLO
IOU_THRES = 0.35     # Ngưỡng NMS
IMG_SIZE_YOLO = 1280  
INPUT_SIZE_CLS = (384, 384) 
# =========================================================================

# --- BƯỚC 1: SETUP MÔI TRƯỜNG YOLO ---
if not os.path.exists(YOLO_ROOT_DIR):
    print(f"❌ Lỗi: Không tìm thấy thư mục YOLOv9 tại: {YOLO_ROOT_DIR}")
    sys.exit()

if YOLO_ROOT_DIR not in sys.path:
    sys.path.insert(0, YOLO_ROOT_DIR)

try:
    from models.experimental import attempt_load
    from utils.general import non_max_suppression, check_img_size
    try:
        from utils.general import scale_coords
    except ImportError:
        try:
            from utils.general import scale_boxes as scale_coords
        except ImportError:
            print("❌ Không tìm thấy hàm scale_coords!")
            sys.exit()
    try:
        from utils.augmentations import letterbox 
    except ImportError:
        from utils.general import letterbox
    print(f"✅ Đã load thư viện YOLOv9.")
except ImportError as e:
    print(f"❌ Lỗi Import YOLO: {e}")
    sys.exit()

# --- IMPORT MODEL & CONFIG 4 HEADS ---
try:
    # Nếu file này nằm trong thư mục gốc dự án
    from src.model import MultiTaskModel
    from src.config import TYPE_CLASSES, COLOR_CLASSES # Import config mới
except ImportError:
    # Fallback path
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from src.model import MultiTaskModel
    from src.config import TYPE_CLASSES, COLOR_CLASSES

# --- LOGIC DECODE 4 HEADS (QUAN TRỌNG) ---
def decode_prediction(type_idx, color_idx, prefix):
    # 0: Not PPE
    if type_idx == 0:
        return f"{prefix}-none"
    # 2: Other (Đồ dùng khác, không phải PPE)
    elif type_idx == 2:
        return f"{prefix}-other"
    # 1: PPE -> Lấy tên màu
    else:
        try:
            color_name = COLOR_CLASSES[color_idx]
        except IndexError:
            color_name = "unknown"
        return f"{prefix}-{color_name}"

def get_cls_transform():
    return transforms.Compose([
        transforms.Resize(INPUT_SIZE_CLS),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def preprocess_yolo(img0, img_size, stride, device):
    img = letterbox(img0, img_size, stride=stride, auto=True)[0]
    img = img.transpose((2, 0, 1))[::-1]
    img = np.ascontiguousarray(img)
    img = torch.from_numpy(img).to(device)
    img = img.float() / 255.0 
    if img.ndimension() == 3:
        img = img.unsqueeze(0)
    return img

def main():
    print(f"🚀 Bắt đầu Inference 4 HEADS (Attribute Logic)")
    
    # 1. Load YOLO
    print("⏳ Loading YOLOv9...")
    yolo_model = attempt_load(YOLO_WEIGHTS, device=DEVICE)
    stride = int(yolo_model.stride.max())
    imgsz_yolo = check_img_size(IMG_SIZE_YOLO, s=stride)
    
    # 2. Load Classification Model (4 Heads)
    print("⏳ Loading EfficientNet (4 Heads)...")
    # KHỞI TẠO VỚI num_heads=4
    cls_model = MultiTaskModel('efficientnetv2_rw_m', pretrained=False, num_heads=4)
    
    if os.path.exists(CLS_WEIGHTS):
        checkpoint = torch.load(CLS_WEIGHTS, map_location=DEVICE)
        
        # Bắt buộc phải lấy 'ema_state_dict' vì file của bạn chỉ chứa cái này
        state_dict = checkpoint.get('ema_state_dict')
        
        if state_dict is None:
            print("❌ Lỗi: Không tìm thấy 'ema_state_dict' trong file weight!")
            return

        # Loại bỏ tiền tố 'module.' nếu bạn train bằng Multi-GPU (DataParallel)
        if any(k.startswith('module.') for k in state_dict.keys()):
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
            
        # Load vào model với strict=True để đảm bảo không sai lệch bất kỳ lớp nào
        cls_model.load_state_dict(state_dict, strict=True) 
        print("✅ Đã load đúng trọng số EMA. Mô hình đã sẵn sàng!")

    cls_model.to(DEVICE).eval()
    cls_transform = get_cls_transform()

    # 3. Setup Video
    cap = cv2.VideoCapture(INPUT_SOURCE)
    if not cap.isOpened():
        print(f"❌ Không thể mở video: {INPUT_SOURCE}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (width, height))
    
    print(f"🎥 Info: {width}x{height} @ {fps:.1f} FPS")
    
    # 4. Inference Loop
    pbar = tqdm(total=total_frames, desc="Processing")
    
    while cap.isOpened():
        ret, frame_bgr = cap.read()
        if not ret: break

        # --- A. YOLO Detect ---
        img_tensor = preprocess_yolo(frame_bgr, imgsz_yolo, stride, DEVICE)
        
        with torch.no_grad():
            pred = yolo_model(img_tensor)[0]
            # Detect Person (class 0)
            pred = non_max_suppression(pred, CONF_THRES, IOU_THRES, classes=[0], agnostic=False)

        det = pred[0]
        rois_tensor = []
        coords = []

        if len(det) > 0:
            det[:, :4] = scale_coords(img_tensor.shape[2:], det[:, :4], frame_bgr.shape).round()

            for *xyxy, conf, cls in det:
                x1, y1, x2, y2 = map(int, xyxy)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(width, x2), min(height, y2)
                
                if x2 > x1 and y2 > y1:
                    # Crop
                    roi_bgr = frame_bgr[y1:y2, x1:x2]
                    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
                    roi_pil = Image.fromarray(roi_rgb)
                    rois_tensor.append(cls_transform(roi_pil))
                    coords.append((x1, y1, x2, y2))

        # --- B. Classification (4 Heads Logic) ---
        if rois_tensor:
            batch_input = torch.stack(rois_tensor).to(DEVICE)
            with torch.no_grad():
                # Model trả về 4 tensor
                c_type_out, c_color_out, h_type_out, h_color_out = cls_model(batch_input)
                
                # Lấy index max
                c_types = torch.argmax(c_type_out, dim=1).cpu().numpy()
                c_colors = torch.argmax(c_color_out, dim=1).cpu().numpy()
                h_types = torch.argmax(h_type_out, dim=1).cpu().numpy()
                h_colors = torch.argmax(h_color_out, dim=1).cpu().numpy()
            
            # --- C. Vẽ Label ---
            for i, (x1, y1, x2, y2) in enumerate(coords):
                # Decode: (Type, Color) -> String Label
                c_str = decode_prediction(c_types[i], c_colors[i], prefix='c')
                h_str = decode_prediction(h_types[i], h_colors[i], prefix='h')
                
                # Logic cảnh báo: Nếu không mũ (h-none) -> Màu đỏ, ngược lại Xanh
                is_unsafe = (h_str == 'h-none') or (c_str == 'c-none') or (h_str == 'h-other')
                color = (0, 0, 255) if is_unsafe else (0, 255, 0)
                
                label_text = f"{c_str} | {h_str}"
                
                # Vẽ Box
                cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)
                
                # Vẽ Text
                (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.rectangle(frame_bgr, (x1, y1 - 25), (x1 + tw, y1), color, -1)
                cv2.putText(frame_bgr, label_text, (x1, y1 - 6), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        out.write(frame_bgr)
        pbar.update(1)

    cap.release()
    out.release()
    pbar.close()
    print(f"\n✅ Xong! Video lưu tại: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()