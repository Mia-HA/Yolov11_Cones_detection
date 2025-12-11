from ultralytics import YOLO

model = YOLO("yolov11_nano1216.pt") 

metrics = model.val(
    data="dataset.yaml", 
    split="test",           # Chỉ định chạy trên tập test
    imgsz=1216,             # Giữ nguyên kích thước đầu vào mà mô hình đã được huấn luyện
    batch=16,
    device="mps"            # Khuyến nghị dùng "mps" (chip Apple Silicon) hoặc "0" (GPU NVIDIA) nếu có
)

print(f"mAP50-95 (Test Set): {metrics.box.map}")