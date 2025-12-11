from ultralytics import YOLO
import pandas as pd
import os

# --- CẤU HÌNH ---
# Danh sách các mô hình cần so sánh
MODELS = {
    "Baseline (Default .pt)": "/Users/haminhanh/yolov11_nano1216.pt",
    "ONNX (Exported)":        "/Users/haminhanh/yolov11_nano1216.onnx",
    "Pruned (Cắt tỉa 30%)":   "/Users/haminhanh/yolov11_nano1216_pruned.pt" 
}

DATA_CONFIG = "/Users/haminhanh/dataset.yaml"
IMG_SIZE = 1216
# ----------------

def main():
    results_list = []

    print(f"📊 BẮT ĐẦU SO SÁNH ĐỘ CHÍNH XÁC TRÊN {len(MODELS)} MÔ HÌNH...\n")

    for name, model_path in MODELS.items():
        print(f"👉 Đang kiểm tra: {name}...")
        
        if not os.path.exists(model_path):
            print(f"❌ Lỗi: Không tìm thấy file {model_path}. Bỏ qua.")
            results_list.append({
                "Model": name,
                "mAP50-95": "N/A",
                "mAP50": "N/A",
                "Speed (ms)": "N/A"
            })
            continue

        try:
            # Tải mô hình
            # Lưu ý: Với ONNX, task phải được chỉ định rõ là 'detect' nếu chưa tự nhận diện
            model = YOLO(model_path, task='detect')
            
            # Chạy Validation (Đánh giá)
            # split='val': Dùng tập validation để đánh giá
            # plots=False: Tắt vẽ biểu đồ để chạy nhanh hơn
            metrics = model.val(
                data=DATA_CONFIG,
                imgsz=IMG_SIZE,
                split='val', 
                plots=False,
                verbose=False,
                device='cpu' # Dùng CPU để công bằng nếu so sánh với ONNX trên Mac
            )
            
            # Thu thập kết quả
            map50_95 = metrics.box.map    # mAP 50-95 (Quan trọng nhất)
            map50 = metrics.box.map50     # mAP 50
            
            # Lấy tốc độ suy luận trung bình (Inference time only)
            speed = metrics.speed['inference']

            results_list.append({
                "Model": name,
                "mAP50-95": round(map50_95, 4),
                "mAP50": round(map50, 4),
                "Speed (ms)": round(speed, 2)
            })
            print(f"   ✅ Hoàn tất. mAP50-95: {map50_95:.4f}\n")

        except Exception as e:
            print(f"   ❌ Lỗi khi đánh giá: {e}\n")
            results_list.append({
                "Model": name,
                "Status": "Failed"
            })

    # --- IN KẾT QUẢ SO SÁNH ---
    print("\n" + "="*60)
    print("🏆 BẢNG XẾP HẠNG KẾT QUẢ (Càng cao càng tốt)")
    print("="*60)
    
    df = pd.DataFrame(results_list)
    # Sắp xếp theo mAP50-95 giảm dần
    if "mAP50-95" in df.columns and df["mAP50-95"].dtype != object:
         df = df.sort_values(by="mAP50-95", ascending=False)
    
    print(df.to_string(index=False))
    print("="*60)
    
    print("\n💡 PHÂN TÍCH NHANH:")
    print("- Nếu Pruned mAP giảm quá nhiều (>0.05) so với Baseline -> Cần Train lại (Fine-tune).")
    print("- ONNX thường có mAP tương đương Baseline (nếu không nén INT8).")
    print("- Speed (Tốc độ) ở đây chỉ là tham khảo trên tập Val, test thực tế trên video sẽ chính xác hơn.")

if __name__ == "__main__":
    main()