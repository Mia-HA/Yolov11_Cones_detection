from ultralytics import YOLO

ONNX_MODEL = "/Users/haminhanh/yolov11_nano1216.onnx"
INPUT_VIDEO = "/Users/haminhanh/Downloads/test_video.mp4"

model = YOLO(ONNX_MODEL)

results = model.predict(
    source=INPUT_VIDEO,
    conf=0.25,
    imgsz=1216,
    save=True,
    stream=True
)

for r in results:
    pass

print("Done! Output saved in runs/detect/predict/")
