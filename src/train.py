from ultralytics import YOLO

model = YOLO("yolo11n.pt")  # Or "yolov8n.pt" if preferred

results = model.train(
    data="data/dataset.yaml",
    epochs=100,
    imgsz=640,
    batch=16,
    name="plate_detection"
)