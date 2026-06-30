from ultralytics import YOLO

# Load the latest Ultralytics YOLO26 model
model = YOLO("yolo26/yolo26m.engine")

# Define classes: 0 (person), 1-7 (various vehicles)
target_classes = [0, 1, 2, 3, 4, 5, 6, 7]

results = model.predict(
    source="/home/pp/Desktop/anomalyResults/testVideos/4K_sample.mp4",
    imgsz=640,
    classes=target_classes,
    stream=True,
    show=True  # ✅ Automatically opens a window
)

# You must iterate through the generator to trigger processing
for r in results:
    pass

