import cv2
from ultralytics import YOLO
import matplotlib.pyplot as plt

# Load trained model
model = YOLO("./runs/detect/plate_detection/weights/best.pt")  # Relative path to model

# Load image
image_path = "./data/raw/large_license_plate/images/test/0ee91c4938b6e7ee.jpg"  # Relative path to image

# Run inference
results = model(image_path)

# Process results
image = cv2.imread(image_path)  # Load image for drawing
for result in results:
    boxes = result.boxes  # Bounding boxes
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])  # Coordinates
        conf = box.conf[0]  # Confidence
        if conf > 0.5:  # Threshold
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Green box
            cv2.putText(image, f"Plate: {conf:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

# Display and save
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title('Detected Number Plate')
plt.show()
cv2.imwrite('detected.jpg', image)