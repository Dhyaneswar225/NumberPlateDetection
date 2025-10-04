from flask import Flask, render_template, request, redirect, url_for
import os
from ultralytics import YOLO
import cv2
import easyocr
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Paths (relative to project root)
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'runs/detect/plate_detection/weights/best.pt')
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'web/static/uploads')
RESULTS_FOLDER = os.path.join(BASE_DIR, 'web/static/results')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULTS_FOLDER'] = RESULTS_FOLDER
app.config['ALLOWED_EXTENSIONS'] = {'jpg', 'jpeg', 'png'}

# Create directories if they don't exist
for folder in [UPLOAD_FOLDER, RESULTS_FOLDER]:
    if not os.path.exists(folder):
        os.makedirs(folder)

# Load YOLO model
model = YOLO(MODEL_PATH)

# Load EasyOCR reader
reader = easyocr.Reader(['en'])

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(upload_path)
            print(f"Saved upload to: {upload_path}")  # Debug log
            
            # Run detection and OCR
            bbox_image_path, cropped_image_path, plate_text = process_image(upload_path, filename)
            
            return render_template('index.html', 
                                   upload=True,
                                   original_image=url_for('static', filename=f'uploads/{filename}'),
                                   bbox_image=url_for('static', filename=f'results/{os.path.basename(bbox_image_path)}'),
                                   cropped_image=url_for('static', filename=f'results/{os.path.basename(cropped_image_path)}') if cropped_image_path else None,
                                   plate_text=plate_text)
    return render_template('index.html', upload=False)

def process_image(image_path, filename):
    # Run YOLO detection
    results = model(image_path)
    image = cv2.imread(image_path)
    if image is None:
        print(f"Failed to load image: {image_path}")  # Debug
        return image_path, None, "Error loading image"
    
    # Assume single plate; take first detection
    if len(results[0].boxes) > 0:
        box = results[0].boxes[0]
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = box.conf[0]
        
        # Validate coordinates
        if x1 < 0 or y1 < 0 or x2 > image.shape[1] or y2 > image.shape[0]:
            print(f"Invalid box coordinates: ({x1}, {y1}, {x2}, {y2}) for image {image.shape}")
            return image_path, None, "Invalid detection"
        
        # Draw bounding box
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, f"Conf: {conf:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Crop plate
        cropped = image[y1:y2, x1:x2]
        if cropped.size == 0:
            print("Cropped region is empty")
            return image_path, None, "No valid cropped region"
        
        # Save bbox and cropped images
        bbox_filename = f"{os.path.splitext(filename)[0]}_bbox.jpg"
        bbox_path = os.path.join(app.config['RESULTS_FOLDER'], bbox_filename)
        success = cv2.imwrite(bbox_path, image)
        if not success:
            print(f"Failed to save bbox to: {bbox_path}")
        
        cropped_filename = f"{os.path.splitext(filename)[0]}_cropped.jpg"
        cropped_path = os.path.join(app.config['RESULTS_FOLDER'], cropped_filename)
        success = cv2.imwrite(cropped_path, cropped)
        if not success:
            print(f"Failed to save cropped to: {cropped_path}")
        
        # OCR on cropped plate
        ocr_result = reader.readtext(cropped)
        plate_text = ' '.join([text for _, text, _ in ocr_result]) if ocr_result else "No text detected"
    else:
        bbox_path = image_path
        cropped_path = None
        plate_text = "No plate detected"
    
    return bbox_path, cropped_path, plate_text

if __name__ == '__main__':
    app.run(debug=True)