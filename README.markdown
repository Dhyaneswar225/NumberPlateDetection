# Number Plate Detection Web Application

This is a Flask-based web application that detects license plates in images using the YOLO (You Only Look Once) model and extracts the plate number using OCR (Optical Character Recognition). The application allows users to upload images, view detected plates with bounding boxes, and retrieve the recognized plate text.

## Features
- Detects license plates in uploaded images using a pre-trained YOLO model.
- Crops and displays the detected plate region.
- Extracts and displays the plate number using OCR.
- Provides a simple web interface built with Flask and Bootstrap.

## Prerequisites
- **Python 3.13** (or compatible version)
- **Required Libraries**:
  - `flask`
  - `ultralytics` (for YOLO)
  - `opencv-python` (for image processing)
  - OCR library (configured separately, see Installation)
- **YOLO Model**: Pre-trained `best.pt` file in `runs/detect/plate_detection/weights/`.

## Installation

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/NumberPlateDetection.git
cd NumberPlateDetection
```

### 2. Set Up a Virtual Environment (Optional but Recommended)
```bash
python -m venv venv
venv\Scripts\activate  # On Windows
```

### 3. Install Dependencies
```bash
pip install flask ultralytics opencv-python
```
- Install the OCR library separately based on your setup (refer to the application code for details).

### 4. Prepare the YOLO Model
- Ensure the pre-trained YOLO model file `best.pt` is placed in `runs/detect/plate_detection/weights/`.
- This model should be trained on your license plate dataset (e.g., using `train.py` with 800 images and 100 epochs).

### 5. Run the Application
```bash
python web/app.py
```
- Open your browser and go to `http://127.0.0.1:5000/`.

## Usage
1. **Upload an Image**:
   - Use the web interface to upload a `.jpg`, `.jpeg`, or `.png` image containing a license plate.
2. **View Results**:
   - The page will display:
     - The original image.
     - The image with a bounding box around the detected plate.
     - The cropped plate region (if detected).
     - The detected plate number (if OCR succeeds).
3. **Troubleshooting**:
   - If OCR fails, check the terminal for error messages and ensure the OCR setup is correct.

## Project Structure
```
NumberPlateDetection/
├── data/                  # Dataset and configuration
│   ├── raw/               # Original Kaggle dataset
│   │   └── large_license_plate/
│   │       ├── images/    # test/, train/, val/ with .jpg files
│   │       └── labels/    # test/, train/, val/ with .txt files
│   ├── subsampled_large_license_plate/  # Subsampled 1,000 images
│   │   ├── train/        # 800 images/labels
│   │   ├── val/          # 200 images/labels
│   ├── dataset.yaml      # YOLO config (points to subsampled data)
│   └── subsample_dataset.py  # Script to subsample dataset
├── src/                   # Source code
│   ├── train.py          # Main training script
│   └── detect.py         # Main inference script
├── models/                # Pre-trained model (yolo11n.pt)
├── runs/                  # Training outputs and YOLO models
│   └── detect/            # Experiment subdirs (e.g., plate_detection/)
│       └── plate_detection/
│           ├── weights/   # best.pt, last.pt, etc.
│           ├── results.csv  # Training metrics
│           └── train_batch*.jpg  # Sample predictions
├── web/                   # Web application files
│   ├── static/
│   │   ├── uploads/       # Uploaded images
│   │   └── results/       # Processed images (bbox, cropped)
│   ├── templates/
│   │   └── index.html     # Web interface template
│   └── app.py             # Main Flask application
├── requirements.txt       # Dependencies
└── README.md              # Project documentation
```
## Project Structure
![alt text](image-2.png)
![alt text](image-3.png) 
![alt text](image-4.png) 
![alt text](image-5.png)  

## Kaggle DataSet
https://www.kaggle.com/datasets/fareselmenshawii/large-license-plate-dataset 
You can download data set from above url.

## Subsampling
python data\subsample_dataset.py

## Train the model
python src/train.py 

## Test the model 
python src/detect.py

## Run the website
python web/app.py

## UI
![alt text](image.png)

## Output
![alt text](image-1.png)

## Troubleshooting
- **YOLO Detection Fails**:
  - Ensure `best.pt` is present and correctly trained.
  - Check terminal logs for "No plate detected" or invalid coordinates.
- **OCR Not Working**:
  - Verify the OCR library is installed and configured as per the application code.
  - Check terminal logs for setup or processing errors.
- **Broken Images**: Ensure write permissions for `web/static/uploads` and `web/static/results`.

## Contributing
Feel free to submit issues or pull requests on the GitHub repository.

## License
[MIT License] (or specify your preferred license)

## Acknowledgments
- YOLOv8 by Ultralytics for object detection.
- Flask and Bootstrap for the web framework and styling.