# YOLOv4-Tiny Object Detection using OpenCV

## 1. Project Overview

This project implements real-time and image-based object detection using **YOLOv4-Tiny** and **OpenCV**. It uses a pre-trained YOLOv4-Tiny model trained on the COCO dataset to detect and classify multiple objects.

The project supports two modes of object detection:

- **Real-Time Object Detection:** Captures live video from a phone camera using an IP camera URL and performs object detection on each frame.
- **Image-Based Object Detection:** Loads a static image from the project directory and detects objects present in it.

Detected objects are highlighted with bounding boxes, class labels, and confidence scores.

## 2. Technologies Used

- Python
- OpenCV (`cv2`)
- NumPy
- YOLOv4-Tiny
- COCO Dataset

## 3. Project Structure

```text
YOLO-Object-Detection/
│
├── model/
│   ├── yolov4-tiny.weights
│   └── yolov4-tiny.cfg
│
├── labels/
│   └── coco.names
│
├── images/
│   └── test.jpg
│
├── realtime_detection.py
├── image_detection.py
└── README.md
```

## 4. Model Details

The project uses YOLOv4-Tiny, a lightweight version of the YOLO (You Only Look Once) object detection architecture.

The model consists of:

- `yolov4-tiny.cfg`: Contains the neural network architecture and configuration.
- `yolov4-tiny.weights`: Contains the pre-trained model weights.
- `coco.names`: Contains the names of the 80 object classes supported by the COCO dataset.

YOLO performs object detection in a single forward pass, making it suitable for real-time applications.

## 5. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd YOLO-Object-Detection
```

### Step 2: Install Dependencies

```bash
pip install opencv-python numpy
```

### Step 3: Download Model Files

Ensure that the following files are available:

- `yolov4-tiny.cfg`
- `yolov4-tiny.weights`
- `coco.names`

Place them inside their respective directories as shown in the project structure.

## 6. Implementation

### A. Real-Time Object Detection

**File:** `realtime_detection.py`

This script captures live video from a phone camera using an IP camera stream and performs object detection continuously.

**Working:**

1. Loads the YOLOv4-Tiny configuration and weights.
2. Reads the COCO class labels.
3. Connects to the phone camera using its IP camera streaming URL.
4. Captures video frames continuously.
5. Rotates the frames to the required orientation.
6. Converts each frame into a blob using `cv2.dnn.blobFromImage()`.
7. Passes the blob through the YOLO network.
8. Extracts object class IDs, confidence scores, and bounding box coordinates.
9. Applies Non-Maximum Suppression (NMS) to remove overlapping detections.
10. Draws bounding boxes and displays object labels with confidence scores.
11. Displays the processed video until the user presses `Q`.

**Run the script:**

```bash
python realtime_detection.py
```

**Note:** Update the IP camera URL in the script according to your phone's IP address and streaming configuration.

Example:

```python
cap = cv2.VideoCapture(
    "http://YOUR_PHONE_IP:8080/video",
    cv2.CAP_FFMPEG
)
```

### B. Image-Based Object Detection

**File:** `image_detection.py`

This script detects objects in a static image.

**Working:**

1. Loads the YOLOv4-Tiny model and COCO class labels.
2. Reads an input image using `cv2.imread()`.
3. Extracts the image height and width.
4. Converts the image into a blob of size 416 × 416.
5. Passes the blob through the YOLO network.
6. Extracts object class IDs, confidence scores, and bounding box coordinates.
7. Filters detections based on a confidence threshold of 0.5.
8. Applies Non-Maximum Suppression to eliminate duplicate bounding boxes.
9. Draws bounding boxes around detected objects.
10. Displays the object name and confidence score.
11. Shows the final processed image in an OpenCV window.

**Run the script:**

```bash
python image_detection.py
```

**Note:** Ensure that the input image is available at:

```text
images/test.jpg
```

You can replace `test.jpg` with another image by modifying the image path in the script.

## 7. Object Detection Pipeline

Both scripts follow the same fundamental YOLO object detection pipeline:

```text
Input (Image / Video Frame)
          |
          v
    Preprocessing
          |
          v
     Blob Creation
          |
          v
     YOLOv4-Tiny
      Inference
          |
          v
   Detection Extraction
          |
          v
 Confidence Thresholding
          |
          v
 Non-Maximum Suppression
          |
          v
 Bounding Box Generation
          |
          v
  Object Classification
          |
          v
    Final Output
```

## 8. Important Parameters

| Parameter | Real-Time Detection | Image Detection |
|---|---|---|
| Model | YOLOv4-Tiny | YOLOv4-Tiny |
| Input size | 320 × 320 | 416 × 416 |
| Confidence threshold | 0.4 | 0.5 |
| NMS threshold | 0.3 | 0.4 |
| Input source | IP camera stream | Static image |
| Output | Live video | Processed image |

## 9. Key OpenCV Functions Used

| Function | Purpose |
|---|---|
| `cv2.dnn.readNet()` | Loads the YOLO model |
| `cv2.VideoCapture()` | Captures live video |
| `cv2.imread()` | Reads an image |
| `cv2.dnn.blobFromImage()` | Preprocesses input frames/images |
| `net.setInput()` | Sets the input blob |
| `net.forward()` | Performs forward inference |
| `cv2.dnn.NMSBoxes()` | Removes overlapping detections |
| `cv2.rectangle()` | Draws bounding boxes |
| `cv2.putText()` | Displays object labels and confidence |
| `cv2.imshow()` | Displays detection results |

## 10. Features

- Real-time object detection using an IP camera.
- Object detection from static images.
- Detection of 80 COCO object categories.
- Bounding box visualization.
- Confidence score display.
- Non-Maximum Suppression to reduce duplicate detections.
- Lightweight YOLOv4-Tiny architecture for faster inference.

## 11. Applications

- Smart surveillance systems.
- Real-time object monitoring.
- Traffic and vehicle detection.
- Automated security systems.
- Object recognition in images.
- Computer vision-based applications.

## 12. Conclusion

This project demonstrates the implementation of object detection using YOLOv4-Tiny and OpenCV. By supporting both live video streams and static images, it provides a simple demonstration of real-time and image-based computer vision applications. The lightweight YOLOv4-Tiny model enables efficient object detection while maintaining reasonable detection accuracy.
