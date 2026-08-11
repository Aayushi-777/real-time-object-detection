import cv2
import numpy as np

# Load YOLO model
net = cv2.dnn.readNet(
    "model/yolov4-tiny.weights",
    "model/yolov4-tiny.cfg"
)

# Load class labels
with open("labels/coco.names", "r") as f:
    classes = f.read().strip().split("\n")

# Open webcam (0 = default camera)
cap = cv2.VideoCapture("http://10.150.122.239:8080/video", cv2.CAP_FFMPEG)

if not cap.isOpened():
    print("ERROR: Cannot access webcam")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Reconnecting to phone camera...")
        cap.release()
        cap = cv2.VideoCapture("http://10.150.122.239:8080/video", cv2.CAP_FFMPEG)
        continue
    frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    height, width = frame.shape[:2]

    # Create blob (4-dimensional array conversion of the frame data)
    blob = cv2.dnn.blobFromImage(
        frame, 1/255.0, (320, 320), swapRB=True, crop=False
    )
    net.setInput(blob)

    # Get output layers
    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]

    # Forward pass
    outputs = net.forward(output_layers)

    boxes, confidences, class_ids = [], [], []

    for output in outputs:
        for detection in output:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]

            if confidence > 0.4:
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)

                x = int(center_x - w / 2)
                y = int(center_y - h / 2)

                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.4, 0.3)

    if len(indexes) > 0:
        for i in indexes.flatten():
            if class_ids[i] < len(classes):
                label = classes[class_ids[i]]
            else:
                label = "unknown"

            conf = confidences[i]
            x, y, w, h = boxes[i]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{label} {conf:.2f}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    cv2.imshow("Live Object Detection (Press Q to Quit)", frame)

    if cv2.waitKey(10) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
