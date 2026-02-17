import cv2
import numpy as np

# Load YOLO
net = cv2.dnn.readNet(
    "model/yolov4-tiny.weights",
    "model/yolov4-tiny.cfg"
)

# Load class names
with open("labels/coco.names", "r") as f:
    classes = f.read().strip().split("\n")

# Load image
img = cv2.imread("images/test.jpg")
height, width = img.shape[:2]

# Create blob
blob = cv2.dnn.blobFromImage(
    img, 1/255.0, (416, 416), swapRB=True, crop=False
)
net.setInput(blob)

# Get output layers
layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]

# Forward pass
outputs = net.forward(output_layers)

# Process detections
boxes, confidences, class_ids = [], [], []

for output in outputs:
    for detection in output:
        scores = detection[5:]
        class_id = np.argmax(scores)
        confidence = scores[class_id]

        if confidence > 0.5:
            center_x = int(detection[0] * width)
            center_y = int(detection[1] * height)
            w = int(detection[2] * width)
            h = int(detection[3] * height)

            x = int(center_x - w / 2)
            y = int(center_y - h / 2)

            boxes.append([x, y, w, h])
            confidences.append(float(confidence))
            class_ids.append(class_id)

# Non-max suppression
indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

for i in indexes.flatten():
    x, y, w, h = boxes[i]
    label = classes[class_ids[i]]
    conf = confidences[i]

    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.putText(
        img, f"{label} {conf:.2f}",
        (x, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5, (0, 255, 0), 2
    )

cv2.imshow("Object Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
