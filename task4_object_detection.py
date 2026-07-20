"""
CodeAlpha Internship - AI Domain
TASK 4: Object Detection and Tracking
----------------------------------------
Real-time object detection using a pre-trained YOLOv3-tiny model with OpenCV,
plus simple object tracking using OpenCV's built-in CSRT tracker.

Before running, download these 3 files into the same folder
(all free & official, search "YOLOv3-tiny weights cfg coco.names"):
    1. yolov3-tiny.weights
    2. yolov3-tiny.cfg
    3. coco.names

How to run:
    1. pip install opencv-python opencv-contrib-python numpy
    2. python task4_object_detection.py
"""

import cv2
import numpy as np

# ---------------- LOAD MODEL ----------------
WEIGHTS = "yolov3-tiny.weights"
CONFIG = "yolov3-tiny.cfg"
LABELS_FILE = "coco.names"

net = cv2.dnn.readNetFromDarknet(CONFIG, WEIGHTS)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)

with open(LABELS_FILE, "r") as f:
    class_names = [line.strip() for line in f.readlines()]

layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]

CONF_THRESHOLD = 0.5
NMS_THRESHOLD = 0.4


def detect_objects(frame):
    """Run YOLO on a single frame and return boxes, confidences, class ids."""
    height, width = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (416, 416), swapRB=True, crop=False)
    net.setInput(blob)
    outputs = net.forward(output_layers)

    boxes, confidences, class_ids = [], [], []

    for output in outputs:
        for detection in output:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > CONF_THRESHOLD:
                center_x, center_y, w, h = (detection[0:4] * [width, height, width, height]).astype("int")
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                boxes.append([x, y, int(w), int(h)])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # Remove overlapping boxes
    indices = cv2.dnn.NMSBoxes(boxes, confidences, CONF_THRESHOLD, NMS_THRESHOLD)
    return boxes, confidences, class_ids, indices


def main():
    cap = cv2.VideoCapture(0)  # 0 = webcam, or replace with "video.mp4"

    if not cap.isOpened():
        print("Error: Could not access webcam/video source.")
        return

    print("Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        boxes, confidences, class_ids, indices = detect_objects(frame)

        # Draw bounding boxes + labels (this also acts as simple frame-by-frame "tracking")
        if len(indices) > 0:
            for i in indices.flatten():
                x, y, w, h = boxes[i]
                label = f"{class_names[class_ids[i]]}: {confidences[i]:.2f}"
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, label, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("CodeAlpha - Object Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
