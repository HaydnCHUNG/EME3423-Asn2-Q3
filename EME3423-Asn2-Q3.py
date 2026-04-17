import cv2
import numpy as np
import os

CONF_THRESHOLD = 0.4
NMS_THRESHOLD = 0.4

image_file = "img.png"
classes_file = "coco80.names"
cfg_file = "yolov3-608.cfg"
weights_file = "yolov3-608.weights"

if not os.path.exists(image_file):
    raise FileNotFoundError(f"Missing image file: {image_file}")
if not os.path.exists(classes_file):
    raise FileNotFoundError(f"Missing class names file: {classes_file}")
if not os.path.exists(cfg_file):
    raise FileNotFoundError(f"Missing config file: {cfg_file}")
if not os.path.exists(weights_file):
    raise FileNotFoundError(f"Missing weights file: {weights_file}")

with open(classes_file, "r") as f:
    class_names = f.read().splitlines()

net = cv2.dnn.readNetFromDarknet(cfg_file, weights_file)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

output_layer_names = net.getUnconnectedOutLayersNames()
font = cv2.FONT_HERSHEY_PLAIN
colors = np.random.uniform(0, 255, size=(len(class_names), 3))

img = cv2.imread(image_file)
if img is None:
    raise RuntimeError("Cannot read image file")

height, width = img.shape[:2]

blob = cv2.dnn.blobFromImage(
    img,
    1 / 255.0,
    (608, 608),
    (0, 0, 0),
    swapRB=True,
    crop=False
)
net.setInput(blob)

layer_outputs = net.forward(output_layer_names)

bboxes = []
confidences = []
class_ids = []

for output in layer_outputs:
    for detection in output:
        scores = detection[5:]
        class_id = int(np.argmax(scores))
        confidence = float(scores[class_id])

        if confidence > CONF_THRESHOLD:
            center_x = int(detection[0] * width)
            center_y = int(detection[1] * height)
            w = int(detection[2] * width)
            h = int(detection[3] * height)
            x = int(center_x - w / 2)
            y = int(center_y - h / 2)

            bboxes.append([x, y, w, h])
            confidences.append(confidence)
            class_ids.append(class_id)

indexes = cv2.dnn.NMSBoxes(bboxes, confidences, CONF_THRESHOLD, NMS_THRESHOLD)

if len(indexes) > 0:
    for idx in indexes:
        i = idx[0] if isinstance(idx, (list, tuple, np.ndarray)) else idx

        x, y, w, h = bboxes[i]
        label = class_names[class_ids[i]]
        confidence_text = f"{confidences[i]:.2f}"
        color = tuple(int(c) for c in colors[class_ids[i]])

        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            img,
            f"{label} {confidence_text}",
            (x, y - 10 if y > 20 else y + 20),
            font,
            2,
            (255, 255, 255),
            2
        )

cv2.imshow("EME3423 Q3 - Image with NMS", img)
cv2.imwrite("q3_result.png", img)
cv2.waitKey(0)
cv2.destroyAllWindows()