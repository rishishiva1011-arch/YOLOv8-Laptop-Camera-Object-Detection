# YOLOv8 Object Detection Using Laptop Camera

## Aim

To access the **laptop camera**, capture an image, and detect objects using **YOLOv8**.

## Requirements

* Anaconda
* Jupyter Notebook
* Laptop Camera

## Steps

1. Open **Jupyter Notebook** using Anaconda.
2. Access your **laptop camera** using OpenCV.
3. Wait for **5 seconds** and capture an image.
4. Display the captured image.
5. Apply **YOLOv8 object detection**.
6. Display the detected image with **bounding boxes and labels**.

## Algorithm

```text
Laptop Camera
      ↓
Capture Image
      ↓
Display Image
      ↓
YOLOv8 Detection
      ↓
Display Detected Objects
```

## Student Task

* Capture your own image using the laptop camera.
* Detect the objects present in the image.
* Display the final output.
* Perform the experiment with **3 different scenes**.

## Submission

* Jupyter Notebook (`.ipynb`)
* Original captured images
* YOLOv8 output images
* Screenshot of the final result

## GitHub Reference

https://github.com/ultralytics/ultralytics

## Program
```
import os
import time
import platform
from datetime import datetime

import cv2
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO

# Folders for the submission files
CAPTURE_DIR = "captured_images"   # original images from the camera
OUTPUT_DIR  = "yolo_output"       # YOLOv8 output images (with boxes + labels)
os.makedirs(CAPTURE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("OpenCV version:", cv2.__version__)
print("Folders ready:", CAPTURE_DIR, "|", OUTPUT_DIR)
```
```
def capture_image(scene_name, wait_seconds=5, camera_index=0):
    """Open the laptop camera, wait `wait_seconds`, capture a frame and save it."""
    # CAP_DSHOW makes the camera open faster/more reliably on Windows
    if platform.system() == "Windows":
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        raise RuntimeError(
            "Could not open the camera. Close other apps using it (Zoom/Teams), "
            "check camera permissions, or try camera_index=1."
        )

    print(f"Camera opened. Capturing '{scene_name}' in {wait_seconds} seconds - get ready!")
    start = time.time()
    last_printed = None
    frame = None

    while time.time() - start < wait_seconds:
        ok, f = cap.read()          # keep reading so the camera warms up
        if ok:
            frame = f
        remaining = int(wait_seconds - (time.time() - start)) + 1
        if remaining != last_printed:
            print(f"  {remaining}...")
            last_printed = remaining

    ok, f = cap.read()              # final capture
    if ok:
        frame = f
    cap.release()

    if frame is None:
        raise RuntimeError("Failed to capture a frame from the camera.")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(CAPTURE_DIR, f"{scene_name}_{stamp}.jpg")
    cv2.imwrite(path, frame)
    print("Image captured and saved to:", path)
    return path
```
```
def show_image(path, title="Image", figsize=(9, 6)):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)   # OpenCV uses BGR, matplotlib uses RGB
    plt.figure(figsize=figsize)
    plt.imshow(img)
    plt.title(title)
    plt.axis("off")
    plt.show()
```
```
model = YOLO("yolov8n.pt")
print("Model loaded. Can detect", len(model.names), "classes.")
```
```
def detect_objects(image_path, scene_name, conf=0.25):
    """Run YOLOv8 on an image, save the annotated result, return a detections table."""
    results = model(image_path, conf=conf)
    result = results[0]

    annotated_bgr = result.plot()                       # boxes + labels drawn (BGR)
    out_path = os.path.join(OUTPUT_DIR, f"{scene_name}_detected.jpg")
    cv2.imwrite(out_path, annotated_bgr)

    rows = []
    for box in result.boxes:
        rows.append({
            "Scene": scene_name,
            "Object": model.names[int(box.cls[0])],
            "Confidence": round(float(box.conf[0]), 2),
        })
    df = pd.DataFrame(rows, columns=["Scene", "Object", "Confidence"])
    return out_path, df


def run_experiment(scene_name, wait_seconds=5, conf=0.25):
    """Full pipeline: capture -> display -> detect -> display result."""
    # Capture
    img_path = capture_image(scene_name, wait_seconds)

    # Display original
    show_image(img_path, title=f"{scene_name}: Original captured image")

    # Detect
    out_path, df = detect_objects(img_path, scene_name, conf)

    # Display detected
    show_image(out_path, title=f"{scene_name}: YOLOv8 detection output")

    # Summary
    if df.empty:
        print("No objects detected. Try better lighting or move objects closer.")
    else:
        print("\nObjects detected:")
        print(df["Object"].value_counts().to_string())
        print()
        display(df)
    return img_path, out_path, df
```
```
#Experiment 1 - Scene 1
img1, out1, df1 = run_experiment("scene1")
```
```
#Experiment 2 - Scene 2
img2, out2, df2 = run_experiment("scene2")
```
```
#Experiment 3 - Scene 3
img3, out3, df3 = run_experiment("scene3")
```
```
#Final Output: all 3 scenes (original vs. detected)
pairs = [("Scene 1", img1, out1), ("Scene 2", img2, out2), ("Scene 3", img3, out3)]

fig, axes = plt.subplots(3, 2, figsize=(14, 16))
for row, (name, orig, det) in enumerate(pairs):
    for col, (path, label) in enumerate([(orig, "Original"), (det, "YOLOv8 Detection")]):
        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        axes[row][col].imshow(img)
        axes[row][col].set_title(f"{name} - {label}")
        axes[row][col].axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "final_result_all_scenes.png"), dpi=150)
plt.show()
print("Saved combined figure to", os.path.join(OUTPUT_DIR, "final_result_all_scenes.png"))
```

## Output


<img width="1629" height="1881" alt="image" src="https://github.com/user-attachments/assets/9887c3b7-50eb-430d-9cb1-90989f84cdca" />

