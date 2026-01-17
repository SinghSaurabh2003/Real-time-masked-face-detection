import os
import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN
from PIL import Image

# --- PARAMETERS ---
SOURCE_DIR = r"C:\Users\imshu\Documents\Sufiyan Project Files\Sufiyan photos"
# SOURCE_DIR = r"C:\Users\imshu\Documents\Sufiyan Project Files\casia-images"
# OUTPUT_DIR = r"C:\Users\imshu\Documents\Sufiyan Project Files\casia-images-face-aligned"
OUTPUT_DIR = r"C:\Users\imshu\Documents\Sufiyan Project Files\Sufiyan photos\Sufiyan aligned photos"
TARGET_SIZE = 160  # final image size (width=height)
MARGIN_RATIO = 0.1  # 10% dynamic margin

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Initialize MTCNN
mtcnn = MTCNN(keep_all=False, device='cuda' if torch.cuda.is_available() else 'cpu')

# --- FUNCTION TO CROP WITH DYNAMIC MARGIN ---
def crop_face_dynamic_margin(img, box, margin_ratio=0.1):
    x1, y1, x2, y2 = map(int, box)
    w, h = x2 - x1, y2 - y1

    margin_x = int(w * margin_ratio)
    margin_y = int(h * margin_ratio)

    x1_new = max(x1 - margin_x, 0)
    y1_new = max(y1 - margin_y, 0)
    x2_new = min(x2 + margin_x, img.shape[1])
    y2_new = min(y2 + margin_y, img.shape[0])

    face_crop = img[y1_new:y2_new, x1_new:x2_new]
    return face_crop

# --- FUNCTION TO RESIZE WITH ASPECT RATIO ---
def resize_with_aspect_ratio(image, target_size=160):
    h, w = image.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (new_w, new_h))

    # Pad to square if needed
    top = (target_size - new_h) // 2
    bottom = target_size - new_h - top
    left = (target_size - new_w) // 2
    right = target_size - new_w - left
    resized_square = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                        borderType=cv2.BORDER_CONSTANT, value=[0,0,0])
    return resized_square

# --- PROCESS IMAGES ---
for class_name in sorted(os.listdir(SOURCE_DIR), key=lambda x: int(x) if x.isdigit() else x):
    class_path = os.path.join(SOURCE_DIR, class_name)
    if not os.path.isdir(class_path):
        continue

    output_class_dir = os.path.join(OUTPUT_DIR, class_name)
    os.makedirs(output_class_dir, exist_ok=True)

    for img_name in os.listdir(class_path):
        img_path = os.path.join(class_path, img_name)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Failed to read: {img_path}")
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Detect face
        box, _ = mtcnn.detect(img_rgb)
        if box is None:
            print(f"No face detected: {img_path}")
            continue

        face_crop = crop_face_dynamic_margin(img_rgb, box[0], MARGIN_RATIO)
        face_resized = resize_with_aspect_ratio(face_crop, TARGET_SIZE)

        # Convert back to BGR for saving
        face_bgr = cv2.cvtColor(face_resized, cv2.COLOR_RGB2BGR)

        # Save as PNG
        save_name = os.path.splitext(img_name)[0] + ".png"
        save_path = os.path.join(output_class_dir, save_name)
        cv2.imwrite(save_path, face_bgr)
        print(f"Processed: {img_path}")


print("All done!")
