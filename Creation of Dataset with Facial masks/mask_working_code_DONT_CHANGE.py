import os, cv2, random
import numpy as np
import torch
import face_alignment

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())


def detect_mask_region(img, fa_detector):
    preds = fa_detector.get_landmarks(img)
    if preds is None or len(preds) == 0:
        return None

    landmarks = preds[0]

    # Key points
    chin = landmarks[8]               # bottom of face
    nose = landmarks[33]              # bottom of nose bridge
    left_cheek = landmarks[3]
    right_cheek = landmarks[13]
    mouth_top = np.mean(landmarks[50:53], axis=0)
    mouth_bottom = np.mean(landmarks[65:68], axis=0)

    # Define rough region covering nose + mouth + cheeks
    x_min = int(min(left_cheek[0], mouth_bottom[0]) - 15)
    x_max = int(max(right_cheek[0], mouth_bottom[0]) + 15)
    y_min = int(nose[1] - (mouth_top[1] - nose[1]) * 1.2)
    y_max = int(chin[1] + (chin[1] - mouth_bottom[1]) * 0.3)

    # Clamp
    x_min = max(x_min, 0)
    y_min = max(y_min, 0)
    x_max = min(x_max, img.shape[1])
    y_max = min(y_max, img.shape[0])

    return (x_min, y_min, x_max, y_max)


def overlay_mask(img, mask_img, region):
    x_min, y_min, x_max, y_max = region
    width, height = x_max - x_min, y_max - y_min

    if width <= 0 or height <= 0:
        print(f"Skipping invalid region: width={width}, height={height}")
        return img

    if width < 20 or height < 20:
        return img

    mask_resized = cv2.resize(mask_img, (width, height), interpolation=cv2.INTER_AREA)

    if mask_resized.shape[2] == 4:
        mask_bgr = mask_resized[:, :, :3]
        mask_alpha = mask_resized[:, :, 3]
    else:
        mask_bgr = mask_resized
        mask_alpha = np.ones((height, width), dtype=np.uint8) * 255

    mask_alpha = cv2.GaussianBlur(mask_alpha, (7, 7), 0)
    mask_alpha = mask_alpha.astype(float) / 255.0

    # Crop if region goes out of image
    y_max = min(y_max, img.shape[0])
    x_max = min(x_max, img.shape[1])
    roi = img[y_min:y_max, x_min:x_max]
    mask_bgr = mask_bgr[:roi.shape[0], :roi.shape[1]]
    mask_alpha = mask_alpha[:roi.shape[0], :roi.shape[1]]

    # Blend
    for c in range(3):
        roi[:, :, c] = (
                roi[:, :, c] * (1 - mask_alpha) + mask_bgr[:, :, c] * mask_alpha
        )

    img[y_min:y_max, x_min:x_max] = roi
    return img

def mask_wearing(root_dir, output_dir=None, dataset_range=None):
    mask_img_dir = r"C:\Users\imshu\Documents\Sufiyan Project Files\Dataset with Facial masks\[proj]Create+a+dataset+with+facial+masks\mask_img"
    img_format = {'png', 'jpg', 'jpeg'}

    mask_files = [file.path for file in os.scandir(mask_img_dir) if file.name.lower().endswith('.png')]
    if len(mask_files) == 0:
        print("Error: no mask PNG images in", mask_img_dir)
        return

    # Collect and sort numerically
    dirs = [obj.path for obj in os.scandir(root_dir) if obj.is_dir()]
    dirs.sort(key=lambda x: int(os.path.basename(x)) if os.path.basename(x).isdigit() else x)

    if len(dirs) == 0:
        print("No subfolders in", root_dir)
        return

    print("Total class number:", len(dirs))
    if dataset_range:
        dirs = dirs[dataset_range[0]:dataset_range[1]]
        print(f"Working classes: {dataset_range[0]} to {dataset_range[1]}")
    else:
        print("Working classes: All")

    if output_dir is None:
        output_dir = os.path.join(root_dir, "img_wear_mask")
    os.makedirs(output_dir, exist_ok=True)

    sub_dir_dict = {os.path.basename(d): os.path.join(output_dir, os.path.basename(d)) for d in dirs}
    for d in sub_dir_dict.values():
        os.makedirs(d, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    fa_detector = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device=device)

    for dir_path in dirs:
        dir_name = os.path.basename(dir_path)
        files = [f.path for f in os.scandir(dir_path) if f.name.split(".")[-1].lower() in img_format]
        if len(files) == 0:
            print("No images in", dir_path)
            continue

        print(f"\nProcessing class folder: {dir_name} ({len(files)} images)")

        for path in files:
            img = cv2.imread(path)
            if img is None:
                print("Read failed:", path)
                continue

            region = detect_mask_region(img, fa_detector)
            if region is None:
                continue

            mask_path = random.choice(mask_files)
            mask_img = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)

            result_img = overlay_mask(img, mask_img, region)

            new_filename = os.path.join(sub_dir_dict[dir_name], os.path.basename(path))
            cv2.imwrite(new_filename, result_img)

    print("\nMask overlay complete! All images saved to:", output_dir)


if __name__ == "__main__":
    root_dir = r"C:\Users\imshu\Documents\Sufiyan Project Files\Mask dataset testing\Input"
    output_dir = r"C:\Users\imshu\Documents\Sufiyan Project Files\Mask dataset testing\mask working code dont change output"
    mask_wearing(root_dir, output_dir=output_dir)
