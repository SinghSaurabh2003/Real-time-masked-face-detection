import os
import cv2
import time
import numpy as np
import tensorflow as tf
import joblib
from face_alignment import FaceMaskDetection
from tools import model_restore_from_pb

FROZEN_PB = r"C:\Users\imshu\Documents\Sufiyan Project Files\Training skills - 2\trained_weights\facenet_frozen_clean.pb"
PKL_PATH = r"C:\Users\imshu\Documents\Sufiyan Project Files\Transfer learning\Classifier\face_classifier.pkl"
REF_DIR = r"C:\Users\imshu\Documents\Sufiyan Project Files\Sufiyan photos\Sufiyan aligned photos"

FACE_MASK_MODEL = r"face_mask_detection.pb"
NODE_DICT = {
    'input': 'input:0',
    'keep_prob': 'keep_prob:0',
    'phase_train': 'phase_train:0',
    'embeddings': 'embeddings:0'
}

PROB_THRESHOLD = 0.6
MARGIN = 40
STABILITY_FRAMES = 4
TRACK_DIST_THRESH = 100
BATCH_SIZE = 32

last_seen = {}

def preprocess(img, size=(112, 112)):
    img = cv2.resize(img, size)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(np.float32) / 255.0


def build_reference_embeddings(sess, tf_dict, dataset_dir):
    tf_input = tf_dict['input']
    tf_embeddings = tf_dict['embeddings']
    feed_dict = {}
    if 'phase_train' in tf_dict:
        feed_dict[tf_dict['phase_train']] = False
    if 'keep_prob' in tf_dict:
        feed_dict[tf_dict['keep_prob']] = 1.0
        print("[INFO] keep_prob found — feeding 1.0 (no dropout)")

    img_exts = {'jpg', 'jpeg', 'png', 'bmp'}
    paths = []
    for root, _, files in os.walk(dataset_dir):
        for f in files:
            if f.split('.')[-1].lower() in img_exts:
                paths.append(os.path.join(root, f))

    if not paths:
        raise RuntimeError(f"No reference images found in {dataset_dir}")

    print(f"[INFO] Found {len(paths)} reference images.")
    return paths


def assign_face_id(face_center, last_seen):
    min_dist, matched_id = float("inf"), None
    for face_id, data in last_seen.items():
        prev_center = data["center"]
        dist = np.hypot(prev_center[0] - face_center[0], prev_center[1] - face_center[1])
        if dist < min_dist:
            min_dist, matched_id = dist, face_id
    if matched_id is None or min_dist > TRACK_DIST_THRESH:
        matched_id = len(last_seen)
        last_seen[matched_id] = {"center": face_center, "label": "Unknown", "count": 0, "fade": 0.0}
    else:
        last_seen[matched_id]["center"] = face_center
    return matched_id


def main():
    print("[INFO] Loading FaceMask model...")
    fmd = FaceMaskDetection(FACE_MASK_MODEL, MARGIN, GPU_ratio=None)

    print("[INFO] Loading FaceNet graph...")
    sess, tf_dict = model_restore_from_pb(FROZEN_PB, NODE_DICT, GPU_ratio=None)
    tf_input = tf_dict['input']
    tf_embeddings = tf_dict['embeddings']

    print("[INFO] Loading classifier...")
    clf, class_names = joblib.load(PKL_PATH)
    print(f"[INFO] Classes: {class_names}")

    _ = build_reference_embeddings(sess, tf_dict, REF_DIR)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Camera not accessible")

    frame_count = 0
    FPS = "loading"

    while cap.isOpened():
        ret, img = cap.read()
        if not ret:
            break

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_rgb = img_rgb.astype(np.float32) / 255.0
        img_fd = cv2.resize(img_rgb, fmd.img_size)
        img_fd = np.expand_dims(img_fd, axis=0)

        bboxes, re_confidence, re_classes, re_mask_id = fmd.inference(img_fd, img.shape[0], img.shape[1])

        any_unknown = False

        for num, bbox in enumerate(bboxes):
            confi = round(re_confidence[num], 2)
            class_id = re_mask_id[num]
            color = (0, 255, 0) if class_id == 0 else (0, 0, 255)
            mask_label = "Mask" if class_id == 0 else "No Mask"

            face = img[bbox[1]:bbox[1]+bbox[3], bbox[0]:bbox[0]+bbox[2]]
            if face.size == 0:
                continue

            face_pre = preprocess(face)
            face_pre = np.expand_dims(face_pre, axis=0)
            feed_dict = {tf_input: face_pre}

            if 'phase_train' in tf_dict:
                feed_dict[tf_dict['phase_train']] = False
            if 'keep_prob' in tf_dict:
                feed_dict[tf_dict['keep_prob']] = 1.0

            emb_face = sess.run(tf_embeddings, feed_dict=feed_dict)
            probs = clf.predict_proba(emb_face)[0]
            best_label_idx = np.argmax(probs)
            best_prob = probs[best_label_idx]

            predicted_name = class_names[best_label_idx] if best_prob >= PROB_THRESHOLD else "Unknown"
            if predicted_name == "Unknown":
                any_unknown = True

            face_center = (bbox[0] + bbox[2] // 2, bbox[1] + bbox[3] // 2)
            face_id = assign_face_id(face_center, last_seen)
            data = last_seen[face_id]

            if predicted_name != data["label"]:
                data["label"] = predicted_name
                data["count"] = 0
            else:
                data["count"] += 1

            if data["count"] >= STABILITY_FRAMES:
                name = data["label"]
                data["fade"] = min(data["fade"] + 0.15, 1.0)
            else:
                name = "Unknown"
                data["fade"] = max(data["fade"] - 0.15, 0.0)

            cv2.rectangle(img, (bbox[0], bbox[1]), (bbox[0]+bbox[2], bbox[1]+bbox[3]), color, 2)
            display_text = f"{mask_label} - {name}"
            (text_w, text_h), _ = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            overlay = img.copy()
            bg_color = tuple(int(c * 0.6) for c in color)
            cv2.rectangle(overlay, (bbox[0], bbox[1]-text_h-10),
                          (bbox[0]+text_w+10, bbox[1]), bg_color, -1)
            cv2.addWeighted(overlay, data["fade"], img, 1-data["fade"], 0, img)
            cv2.putText(img, display_text, (bbox[0]+5, bbox[1]-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)


        cv2.imshow("Multi-Person Recognition (Stable)", img)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    sess.close()

if __name__ == "__main__":
    main()
