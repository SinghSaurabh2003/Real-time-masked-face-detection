import os
import math
import time
import json
import cv2
import numpy as np
import tensorflow as tf
from sklearn import metrics
from sklearn.model_selection import KFold
from scipy import interpolate
import matplotlib.pyplot as plt

try:
    import face_alignment
    _HAS_FA = True
    _FA = face_alignment.FaceAlignment(face_alignment.LandmarksType._2D, flip_input=False, device="cpu")
except Exception:
    _HAS_FA = False
    _FA = None

try:
    import tensorflow_addons as tfa
    _HAS_TFA = True
except Exception:
    _HAS_TFA = False

gpus = tf.config.experimental.list_physical_devices("GPU")
if gpus:
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass

from inception_resnet_v1 import build_inception_resnet_v1

def read_pairs(pairs_filename):
    pairs = []
    with open(pairs_filename, "r") as f:
        lines = f.readlines()
    start = 1 if len(lines) > 0 and lines[0].strip().split()[0].isdigit() else 0
    for line in lines[start:]:
        parts = line.strip().split()
        if len(parts) in (3, 4):
            pairs.append(parts)
    return pairs

def add_extension(path):
    for ext in [".jpg", ".png"]:
        if os.path.exists(path + ext):
            return path + ext
    return None

def get_paths(lfw_dir, pairs):
    nrof_skipped_pairs = 0
    path_list, issame_list = [], []
    for pair in pairs:
        if len(pair) == 3:
            name = pair[0]
            path0 = add_extension(os.path.join(lfw_dir, name, f"{name}_{int(pair[1]):04d}"))
            path1 = add_extension(os.path.join(lfw_dir, name, f"{name}_{int(pair[2]):04d}"))
            issame = True
        else:
            name0, name1 = pair[0], pair[2]
            path0 = add_extension(os.path.join(lfw_dir, name0, f"{name0}_{int(pair[1]):04d}"))
            path1 = add_extension(os.path.join(lfw_dir, name1, f"{name1}_{int(pair[3]):04d}"))
            issame = False
        if path0 is None or path1 is None:
            nrof_skipped_pairs += 1
            continue
        path_list += (path0, path1)
        issame_list.append(issame)
    print(f"Using {len(issame_list)} valid pairs after skipping {nrof_skipped_pairs}.")
    return path_list, issame_list


class NormDense(tf.keras.layers.Layer):
    def __init__(self, in_features, out_classes, **kwargs):
        super().__init__(**kwargs)
        self.in_features = in_features
        self.out_classes = out_classes

    def build(self, input_shape):
        self.w = self.add_weight(
            name="norm_dense_w",
            shape=(self.in_features, self.out_classes),
            initializer="random_normal",
            trainable=True,
        )

    def call(self, inputs):
        norm_w = tf.nn.l2_normalize(self.w, axis=0)
        return tf.matmul(inputs, norm_w)

def arcloss_logits(embeddings, cos_theta, labels, m1=1.0, m2=0.2, m3=0.3, s=64.0):
    cos_theta = tf.clip_by_value(cos_theta, -1.0 + 1e-7, 1.0 - 1e-7)
    theta = tf.acos(cos_theta)
    mask = tf.one_hot(labels, depth=tf.shape(cos_theta)[-1], dtype=tf.float32)
    pi = tf.constant(math.pi, dtype=tf.float32)
    cond = tf.less(theta * m1 + m3, pi)
    cos_m = tf.cos(theta * m1 + m3)
    cos_m = tf.where(cond, cos_m - m2 * mask, cos_theta)
    return cos_m * s


def overlay_mask(img_bgr, mask_png, mouth_box):
    if mouth_box is None:
        return img_bgr
    x_min, x_max, y_min, y_max, (w, h) = mouth_box
    try:
        mask = cv2.imread(mask_png, cv2.IMREAD_UNCHANGED)
        if mask is None or mask.shape[2] != 4:
            return img_bgr
        mask = cv2.resize(mask, (w, h))
        rgb, alpha = mask[:, :, :3], mask[:, :, 3:] / 255.0
        roi = img_bgr[y_min:y_max, x_min:x_max]
        blended = roi * (1 - alpha) + rgb * alpha
        img_bgr[y_min:y_max, x_min:x_max] = blended.astype(np.uint8)
    except Exception:
        pass
    return img_bgr

def detect_mouth(img):
    if _HAS_FA and _FA is not None:
        try:
            lm = _FA.get_landmarks(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if lm is None or len(lm) == 0:
                return None
            pts = lm[0][48:68]
            x_min, x_max = int(np.min(pts[:, 0])), int(np.max(pts[:, 0]))
            y_min, y_max = int(np.min(pts[:, 1])), int(np.max(pts[:, 1]))
            w, h = x_max - x_min, y_max - y_min
            return x_min, x_max, y_min, y_max, (w, h)
        except Exception:
            return None
    h, w = img.shape[:2]
    return int(w * 0.25), int(w * 0.75), int(h * 0.55), int(h * 0.85), (int(w * 0.5), int(h * 0.3))


class Facenet:
    def __init__(self, para):
        train_img_dir = para["train_img_dir"]
        test_img_dir = para.get("test_img_dir", None)
        mask_img_dir = para.get("mask_img_dir", "./mask_img")

        first_dir = train_img_dir[0] if isinstance(train_img_dir, list) else train_img_dir
        label_dict = self._get_label_dict(first_dir)
        self.train_paths, self.train_labels = self._get_paths_labels(first_dir, label_dict)
        self.label_dict = label_dict
        self.class_num = len(label_dict)
        self.test_img_dir = test_img_dir
        self.mask_files = [f.path for f in os.scandir(mask_img_dir) if f.name.endswith(".png")]
        print(f"Loaded {len(self.train_paths)} samples from {self.class_num} classes.")
        self.model = None
        self.save_dir = None
        self.model_input_shape = None

    def _get_label_dict(self, img_dir):
        d = {}
        for i, sub in enumerate(sorted(os.listdir(img_dir))):
            if os.path.isdir(os.path.join(img_dir, sub)):
                d[sub] = i
        return d

    def _get_paths_labels(self, img_dir, label_dict):
        paths, labels = [], []
        for name, idx in label_dict.items():
            p = os.path.join(img_dir, name)
            for f in sorted(os.listdir(p)):
                if f.lower().endswith((".jpg", ".png", ".jpeg")):
                    paths.append(os.path.join(p, f))
                    labels.append(idx)
        idx = np.random.permutation(len(paths))
        return np.array(paths)[idx], np.array(labels)[idx]

    def model_init(self, para):
        self.model_input_shape = tuple(para["model_shape"][1:])
        self.save_dir = para["save_dir"]
        os.makedirs(self.save_dir, exist_ok=True)
        embed_length = para["embed_length"]

        self.model = build_inception_resnet_v1(
            input_shape=self.model_input_shape,
            bottleneck_layer_size=embed_length,
            num_classes=self.class_num
        )

        optimizer = tf.keras.optimizers.Adam(learning_rate=para["learning_rate"])
        self.model.compile(optimizer=optimizer,
                           loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                           metrics=["accuracy"])
        dummy = tf.random.uniform((1, *self.model_input_shape))
        _ = self.model(dummy, training=False)
        print("Model initialized.")

    def _tf_preprocess_map_fn(self, path, label, process_dict=None):
        img = tf.io.read_file(path)
        img = tf.image.decode_image(img, channels=3)
        img = tf.image.convert_image_dtype(img, tf.float32)
        H, W = self.model_input_shape[:2]

        if process_dict:
            if process_dict.get("rdm_flip"): img = tf.image.random_flip_left_right(img)
            if process_dict.get("rdm_br"):
                delta = tf.random.uniform([], -0.2, 0.2); img = tf.clip_by_value(img + delta, 0, 1)
            if process_dict.get("rdm_crop"):
                scale = tf.random.uniform([], 0.9, 1.0)
                new_h = tf.cast(scale * tf.cast(tf.shape(img)[0], tf.float32), tf.int32)
                new_w = tf.cast(scale * tf.cast(tf.shape(img)[1], tf.float32), tf.int32)
                img = tf.image.random_crop(img, size=[new_h, new_w, 3])
            if process_dict.get("rdm_angle") and _HAS_TFA:
                angle = tf.random.uniform([], -15, 15) * math.pi / 180.0
                img = tfa.image.rotate(img, angle, interpolation="BILINEAR")
            if process_dict.get("rdm_noise"):
                img += tf.random.normal(tf.shape(img), 0, 0.03); img = tf.clip_by_value(img, 0, 1)
        img = tf.image.resize(img, [H, W])
        return img, label

    def train(self, para):
        epochs = para.get("epochs", 10)
        batch_size = para.get("batch_size", 64)
        process_dict = para.get("process_dict", {})
        aug_times = para.get("aug_times", 1)
        save_every_n = para.get("save_every_n", 5)
        monitor_metric = para.get("monitor", "accuracy")

        ds = tf.data.Dataset.from_tensor_slices((self.train_paths, self.train_labels))
        ds = ds.shuffle(len(self.train_paths))
        ds = ds.map(lambda p, l: self._tf_preprocess_map_fn(p, l, process_dict), num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        if aug_times > 1: ds = ds.repeat(aug_times)

        ckpt_best = os.path.join(self.save_dir, "facenet_best.keras")
        epoch_dir = os.path.join(self.save_dir, "output_epochs"); os.makedirs(epoch_dir, exist_ok=True)

        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(ckpt_best, save_best_only=True, monitor=monitor_metric, mode="max"),
            tf.keras.callbacks.ReduceLROnPlateau(monitor=monitor_metric, factor=0.5, patience=3),
            tf.keras.callbacks.LambdaCallback(on_epoch_end=lambda e, l: self._on_epoch_end(e, save_every_n))
        ]

        start = time.time()
        history = self.model.fit(ds, epochs=epochs, callbacks=callbacks, verbose=1)
        end = time.time()

        self.model.save(os.path.join(self.save_dir, "facenet_final.keras"))
        self.model.save(os.path.join(self.save_dir, "facenet_final_saved"), save_format="tf")
        with open(os.path.join(self.save_dir, "train_log.json"), "w") as f:
            json.dump(history.history, f, indent=2)
        print(f"Training complete in {end-start:.2f}s")

    def _on_epoch_end(self, epoch, save_every_n):
        if (epoch + 1) % save_every_n == 0:
            snap = os.path.join(self.save_dir, f"output_epochs/facenet_epoch{epoch+1}.keras")
            self.model.save(snap, include_optimizer=True)
            print(f"Saved: {snap}")
            if self.test_img_dir:
                pairs_path = os.path.join(self.test_img_dir, "pairs.txt")
                if os.path.exists(pairs_path):
                    self.evaluate_on_lfw(self.test_img_dir, pairs_path, batch_size=32)

    def evaluate_on_lfw(self, lfw_dir, pairs_path, batch_size=32, distance_metric="l2"):
        pairs = read_pairs(pairs_path)
        paths, same = get_paths(lfw_dir, pairs)
        same = np.array(same)
        embeds = []
        for i in range(0, len(paths), batch_size):
            batch = [tf.image.resize(tf.cast(tf.image.decode_image(tf.io.read_file(p), 3), tf.float32)/255.0,
                                     self.model_input_shape[:2]) for p in paths[i:i+batch_size]]
            batch = tf.stack(batch)
            out = self.model(batch, training=False)
            emb = out[1].numpy() if isinstance(out, (list, tuple)) else out.numpy()
            embeds.append(emb)
        embeds = np.vstack(embeds)
        tpr, fpr, acc = evaluate_embeddings(embeds, same)
        auc = metrics.auc(fpr, tpr)
        print(f"LFW Accuracy={np.mean(acc):.5f} AUC={auc:.5f}")

if __name__ == "__main__":
    train_dir = [r"C:\Users\imshu\Documents\Sufiyan Project Files\casia-images-face-aligned"]
    test_dir = r"C:\Users\imshu\Documents\Sufiyan Project Files\LFW dataset\lfw_funneled"
    para = {"train_img_dir": train_dir, "test_img_dir": test_dir, "mask_img_dir": r"C:\Users\imshu\Documents\Sufiyan Project Files\Dataset with Facial masks\[proj]Create+a+dataset+with+facial+masks\mask_img"}
    cls = Facenet(para)

    para_init = {"model_shape": [None, 112, 112, 3], "infer_method": "inception_resnet_v1",
                 "loss_method": "arc_loss", "opti_method": "adam", "learning_rate": 1e-5,
                 "save_dir": r"C:\Users\imshu\Documents\Sufiyan Project Files\Final Model Epoch versions\Testing model",
                 "embed_length": 512}
    cls.model_init(para_init)

    process_dict = {"rdm_flip": True, "rdm_br": True, "rdm_crop": True, "rdm_angle": True, "rdm_noise": True, "rdm_mask": True}
    para_train = {"epochs": 1, "batch_size": 64, "aug_times": 1, "process_dict": process_dict,
                  "save_every_n": 5}
    cls.train(para_train)
