import os
import json
import time
import math
import cv2
import numpy as np
import tensorflow as tf

from sklearn import metrics
from sklearn.model_selection import KFold
from scipy import interpolate
import matplotlib.pyplot as plt

# Attempt to import tensorflow_addons for rotation if available
try:
    import tensorflow_addons as tfa
    _HAS_TFA = True
except Exception:
    _HAS_TFA = False

# -----------------------------------------------------------------------------
# GPU config
# -----------------------------------------------------------------------------
gpus = tf.config.experimental.list_physical_devices("GPU")
if gpus:
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass

# -----------------------------------------------------------------------------
# Model building imports (your TF2 model definitions must be in the PYTHONPATH)
# - build_inception_resnet_v1
# - build_inception_resnet_v1_reduction
# -----------------------------------------------------------------------------
# User must have these modules (from the modernized code you already used)
from inception_resnet_v1 import build_inception_resnet_v1
from inception_resnet_v1_reduction import build_inception_resnet_v1_reduction


class LFWEvalCallback(tf.keras.callbacks.Callback):
    def __init__(self, model_class, lfw_dir, pairs_path, batch_size=32, interval=5, distance_metric="l2"):
        super().__init__()
        self.model_class = model_class
        self.lfw_dir = lfw_dir
        self.pairs_path = pairs_path
        self.batch_size = batch_size
        self.interval = interval
        self.distance_metric = distance_metric

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.interval == 0:
            print(f"\n🔍 Running LFW evaluation at epoch {epoch + 1}...")
            self.model_class.evaluate_on_lfw(
                self.lfw_dir, self.pairs_path, batch_size=self.batch_size, distance_metric=self.distance_metric
            )


# -----------------------------------------------------------------------------
# NormDense layer and arc loss
# -----------------------------------------------------------------------------
class NormDense(tf.keras.layers.Layer):
    def __init__(self, in_features, out_classes, output_name=None, **kwargs):
        super().__init__(**kwargs)
        self.in_features = in_features
        self.out_classes = out_classes
        self.output_name = output_name

    def build(self, input_shape):
        self.w = self.add_weight(
            name="norm_dense_w",
            shape=(self.in_features, self.out_classes),
            initializer="random_normal",
            trainable=True,
        )

    def call(self, inputs):
        norm_w = tf.nn.l2_normalize(self.w, axis=0)
        x = tf.matmul(inputs, norm_w, name=self.output_name)
        return x

def arcloss_logits(embeddings, prelogit, labels, m1=1.0, m2=0.35, m3=0.0, s=16.0):
    """
    Ported arc-like transform from your TF1 code. Returns logits.
    embeddings: (batch, feat)
    prelogit: classification logits before transformation (cosine-like)
    labels: int32 labels shape (batch,)
    """
    # compute norms
    embeddings = tf.nn.l2_normalize(embeddings, axis=1)
    norm_x = tf.norm(embeddings, axis=1, keepdims=True)  # (batch,1)
    # create cos_theta: prelogit / norm_x
    # cos_theta = prelogit / norm_x  # broadcasting
    # numerical safety
    cos_theta = prelogit / (norm_x + 1e-6)
    cos_theta = tf.clip_by_value(cos_theta, -1.0 + 1e-7, 1.0 - 1e-7)
    tf.debugging.check_numerics(cos_theta, "NaN in cos_theta")

    theta = tf.acos(cos_theta)
    mask = tf.one_hot(labels, depth=tf.shape(prelogit)[-1], dtype=tf.float32)
    zeros = tf.zeros_like(mask)
    cond = tf.where(tf.greater(theta * m1 + m3, math.pi), zeros, mask)
    cond = tf.cast(cond, tf.bool)
    m1_theta_plus_m3 = tf.where(cond, theta * m1 + m3, theta)
    cos_m = tf.cos(m1_theta_plus_m3)
    prelogits = tf.where(cond, cos_m - m2, cos_m) * s
    return prelogits

# -----------------------------------------------------------------------------
# LFW utilities (read pairs, get_paths, evaluate)
# -----------------------------------------------------------------------------
def read_pairs(pairs_filename):
    pairs = []
    with open(pairs_filename, "r") as f:
        lines = f.readlines()
    # skip header if exists (first token is integer)
    start = 1 if len(lines) > 0 and lines[0].strip().split()[0].isdigit() else 0
    for line in lines[start:]:
        parts = line.strip().split()
        if len(parts) in (3, 4):
            pairs.append(parts)
        else:
            # ignore malformed
            continue
    return pairs

def add_extension(path):
    if os.path.exists(path + ".jpg"):
        return path + ".jpg"
    if os.path.exists(path + ".png"):
        return path + ".png"
    return None

def get_paths(lfw_dir, pairs):
    nrof_skipped_pairs = 0
    path_list = []
    issame_list = []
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
    print(f"✅ Using {len(issame_list)} valid pairs after skipping {nrof_skipped_pairs} missing ones.")
    return path_list, issame_list

def evaluate_embeddings(embeddings, actual_issame, nrof_folds=10, distance_metric=0):
    # embeddings is (N, feat) where N is number of images (pairs*2)
    # compute emb1 and emb2
    embeddings1 = embeddings[0::2]
    embeddings2 = embeddings[1::2]
    thresholds = np.arange(0, 4, 0.01)
    tpr, fpr, accuracy = calculate_roc(thresholds, embeddings1, embeddings2, np.array(actual_issame), nrof_folds=nrof_folds, distance_metric=distance_metric)
    thresholds2 = np.arange(0, 4, 0.001)
    val, val_std, far = calculate_val(thresholds2, embeddings1, embeddings2, np.array(actual_issame), 1e-3, nrof_folds=nrof_folds, distance_metric=distance_metric)
    return tpr, fpr, accuracy, val, val_std, far

def calculate_roc(thresholds, embeddings1, embeddings2, actual_issame, nrof_folds=10, distance_metric=0):
    assert embeddings1.shape[0] == embeddings2.shape[0]
    nrof_pairs = min(len(actual_issame), embeddings1.shape[0])
    k_fold = KFold(n_splits=nrof_folds, shuffle=False)
    tprs = np.zeros((nrof_folds, len(thresholds)))
    fprs = np.zeros((nrof_folds, len(thresholds)))
    accuracy = np.zeros(nrof_folds)
    indices = np.arange(nrof_pairs)
    for fold_idx, (train_set, test_set) in enumerate(k_fold.split(indices)):
        if False:
            mean = 0.0
        else:
            mean = 0.0
        dist = _distance(embeddings1 - mean, embeddings2 - mean, distance_metric)
        # choose best threshold on train_set
        acc_train = np.zeros(len(thresholds))
        for threshold_idx, thr in enumerate(thresholds):
            _, _, acc_train[threshold_idx] = calculate_accuracy(thr, dist[train_set], actual_issame[train_set])
        best_thresh_idx = np.argmax(acc_train)
        for threshold_idx, thr in enumerate(thresholds):
            tprs[fold_idx, threshold_idx], fprs[fold_idx, threshold_idx], _ = calculate_accuracy(thr, dist[test_set], actual_issame[test_set])
        _, _, accuracy[fold_idx] = calculate_accuracy(thresholds[best_thresh_idx], dist[test_set], actual_issame[test_set])
    return np.mean(tprs, axis=0), np.mean(fprs, axis=0), accuracy

def calculate_val(thresholds, embeddings1, embeddings2, actual_issame, far_target, nrof_folds=10, distance_metric=0):
    assert embeddings1.shape[0] == embeddings2.shape[0]
    nrof_pairs = min(len(actual_issame), embeddings1.shape[0])
    k_fold = KFold(n_splits=nrof_folds, shuffle=False)
    val = np.zeros(nrof_folds)
    far = np.zeros(nrof_folds)
    indices = np.arange(nrof_pairs)
    for fold_idx, (train_set, test_set) in enumerate(k_fold.split(indices)):
        if False:
            mean = 0.0
        else:
            mean = 0.0
        dist = _distance(embeddings1 - mean, embeddings2 - mean, distance_metric)
        far_train = np.zeros(len(thresholds))
        for threshold_idx, thr in enumerate(thresholds):
            _, far_train[threshold_idx] = calculate_val_far(thr, dist[train_set], actual_issame[train_set])
        if np.max(far_train) >= far_target:
            # f = interpolate.interp1d(far_train, thresholds, kind="slinear", fill_value="extrapolate")
            # threshold = f(far_target)

            # Deduplicate far_train to avoid interpolation error
            far_train_unique, unique_indices = np.unique(far_train, return_index=True)
            thresholds_unique = thresholds[unique_indices]
            # Ensure they are sorted by FAR
            sorted_indices = np.argsort(far_train_unique)
            far_train_unique = far_train_unique[sorted_indices]
            thresholds_unique = thresholds_unique[sorted_indices]
            # Now safely interpolate
            if len(far_train_unique) > 1:
                f = interpolate.interp1d(far_train_unique, thresholds_unique, kind="slinear", fill_value="extrapolate")
                threshold = float(f(far_target))
            else:
                threshold = float(thresholds_unique[0])
        else:
            threshold = 0.0
        val[fold_idx], far[fold_idx] = calculate_val_far(threshold, dist[test_set], actual_issame[test_set])
    val_mean = np.mean(val)
    far_mean = np.mean(far)
    val_std = np.std(val)
    return val_mean, val_std, far_mean

def _distance(emb1, emb2, metric=0):
    if metric == 0:
        diff = emb1 - emb2
        return np.sum(np.square(diff), axis=1)
    else:
        dot = np.sum(emb1 * emb2, axis=1)
        norm = np.linalg.norm(emb1, axis=1) * np.linalg.norm(emb2, axis=1)
        sim = dot / (norm + 1e-8)
        return np.arccos(np.clip(sim, -1.0, 1.0)) / math.pi

def calculate_accuracy(threshold, dist, actual_issame):
    predict_issame = dist < threshold
    tp = np.sum(np.logical_and(predict_issame, actual_issame))
    fp = np.sum(np.logical_and(predict_issame, np.logical_not(actual_issame)))
    tn = np.sum(np.logical_and(np.logical_not(predict_issame), np.logical_not(actual_issame)))
    fn = np.sum(np.logical_and(np.logical_not(predict_issame), actual_issame))
    tpr = 0.0 if (tp + fn == 0) else float(tp) / float(tp + fn)
    fpr = 0.0 if (fp + tn == 0) else float(fp) / float(fp + tn)
    acc = float(tp + tn) / dist.size
    return tpr, fpr, acc

def calculate_val_far(threshold, dist, actual_issame):
    predict_issame = dist < threshold
    true_accept = np.sum(np.logical_and(predict_issame, actual_issame))
    false_accept = np.sum(np.logical_and(predict_issame, np.logical_not(actual_issame)))
    n_same = np.sum(actual_issame)
    n_diff = np.sum(np.logical_not(actual_issame))
    val = 0.0 if n_same == 0 else float(true_accept) / float(n_same)
    far = 0.0 if n_diff == 0 else float(false_accept) / float(n_diff)
    return val, far

# -----------------------------------------------------------------------------
# The Unified TF2 Facenet class
# -----------------------------------------------------------------------------
class FacenetTF2Unified:
    def __init__(self, para_dict):
        train_img_dir = para_dict["train_img_dir"]
        test_img_dir = para_dict.get("test_img_dir", None)
        label_dict = para_dict.get("label_dict", None)
        # build label dict from first folder if not provided
        label_dict = self._get_label_dict(train_img_dir[0]) if label_dict is None else label_dict
        train_paths, train_labels = [], []
        for img_dir in train_img_dir:
            p, l = self._get_paths_labels(img_dir, label_dict)
            train_paths += list(p)
            train_labels += list(l)
        self.label_dict = label_dict
        self.class_num = len(label_dict)
        self.train_paths = np.array(train_paths)
        self.train_labels = np.array(train_labels)
        self.test_img_dir = test_img_dir
        self.saved_history = {}
        print(f"✅ Loaded {len(train_paths)} training images across {self.class_num} classes.")

        # --- Sanity check: make sure labels and dataset match ---
        unique_labels = np.unique(self.train_labels)
        print(f"🧠 Sanity Check: {len(unique_labels)} unique labels for {len(self.train_paths)} images")
        print(f"👉 Label range: {np.min(unique_labels)} to {np.max(unique_labels)}")
        if len(unique_labels) != self.class_num:
            print("⚠️ Warning: Number of label IDs doesn't match number of class folders.")

    # -------------------------------------------------------------------------
    # model_init
    # -------------------------------------------------------------------------
    def model_init(self, para_dict):
        infer_method = para_dict["infer_method"]
        embed_length = para_dict["embed_length"]
        learning_rate = para_dict["learning_rate"]
        loss_method = para_dict["loss_method"]
        opti_method = para_dict["opti_method"]
        save_dir = para_dict["save_dir"]
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        input_shape = tuple(para_dict["model_shape"][1:])
        # build model (must return [logits, embeddings])
        if infer_method == "inception_resnet_v1":
            # self.model = build_inception_resnet_v1(input_shape=input_shape, bottleneck_layer_size=embed_length)
            self.model = build_inception_resnet_v1(input_shape=input_shape, bottleneck_layer_size=embed_length, num_classes=self.class_num)
        elif infer_method == "inception_resnet_v1_reduction":
            self.model = build_inception_resnet_v1_reduction(input_shape=input_shape, bottleneck_layer_size=embed_length)
        else:
            raise ValueError("Unsupported infer_method.")

        # optimizer
        if opti_method == "adam":
            # optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0)
            optimizer = tf.keras.optimizers.Adam(learning_rate=1e-5, clipnorm=1.0)
        elif opti_method == "sgd":
            optimizer = tf.keras.optimizers.SGD(learning_rate, momentum=0.9)
        else:
            raise ValueError("Unsupported optimizer.")

        # --- SAFE LOSS WRAPPER ---
        def safe_loss_fn(y_true, y_pred):
            # Clamp logits to avoid exp overflow or log(0)
            y_pred = tf.clip_by_value(y_pred, -15.0, 15.0)
            return tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred, from_logits=True)

        compile_loss = {"logits": safe_loss_fn}
        metrics_map = {"logits": ["accuracy"]}

        # loss selection
        if loss_method == "cross_entropy":
            loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
            metrics_map = {"logits": ["accuracy"]}
            compile_loss = {"logits": loss_fn}
        elif loss_method == "arc_loss":
            # For arc_loss we don't compile with something special; instead we will compute logits in training step.
            # We'll set a dummy loss for compilation and we'll override in custom training loop if needed.
            loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
            compile_loss = {"logits": loss_fn}
            metrics_map = {"logits": ["accuracy"]}
        else:
            raise ValueError("Unsupported loss.")

        self.loss_method = loss_method
        self.class_num = self.class_num
        # compile
        self.model.compile(optimizer=optimizer, loss=compile_loss, metrics=metrics_map)

        # dry run to build metrics
        dummy = tf.random.uniform((1, *input_shape))
        _ = self.model(dummy, training=False)

        print("🧠 Model outputs:", [o.name for o in self.model.outputs])
        print("🧠 Compiled metrics container:", self.model.compiled_metrics)
        self.model.summary()

    # -------------------------------------------------------------------------
    # Helper: tf.data preprocessing (with augmentations) or cv2 loader
    # -------------------------------------------------------------------------
    def _tf_preprocess_map_fn(self, path, label, process_dict=None):
        # returns image (H,W,3) and label

        img = tf.io.read_file(path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.convert_image_dtype(img, tf.float32)
        target_h, target_w = self.model.input_shape[1], self.model.input_shape[2]

        if process_dict is not None:
            # --- Random horizontal flip
            if process_dict.get("rdm_flip", False):
                img = tf.image.random_flip_left_right(img)

            # --- Random brightness (moderate)
            if process_dict.get("rdm_br", False):
                delta = tf.random.uniform([], -0.2, 0.2)  # small variation
                img = tf.clip_by_value(img + delta, 0.0, 1.0)

            # --- Random crop (90% - 100%)
            if process_dict.get("rdm_crop", False):
                scale = tf.random.uniform([], 0.9, 1.0)
                new_h = tf.cast(scale * tf.cast(tf.shape(img)[0], tf.float32), tf.int32)
                new_w = tf.cast(scale * tf.cast(tf.shape(img)[1], tf.float32), tf.int32)
                img = tf.image.random_crop(img, size=[new_h, new_w, 3])
                img = tf.image.resize(img, [target_h, target_w])

            # --- Random rotation (gentle)
            if process_dict.get("rdm_angle", False):
                if _HAS_TFA:
                    angle_deg = tf.random.uniform([], -15, 15)  # reduced to ±15°
                    angle_rad = angle_deg * math.pi / 180.0
                    img = tfa.image.rotate(img, angles=angle_rad, interpolation="BILINEAR")
                else:
                    # skip rotation if tfa unavailable
                    pass

            # --- Random Gaussian noise (natural look)
            if process_dict.get("rdm_noise", False):
                def _add_gaussian_noise(img_np):
                    noise = np.random.normal(0, 0.03, img_np.shape).astype(np.float32)
                    img_np = np.clip(img_np + noise, 0.0, 1.0)
                    return img_np

                img = tf.py_function(_add_gaussian_noise, [img], tf.float32)
                img.set_shape([target_h, target_w, 3])

        # final resize if needed
        img = tf.image.resize(img, [target_h, target_w])
        return img, label


    def get_4D_data(self, paths, img_shape, process_dict=None):
        # CV2-based loader replicating your original TF1 behaviour (returns numpy array)
        re_array = []
        processing_enable = isinstance(process_dict, dict) and any(process_dict.values())
        target_h, target_w = img_shape[0], img_shape[1]
        if processing_enable:
            height_rdm_crop = int(target_h * 1.15)
            width_rdm_crop = int(target_w * 1.15)
            y_range = height_rdm_crop - target_h
            x_range = width_rdm_crop - target_w
            flip_list = [1, 0]
        for path in paths:
            img = cv2.imread(path)
            if img is None:
                print("read failed:", path)
                continue
            if processing_enable:
                if process_dict.get("rdm_crop"):
                    img = cv2.resize(img, (width_rdm_crop, height_rdm_crop))
                    x_start = np.random.randint(0, x_range + 1) if x_range > 0 else 0
                    y_start = np.random.randint(0, y_range + 1) if y_range > 0 else 0
                    img = img[y_start:y_start + target_h, x_start:x_start + target_w, :]
                if process_dict.get("rdm_br"):
                    mean_br = np.mean(img)
                    br_factor = np.random.uniform(mean_br * 0.7, mean_br * 1.3)
                    img = np.clip(img / (mean_br + 1e-8) * br_factor, 0, 255).astype(np.uint8)
                if process_dict.get("rdm_flip"):
                    if np.random.choice([0, 1]) == 1:
                        img = cv2.flip(img, 1)
                if process_dict.get("rdm_noise"):
                    uniform_noise = np.empty((img.shape[0], img.shape[1]), dtype=np.uint8)
                    cv2.randu(uniform_noise, 0, 255)
                    ret, impulse_noise = cv2.threshold(uniform_noise, 230, 255, cv2.THRESH_BINARY_INV)
                    img = cv2.bitwise_and(img, img, mask=impulse_noise)
                if process_dict.get("rdm_angle"):
                    angle = np.random.randint(-60, 60)
                    h, w = img.shape[:2]
                    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
                    img = cv2.warpAffine(img, M, (w, h))
            img = cv2.resize(img, (target_w, target_h))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = img.astype(np.float32) / 255.0
            re_array.append(img)
        return np.array(re_array, dtype=np.float32)

    # -------------------------------------------------------------------------
    # Training method
    # - supports:
    #   - use_tf_data: True (fast, uses tf.data + augmentations) OR
    #                  False (legacy cv2 loader used inside training loop)
    # -------------------------------------------------------------------------
    def train(self, para_dict):
        epochs = para_dict["epochs"]
        batch_size = para_dict["batch_size"]
        ratio = para_dict.get("ratio", 1.0)
        process_dict = para_dict.get("process_dict", None)
        use_tf_data = para_dict.get("use_tf_data", True)
        monitor_metric = para_dict.get("monitor", "logits_accuracy")  # metric to save best model

        # select subset if ratio < 1
        if ratio < 1.0:
            img_quantity = int(len(self.train_paths) * ratio)
            train_paths = self.train_paths[:img_quantity]
            train_labels = self.train_labels[:img_quantity]
        else:
            train_paths = self.train_paths
            train_labels = self.train_labels

        # --- Sanity check before training: model output health --- debugging can be removed later
        print("\n🧩 Running diagnostic forward pass on a small batch...")
        sample_paths = train_paths[:8]
        sample_labels = train_labels[:8]

        # Use the same preprocessing pipeline
        sample_ds = tf.data.Dataset.from_tensor_slices((sample_paths, sample_labels))
        sample_ds = sample_ds.map(lambda p, l: self._tf_preprocess_map_fn(p, l, process_dict),
                                  num_parallel_calls=tf.data.AUTOTUNE)
        sample_imgs, _ = next(iter(sample_ds.batch(8)))

        outs = self.model(sample_imgs, training=False)
        if isinstance(outs, (list, tuple)):
            for i, o in enumerate(outs):
                print(f"⚙️ Output {i}: mean={tf.reduce_mean(o).numpy():.4f}, "
                      f"min={tf.reduce_min(o).numpy():.4f}, max={tf.reduce_max(o).numpy():.4f}")
        else:
            print(f"⚙️ Output: mean={tf.reduce_mean(outs).numpy():.4f}, "
                  f"min={tf.reduce_min(outs).numpy():.4f}, max={tf.reduce_max(outs).numpy():.4f}")
        # remove till here as it is for debugging
        print(f"🚀 Training on {len(train_paths)} images (ratio={ratio}) - use_tf_data={use_tf_data}")

        ckpt_path = os.path.join(self.save_dir, "facenet_tf2_ckpt.keras")
        if os.path.exists(ckpt_path):
            print(f"🔁 Resuming from previous checkpoint: {ckpt_path}")
            self.model = tf.keras.models.load_model(ckpt_path)
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(
                filepath=ckpt_path,
                save_best_only=True,
                monitor=monitor_metric,
                mode="max",
                verbose=1,
                save_weights_only=False
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor=monitor_metric,  # same as ModelCheckpoint
                patience=8,  # stop if no improvement for 9 epochs
                restore_best_weights=True,  # reload best weights automatically
                verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor=monitor_metric,
                factor=0.5,                  # halve LR each time accuracy stalls
                patience=4,                  # after 3 stagnant epochs
                verbose=1,
                min_lr=1e-6
            )
        ]
        pairs_path = os.path.join(self.test_img_dir, "pairs.txt")
        callbacks.append(LFWEvalCallback(self, self.test_img_dir, pairs_path, interval=5))

        history = None
        if use_tf_data:
            ds = tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
            ds = ds.shuffle(buffer_size=len(train_paths))
            map_fn = lambda p, l: self._tf_preprocess_map_fn(p, l, process_dict)
            ds = ds.map(map_fn, num_parallel_calls=tf.data.AUTOTUNE)
            ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

            # debug_augment = para_dict.get("debug_augment", False)
            # if debug_augment:
            #     print("🔍 Debug mode: Visualizing augmented samples...")
            #     import matplotlib.pyplot as plt
            #     import cv2
            #
            #     os.makedirs(os.path.join(self.save_dir, "debug_augmented"), exist_ok=True)
            #
            #     for imgs, labels in ds.take(1):
            #         imgs_np = imgs.numpy()
            #         labels_np = labels.numpy()
            #         for i in range(min(5, len(imgs_np))):
            #             plt.subplot(1, 5, i + 1)
            #             plt.imshow(imgs_np[i])
            #             plt.title(str(labels_np[i]))
            #             plt.axis("off")
            #
            #             # Save images to disk for manual inspection
            #             img_bgr = cv2.cvtColor((imgs_np[i] * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            #             save_path = os.path.join(self.save_dir, "debug_augmented", f"augmented_{i}.jpg")
            #             cv2.imwrite(save_path, img_bgr)
            #
            #         plt.suptitle("Sample Augmented Images (Debug Mode)")
            #         plt.show()
            #
            #     print(f"✅ Saved 5 augmented samples to {os.path.join(self.save_dir, 'debug_augmented')}")

            start = time.time()
            history = self.model.fit(ds, epochs=epochs, callbacks=callbacks, verbose=1)
            end = time.time()
        else:
            # legacy loop using CV2 loader
            steps_per_epoch = math.ceil(len(train_paths) / batch_size)
            train_loss_list = []
            train_acc_list = []
            opt = self.model.optimizer
            loss_fn = list(self.model.loss.values())[0]  # logits loss
            metric_obj = tf.keras.metrics.SparseCategoricalAccuracy()
            start = time.time()
            for epoch in range(epochs):
                # shuffle
                idx = np.random.permutation(len(train_paths))
                train_paths = train_paths[idx]
                train_labels = train_labels[idx]
                epoch_loss = 0.0
                metric_obj.reset_states()
                for step in range(steps_per_epoch):
                    s = step * batch_size
                    e = min(s + batch_size, len(train_paths))
                    batch_paths = train_paths[s:e]
                    batch_labels = train_labels[s:e]
                    batch_x = self.get_4D_data(batch_paths, self.model.input_shape[1:3], process_dict=process_dict)
                    # forward + backward
                    with tf.GradientTape() as tape:
                        outputs = self.model(batch_x, training=True)
                        logits = outputs[0]
                        # if arc loss configured, compute special logits
                        if self.loss_method == "arc_loss":
                            # compute prelogit using NormDense
                            in_feat = logits.shape[-1]
                            # For arc path we expect embeddings available at outputs[1]
                            emb = outputs[1]
                            norm_dense = NormDense(emb.shape[-1], self.class_num)
                            prelogit = norm_dense(emb)
                            logits_for_loss = arcloss_logits(emb, prelogit, tf.convert_to_tensor(batch_labels, dtype=tf.int32))
                        else:
                            logits_for_loss = logits
                        loss_value = loss_fn(tf.convert_to_tensor(batch_labels), logits_for_loss)
                    grads = tape.gradient(loss_value, self.model.trainable_variables)
                    opt.apply_gradients(zip(grads, self.model.trainable_variables))
                    # update metric
                    metric_obj.update_state(batch_labels, logits)
                    epoch_loss += float(loss_value)
                epoch_loss /= steps_per_epoch
                epoch_acc = float(metric_obj.result().numpy())
                train_loss_list.append(epoch_loss)
                train_acc_list.append(epoch_acc)
                print(f"[legacy] Epoch {epoch+1}/{epochs} loss={epoch_loss:.4f}, acc={epoch_acc:.4f}")
                # manually checkpoint
                self.model.save(ckpt_path, include_optimizer=True, save_format="keras")
            end = time.time()
            # synthesize history-like dict
            history = {"loss": train_loss_list, "logits_accuracy": train_acc_list}

        # save history
        # log_path = os.path.join(self.save_dir, "train_log.json")
        # with open(log_path, "w") as f:
        #     if hasattr(history, "history"):
        #         json.dump(history.history, f, indent=2)
        #     else:
        #         json.dump(history, f, indent=2)
        # print(f"✅ Training complete in {end-start:.2f} sec")
        # print(f"📦 Model saved to: {ckpt_path}")
        # print(f"📄 Training log saved to: {log_path}")

        # --- Helper: convert all float32/ndarray to plain float/list ---
        def _to_serializable(obj):
            if isinstance(obj, (np.float32, np.float64)):
                return float(obj)
            if isinstance(obj, (np.ndarray, list, tuple)):
                return [float(x) for x in obj]
            if isinstance(obj, (tf.Tensor,)):
                return float(obj.numpy())
            return obj

        # save history safely
        log_path = os.path.join(self.save_dir, "train_log.json")
        with open(log_path, "w") as f:
            if hasattr(history, "history"):
                hist_data = {k: [_to_serializable(vv) for vv in v] for k, v in history.history.items()}
            else:
                hist_data = {k: _to_serializable(v) for k, v in history.items()}
            json.dump(hist_data, f, indent=2)

        print(f"✅ Training complete in {end - start:.2f} sec")
        print(f"📦 Model saved to: {ckpt_path}")
        print(f"📄 Training log saved to: {log_path}")

        # ensure savedmodel export (SavedModel folder containing saved_model.pb)
        saved_model_dir = os.path.join(self.save_dir, "saved_model")
        self.model.save(saved_model_dir, include_optimizer=False, save_format="tf")
        print(f"📦 SavedModel exported to: {saved_model_dir}")

    # -------------------------------------------------------------------------
    # Evaluate on LFW
    # -------------------------------------------------------------------------
    def evaluate_on_lfw(self, lfw_dir, pairs_path, batch_size=32, distance_metric="l2"):
        # load best model if not in memory
        ckpt_path = os.path.join(self.save_dir, "facenet_tf2_ckpt.keras")
        if not hasattr(self, "model") or self.model is None:
            print(f"📦 Loading model from {ckpt_path}")
            self.model = tf.keras.models.load_model(ckpt_path)
        pairs = read_pairs(pairs_path)
        paths, actual_issame = get_paths(lfw_dir, pairs)
        actual_issame = np.array(actual_issame)
        if len(paths) == 0:
            print("❌ No valid LFW pairs found. Aborting evaluation.")
            return
        # compute embeddings in batches
        embeddings_list = []
        for i in range(0, len(paths), batch_size):
            batch_paths = paths[i:i+batch_size]
            imgs = []
            for p in batch_paths:
                img = tf.io.read_file(p)
                img = tf.image.decode_jpeg(img, channels=3)
                img = tf.image.resize(img, self.model.input_shape[1:3])
                img = tf.cast(img, tf.float32) / 255.0
                imgs.append(img)
            imgs = tf.stack(imgs, axis=0)
            outs = self.model(imgs, training=False)
            emb = outs[1].numpy()
            embeddings_list.append(emb)
        embeddings = np.vstack(embeddings_list)
        tpr, fpr, accuracy, val, val_std, far = evaluate_embeddings(embeddings, actual_issame, nrof_folds=10, distance_metric=(0 if distance_metric=="l2" else 1))
        mean_acc = np.mean(accuracy)
        auc = metrics.auc(fpr, tpr)
        # compute val@FAR=0.001
        thresholds = np.arange(0, 4, 0.001)
        val_rates = []
        far_rates = []
        for thr in thresholds:
            preds = ( (_distance(embeddings[0::2], embeddings[1::2], 0 if distance_metric=="l2" else 1) < thr) )
            true_accept = np.sum(np.logical_and(preds, actual_issame))
            false_accept = np.sum(np.logical_and(preds, np.logical_not(actual_issame)))
            val_rates.append(0.0 if np.sum(actual_issame)==0 else true_accept / np.sum(actual_issame))
            far_rates.append(0.0 if np.sum(~np.array(actual_issame))==0 else false_accept / np.sum(~np.array(actual_issame)))
        val_interp = interpolate.interp1d(far_rates, val_rates, bounds_error=False, fill_value=(val_rates[0], val_rates[-1]))
        val_far_001 = float(val_interp(0.001))
        print("\n🏆 LFW Evaluation Results")
        print(f"• Accuracy: {mean_acc:.5f}")
        print(f"• AUC (ROC): {auc:.5f}")
        print(f"• Validation rate @ FAR=0.001: {val_far_001:.5f}")
        # save ROC
        plt.figure(figsize=(6,6))
        plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve on LFW")
        plt.legend(loc="lower right")
        save_path = os.path.join(self.save_dir, "lfw_roc_curve.png")
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"📊 ROC curve saved to {save_path}")

    # -------------------------------------------------------------------------
    # Helpers (paths)
    # -------------------------------------------------------------------------
    def _get_label_dict(self, img_dir):
        label_dict = {}
        for idx, obj in enumerate(sorted(os.listdir(img_dir))):
            if os.path.isdir(os.path.join(img_dir, obj)):
                label_dict[obj] = idx
        return label_dict

    def _get_paths_labels(self, img_dir, label_dict):
        img_exts = {"png", "jpg", "jpeg", "bmp"}
        re_paths, re_labels = [], []
        for label_name, label_num in label_dict.items():
            dir_path = os.path.join(img_dir, label_name)
            if not os.path.exists(dir_path):
                continue
            for file in os.listdir(dir_path):
                if file.split(".")[-1].lower() in img_exts:
                    re_paths.append(os.path.join(dir_path, file))
                    re_labels.append(label_num)
        re_paths, re_labels = np.array(re_paths), np.array(re_labels)
        indices = np.random.permutation(len(re_paths))
        return re_paths[indices], re_labels[indices]

# -----------------------------------------------------------------------------
# Example usage
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    train_img_dir = [
        r"C:\Users\imshu\Documents\Sufiyan Project Files\casia-images-face-aligned",
        # r"C:\Users\imshu\Documents\Sufiyan Project Files\Mask dataset testing\Input",
        r"C:\Users\imshu\Documents\Sufiyan Project Files\casia-mask-dataset"
        # r"C:\Users\imshu\Documents\Sufiyan Project Files\Mask dataset testing\Output"
    ]
    test_img_dir = r"C:\Users\imshu\Documents\Sufiyan Project Files\LFW dataset\lfw_funneled"
    para_dict = {"train_img_dir": train_img_dir, "test_img_dir": test_img_dir, "label_dict": None}
    cls = FacenetTF2Unified(para_dict)
    model_shape = [None, 112, 112, 3]
    para_init = {
        "model_shape": model_shape,
        "infer_method": "inception_resnet_v1",
        "loss_method": "arc_loss",
        # "loss_method": "cross_entropy",
        "opti_method": "adam",
        # "learning_rate": 1e-4,
        "learning_rate": 1e-5,
        # "learning_rate": 5e-4,
        "save_dir": r"C:\Users\imshu\Documents\Sufiyan Project Files\FINAL MODEL",
        "embed_length": 512,
    }
    cls.model_init(para_init)
    epochs = 5
    batch_size = 128
    # ratio = 0.01
    ratio = 1
    process_dict = {"rdm_flip": True, "rdm_br": True, "rdm_crop": True, "rdm_angle": True, "rdm_noise": True}
    # train_params = {"epochs": epochs, "batch_size": batch_size, "ratio": ratio, "process_dict": process_dict, "use_tf_data": True, "debug_augment": True}
    train_params = {"epochs": epochs, "batch_size": batch_size, "ratio": ratio, "process_dict": process_dict, "use_tf_data": True}

    cls.train(train_params)
    # Evaluate on LFW (pairs file path must exist inside test_img_dir)
    pairs_path = os.path.join(test_img_dir, "pairs.txt")
    # cls.evaluate_on_lfw(test_img_dir, pairs_path, batch_size=32, distance_metric="l2")

