import os, math, cv2, numpy as np, tensorflow as tf
from tqdm import tqdm

# =========================================================
#  Model Loader
# =========================================================
def load_model(model_path):
    """Load either .keras or .pb model automatically."""
    if model_path.endswith(".keras"):
        print(f"📦 Loading Keras model from: {model_path}")
        model = tf.keras.models.load_model(model_path)
        return model
    elif model_path.endswith(".pb"):
        print(f"📦 Loading frozen graph from: {model_path}")
        imported = tf.saved_model.load(model_path)
        infer = imported.signatures["serving_default"]
        return infer
    else:
        raise ValueError("Unsupported model format. Use .keras or .pb")


# =========================================================
#  Preprocessing
# =========================================================
def get_model_input_size(model):
    """Automatically detect input size from model."""
    try:
        input_shape = model.input_shape
        if isinstance(input_shape, list):
            input_shape = input_shape[0]
        h, w = input_shape[1], input_shape[2]
        print(f"📏 Detected model input size: ({h}, {w})")
        return (w, h)
    except Exception:
        print("⚠️ Could not auto-detect input size, using default (112, 112)")
        return (112, 112)


def preprocess_image(path, target_size=(112, 112)):
    """Read, resize, normalize an image."""
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Image not found: {path}")
    img = cv2.resize(img, target_size)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype("float32") / 255.0
    return img


# =========================================================
#  Distance Metrics
# =========================================================
def l2_distance(a, b):
    """Compute full pairwise L2 (Euclidean) distances."""
    diff = a[:, None, :] - b[None, :, :]
    return np.sqrt(np.sum(np.square(diff), axis=-1))


def cosine_distance(a, b):
    """Compute cosine distances."""
    a_norm = a / np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = b / np.linalg.norm(b, axis=1, keepdims=True)
    return 1.0 - np.dot(a_norm, b_norm.T)


def batched_distance(embed_test, embed_ref, metric="l2", batch_size=64):
    """Compute pairwise distances in batches (memory-safe)."""
    n_test = embed_test.shape[0]
    distances = []
    for i in tqdm(range(0, n_test, batch_size), desc="Computing distances"):
        sub = embed_test[i:i+batch_size]
        if metric.lower() == "l2":
            diff = sub[:, None, :] - embed_ref[None, :, :]
            d = np.sqrt(np.sum(np.square(diff), axis=-1))
        else:
            sub_norm = sub / np.linalg.norm(sub, axis=1, keepdims=True)
            ref_norm = embed_ref / np.linalg.norm(embed_ref, axis=1, keepdims=True)
            d = 1.0 - np.dot(sub_norm, ref_norm.T)
        distances.append(d)
    return np.vstack(distances)


# =========================================================
#  Embedding Extraction
# =========================================================
def get_embeddings(model, paths, batch_size=128, target_size=(112, 112)):
    """Generate embeddings for given image paths."""
    embeddings = []
    for i in tqdm(range(0, len(paths), batch_size), desc="Embedding batches"):
        batch_paths = paths[i:i+batch_size]
        batch = np.array([preprocess_image(p, target_size) for p in batch_paths])
        outputs = model(batch, training=False)

        # Handle multiple output formats
        if isinstance(outputs, dict):
            outputs = list(outputs.values())[-1]
        elif isinstance(outputs, (list, tuple)):
            outputs = outputs[-1]

        # Convert to NumPy
        out_np = outputs.numpy()

        # Sanity check for embedding size
        if out_np.shape[-1] > 2048:
            print(f"⚠️ Warning: unusually large embedding dimension {out_np.shape[-1]}. "
                  f"Model may be outputting logits instead of embeddings.")

        embeddings.append(out_np)

    return np.vstack(embeddings)


# =========================================================
#  Evaluation Logic
# =========================================================
def evaluation(test_dir, ref_dir, model_path, metric="cosine", threshold=0.8, batch_size=128):
    """Main evaluation function."""
    print(f"\n🔍 Evaluating with metric: {metric.upper()} | Threshold: {threshold}")
    model = load_model(model_path)
    target_size = get_model_input_size(model)

    # Collect test and reference paths
    test_paths = [os.path.join(test_dir, f) for f in os.listdir(test_dir) if f.lower().endswith(('.jpg', '.png'))]
    ref_paths  = [os.path.join(ref_dir, f) for f in os.listdir(ref_dir) if f.lower().endswith(('.jpg', '.png'))]
    if not test_paths or not ref_paths:
        raise ValueError("No valid images found in test or reference folders.")

    print(f"📁 Found {len(ref_paths)} reference and {len(test_paths)} test images")

    # Compute embeddings
    embed_ref = get_embeddings(model, ref_paths, batch_size, target_size)
    embed_test = get_embeddings(model, test_paths, batch_size, target_size)

    print(f"✅ Embeddings ready → Ref: {embed_ref.shape}, Test: {embed_test.shape}")

    # Compute distances (memory-safe)
    distances = batched_distance(embed_test, embed_ref, metric, batch_size=64)

    # Evaluate predictions
    correct, unknown = 0, 0
    argmin = np.argmin(distances, axis=1)
    mindist = np.min(distances, axis=1)

    for i, path in enumerate(test_paths):
        true_id = os.path.basename(path).split("_")[0]
        pred_id = os.path.basename(ref_paths[argmin[i]]).split("_")[0]
        d = mindist[i]
        if d < threshold:
            if true_id == pred_id:
                correct += 1
            else:
                print(f"❌ Incorrect: {os.path.basename(path)} → Pred: {pred_id} | True: {true_id} | d={d:.4f}")
        else:
            unknown += 1

    # Final statistics
    total = len(test_paths)
    acc = correct / total
    unk = unknown / total

    print("\n📊 Evaluation Summary")
    print(f"✅ Accuracy: {acc:.4f}")
    print(f"❓ Unknown rate: {unk:.4f}")
    print(f"📦 Model used: {os.path.basename(model_path)}")
    print(f"📈 Metric: {metric.upper()} | Threshold: {threshold}")
    print("------------------------------------------------------------")

    return acc, unk


# =========================================================
#  Main Execution
# =========================================================
if __name__ == "__main__":
    test_dir = r"C:\Users\imshu\Documents\Sufiyan Project Files\Evaluation of faces with masks\dataset_10000images\test_database_3\with_mask"
    ref_dir  = r"C:\Users\imshu\Documents\Sufiyan Project Files\Evaluation of faces with masks\dataset_10000images\test_database_3\no_mask"
    model_path = r"C:\Users\imshu\Documents\Sufiyan Project Files\Training skills - 2\pb 2 Model\pb_model_select_num=2.pb"

    # Run evaluation
    # evaluation(test_dir, ref_dir, model_path, metric="l2", threshold=0.85)
    evaluation(test_dir, ref_dir, model_path, metric="cosine", threshold=0.55)
