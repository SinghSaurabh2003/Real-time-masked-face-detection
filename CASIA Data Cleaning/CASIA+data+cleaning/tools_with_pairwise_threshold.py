# gpu_accelerated_img_cleaning.py
import os, math, cv2, shutil, time
import numpy as np
import tensorflow
import cupy as cp

if tensorflow.__version__.startswith('1.'):
    import tensorflow as tf
    from tensorflow.python.platform import gfile
else:
    import tensorflow.compat.v1 as tf
    tf.disable_v2_behavior()
    import tensorflow.compat.v1.gfile as gfile

print("TensorFlow version:", tf.__version__)

img_format = {'png', 'jpg', 'bmp'}

def model_restore_from_pb(pb_path, node_dict, GPU_ratio=None):
    tf_dict = {}
    with tf.Graph().as_default():
        config = tf.ConfigProto(log_device_placement=False, allow_soft_placement=True)
        if GPU_ratio is None:
            config.gpu_options.allow_growth = True
        else:
            config.gpu_options.per_process_gpu_memory_fraction = GPU_ratio

        sess = tf.Session(config=config)
        with gfile.FastGFile(pb_path, 'rb') as f:
            graph_def = tf.GraphDef()
            graph_def.ParseFromString(f.read())
            tf.import_graph_def(graph_def, name='')

        sess.run(tf.global_variables_initializer())

        for key, value in node_dict.items():
            try:
                tf_dict[key] = sess.graph.get_tensor_by_name(value)
            except Exception as e:
                print(f"Node {key}:{value} not found -> {e}")
        return sess, tf_dict

def delete_dir_with_no_img(root_dir, log_file_path):
    for obj in os.scandir(root_dir):
        if obj.is_dir():
            delete_dir_with_no_img(obj.path, log_file_path)

            has_images = any(
                f.is_file() and f.name.split(".")[-1].lower() in img_format
                for f in os.scandir(obj.path)
            )
            if not has_images and not any(os.scandir(obj.path)):
                shutil.rmtree(obj.path)
                print("🗑Deleted empty folder:", obj.path)
                with open(log_file_path, "a") as logf:
                    logf.write(f"[DELETED EMPTY FOLDER] {obj.path}\n")


def img_removal_by_embed(root_dir, output_dir, pb_path, node_dict,
                         threshold=1.25, typ='move', GPU_ratio=None,
                         dataset_range=None, batch_size=64):
    os.makedirs(output_dir, exist_ok=True)
    log_file_path = os.path.join(output_dir, "operation_log.txt")

    dirs = [obj.path for obj in os.scandir(root_dir) if obj.is_dir()]
    dirs.sort(key=lambda x: int(os.path.basename(x)))  # numeric sorting if names are numeric
    if not dirs:
        print("No sub-dirs in", root_dir)
        return

    if dataset_range is not None:
        dirs = dirs[dataset_range[0]:dataset_range[1]]

    print("Loading model from:", pb_path)
    sess, tf_dict = model_restore_from_pb(pb_path, node_dict, GPU_ratio=GPU_ratio)
    tf_input = tf_dict.get('input')
    tf_embeddings = tf_dict.get('embeddings')
    if tf_input is None or tf_embeddings is None:
        raise ValueError("input or embeddings tensor missing.")

    if tf_input.shape[1].value is None:
        model_shape = (None, 160, 160, 3)
    else:
        model_shape = (None, tf_input.shape[1].value, tf_input.shape[2].value, 3)
    print("📏 Model input shape:", model_shape[1], "x", model_shape[2])

    base_feed = {}
    if 'keep_prob' in tf_dict:
        base_feed[tf_dict['keep_prob']] = 1.0
    if 'phase_train' in tf_dict:
        base_feed[tf_dict['phase_train']] = False

    for dir_path in dirs:
        paths = [file.path for file in os.scandir(dir_path)
                 if file.is_file() and file.name.split(".")[-1].lower() in img_format]
        if not paths:
            continue

        print(f"\n👤 Processing {os.path.basename(dir_path)} ({len(paths)} images)")

        save_dir = os.path.join(output_dir, os.path.basename(dir_path))
        os.makedirs(save_dir, exist_ok=True)

        # Compute embeddings
        iters = math.ceil(len(paths) / batch_size)
        embed_dim = tf_embeddings.shape[-1].value or int(tf_embeddings.shape[-1])
        embeddings = np.zeros((len(paths), embed_dim), np.float32)

        for i in range(iters):
            s, e = i * batch_size, min((i + 1) * batch_size, len(paths))
            batch_data = np.zeros([e - s, model_shape[1], model_shape[2], 3], np.float32)
            for j, path in enumerate(paths[s:e]):
                img = cv2.imread(path)
                if img is None:
                    print("Failed to read:", path)
                    continue
                img = cv2.resize(img, (model_shape[2], model_shape[1]))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                batch_data[j] = img / 255.0
            feed = dict(base_feed)
            feed[tf_input] = batch_data
            embeddings[s:e] = sess.run(tf_embeddings, feed_dict=feed)

        print("Computing pairwise distances on GPU (CuPy)...")
        start = time.time()
        emb_cp = cp.asarray(embeddings, dtype=cp.float32)
        sq_norm = cp.sum(emb_cp ** 2, axis=1, keepdims=True)
        dists_sq = sq_norm - 2.0 * emb_cp.dot(emb_cp.T) + sq_norm.T
        dists_sq = cp.maximum(dists_sq, 0.0)
        dists = cp.sqrt(dists_sq + 1e-12)
        cp.fill_diagonal(dists, 0.0)
        N = dists.shape[1]
        ave_dis = cp.asnumpy(cp.sum(dists, axis=1) / (N - 1))
        print(f"Pairwise GPU computation done in {time.time() - start:.2f}s")

        for idx, path in enumerate(paths):
            if ave_dis[idx] > threshold:
                save_path = os.path.join(save_dir, os.path.basename(path))
                if typ == "copy":
                    shutil.copy(path, save_path)
                elif typ == "move":
                    shutil.move(path, save_path)
                log_msg = f"[{typ.upper()}] {path} -> {save_path} (avg_dis={ave_dis[idx]:.4f})\n"
                with open(log_file_path, "a") as logf:
                    logf.write(log_msg)
                print(log_msg.strip())

    sess.close()
    print("\nCleaning up empty folders...")
    delete_dir_with_no_img(root_dir, log_file_path)
    print(f"\nDone! Log saved at: {log_file_path}")


if __name__ == "__main__":
    root_dir = r"C:\Users\imshu\Documents\Sufiyan Project Files\casia-images-face-aligned"
    output_dir = r"C:\Users\imshu\Documents\Sufiyan Project Files\Casia Images - Sanitised"
    pb_path = r"C:\Users\imshu\Documents\Sufiyan Project Files\CASIA Data Cleaning\FaceNet VGG\20180402-114759.pb"

    node_dict = {
        'input': 'input:0',
        'phase_train': 'phase_train:0',
        'embeddings': 'embeddings:0',
        'keep_prob': 'keep_prob:0',
    }

    img_removal_by_embed(
        root_dir=root_dir,
        output_dir=output_dir,
        pb_path=pb_path,
        node_dict=node_dict,
        threshold=1.25,
        typ='move',
        GPU_ratio=None,
        dataset_range=[0, 10575],
        batch_size=512
    )
