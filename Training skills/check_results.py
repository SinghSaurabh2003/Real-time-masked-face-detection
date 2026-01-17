import json, os
import matplotlib.pyplot as plt
import numpy as np

def check_results(dir_path):

    # -------------------------------
    # Detect JSON logs
    # -------------------------------
    train_log_path = os.path.join(dir_path, "train_log.json")

    if os.path.exists(train_log_path):
        json_files = [train_log_path]
        print(f"✅ Found single log file: {train_log_path}")
    else:
        file_prefix = "train_result_"
        json_files = [
            os.path.join(dir_path, f)
            for f in os.listdir(dir_path)
            if f.startswith(file_prefix) and f.endswith(".json")
        ]
        json_files.sort()
        print(f"✅ Found {len(json_files)} train_result_*.json files")

    if not json_files:
        print("❌ No training log files found in directory.")
        return

    # -------------------------------
    # Parse JSON content
    # -------------------------------
    logits_loss, logits_acc = [], []
    emb_loss, emb_acc = [], []

    for json_path in json_files:
        with open(json_path, "r") as f:
            content = json.load(f)

        print(f"\n-------- Analyzing {os.path.basename(json_path)} --------")

        # detect loss & accuracy lists
        logits_loss.extend(content.get("logits_loss", []))
        logits_acc.extend(content.get("logits_accuracy", []))
        emb_loss.extend(content.get("embeddings_loss", []))
        emb_acc.extend(content.get("embeddings_accuracy", []))

        # Print all non-list info for clarity
        exclude = ["logits_loss", "embeddings_loss", "logits_accuracy", "embeddings_accuracy"]
        for k, v in content.items():
            if k not in exclude:
                print(f"{k}: {v}")

    # -------------------------------
    # Stats
    # -------------------------------
    print("\n-------- Statistics --------")
    if logits_acc:
        best_epoch = np.argmax(logits_acc)
        print(f"🏆 Best logits (classifier) accuracy: {logits_acc[best_epoch]:.4f} at epoch {best_epoch + 1}")
    if emb_acc:
        best_epoch = np.argmax(emb_acc)
        print(f"🏆 Best embeddings accuracy: {emb_acc[best_epoch]:.4f} at epoch {best_epoch + 1}")

    # -------------------------------
    # Plot
    # -------------------------------
    epochs = np.arange(1, len(logits_loss) + 1)

    plt.figure(figsize=(12, 5))

    # Loss plots
    plt.subplot(1, 2, 1)
    if logits_loss:
        plt.plot(epochs, logits_loss, label="logits_loss", color="red")
    if emb_loss:
        plt.plot(epochs, emb_loss, label="embeddings_loss", color="orange")
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    # Accuracy plots
    plt.subplot(1, 2, 2)
    if logits_acc:
        plt.plot(epochs, logits_acc, label="logits_accuracy", color="green")
    if emb_acc:
        plt.plot(epochs, emb_acc, label="embeddings_accuracy", color="blue")
    plt.title("Training Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.tight_layout()

    # -------------------------------
    # Save graph as PNG
    # -------------------------------
    output_path = os.path.join(dir_path, "training_curves.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"📊 Saved training graph as: {output_path}")

    plt.show()


if __name__ == "__main__":
    dir_path = r"C:\Users\imshu\Documents\Sufiyan Project Files\Training skills\LFW Output"
    check_results(dir_path)
