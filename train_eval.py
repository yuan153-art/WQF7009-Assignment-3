import argparse
import json
import os
import platform
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import tensorflow as tf

from models import IMAGE_SIZE, SEED, build_augmentation_pipeline, build_model, preprocess_tensor
from prepare_data import compute_train_class_weights, separate_inputs_targets

DEFAULT_EPOCHS = {"cnn": 10, "vgg16": 6, "mobilenetv2": 8}


def seed_all(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_tf_dataset(X_paths, y_labels, model_name, batch_size, training=False, augmentation=None):
    ds = tf.data.Dataset.from_tensor_slices((X_paths, y_labels.astype(np.float32)))
    if training:
        ds = ds.shuffle(len(X_paths), seed=SEED, reshuffle_each_iteration=True)

    def _load(path, label):
        raw = tf.io.read_file(path)
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        image.set_shape((None, None, 3))
        image = tf.image.resize(tf.cast(image, tf.float32), IMAGE_SIZE)
        return image, label

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    if training and augmentation is not None:
        ds = ds.map(
            lambda imgs, lbls: (augmentation(imgs, training=True), lbls),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    ds = ds.map(
        lambda imgs, lbls: (preprocess_tensor(imgs, model_name), lbls),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    return ds.prefetch(tf.data.AUTOTUNE)


class ValidationF1Callback(tf.keras.callbacks.Callback):
    def __init__(self, val_ds, y_val, threshold=0.5):
        super().__init__()
        self.val_ds = val_ds
        self.y_val = y_val
        self.threshold = threshold

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        probs = self.model.predict(self.val_ds, verbose=0).reshape(-1)
        preds = (probs >= self.threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(self.y_val, preds, labels=[0, 1]).ravel()
        logs["val_f1"] = float(f1_score(self.y_val, preds, pos_label=1, zero_division=0))
        logs["val_precision"] = float(precision_score(self.y_val, preds, pos_label=1, zero_division=0))
        logs["val_recall"] = float(recall_score(self.y_val, preds, pos_label=1, zero_division=0))
        logs["val_specificity"] = float(tn / max(1, tn + fp))


def compute_metrics(y_true, probs, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "f1": float(f1_score(y_true, preds, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, preds, average="weighted", zero_division=0)),
        "precision": float(precision_score(y_true, preds, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, preds, pos_label=1, zero_division=0)),
        "specificity": float(tn / max(1, tn + fp)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def analyze_validation_thresholds(y_val, probs):
    rows = []
    for thr in np.round(np.arange(0.30, 0.71, 0.05), 2):
        m = compute_metrics(y_val, probs, threshold=float(thr))
        rows.append(
            {
                "threshold": float(thr),
                "f1": m["f1"],
                "precision": m["precision"],
                "recall": m["recall"],
                "specificity": m["specificity"],
            }
        )
    best_row = max(rows, key=lambda r: r["f1"])
    return {"scan": rows, "best_validation_threshold": best_row}


def save_learning_curves(history_df, out_path):
    model_order = ["cnn", "vgg16", "mobilenetv2"]
    titles = {"cnn": "M1: Custom CNN", "vgg16": "M2: VGG16 (Fine-tuned Block 5)", "mobilenetv2": "M3: MobileNetV2 (Fine-tuned Top)"}

    fig, axes = plt.subplots(3, 2, figsize=(12, 11))
    for row_idx, name in enumerate(model_order):
        sub = history_df[history_df["model"] == name].sort_values("epoch")
        epochs = sub["epoch"].to_numpy()
        best_idx = sub["val_loss"].idxmin()
        best_ep = int(sub.loc[best_idx, "epoch"])

        ax_loss = axes[row_idx, 0]
        ax_loss.plot(epochs, sub["loss"], marker="o", label="Train Loss")
        ax_loss.plot(epochs, sub["val_loss"], marker="s", label="Validation Loss")
        ax_loss.axvline(best_ep, color="gray", linestyle="--", alpha=0.7, label=f"Best Checkpoint (Ep {best_ep})")
        ax_loss.set_title(f"{titles[name]} — Binary Cross-Entropy Loss")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Loss")
        ax_loss.legend(fontsize=8)
        ax_loss.grid(alpha=0.3)

        ax_metric = axes[row_idx, 1]
        ax_metric.plot(epochs, sub["accuracy"], marker="o", label="Train Accuracy")
        ax_metric.plot(epochs, sub["val_accuracy"], marker="s", label="Validation Accuracy")
        ax_metric.plot(epochs, sub["val_f1"], marker="^", linewidth=2, label="Validation F1 (PNEUMONIA)")
        ax_metric.axvline(best_ep, color="gray", linestyle="--", alpha=0.7)
        ax_metric.set_ylim(0.5, 1.02)
        ax_metric.set_title(f"{titles[name]} — Accuracy & Validation F1")
        ax_metric.set_xlabel("Epoch")
        ax_metric.set_ylabel("Score")
        ax_metric.legend(fontsize=8)
        ax_metric.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_model_comparison_chart(metrics_df, out_path):
    models = ["cnn", "vgg16", "mobilenetv2"]
    labels = ["Custom CNN", "VGG16", "MobileNetV2"]

    val_f1 = [float(metrics_df[(metrics_df.model == m) & (metrics_df.split == "validation")]["f1"].iloc[0]) for m in models]
    test_f1 = [float(metrics_df[(metrics_df.model == m) & (metrics_df.split == "test")]["f1"].iloc[0]) for m in models]
    test_prec = [float(metrics_df[(metrics_df.model == m) & (metrics_df.split == "test")]["precision"].iloc[0]) for m in models]
    test_rec = [float(metrics_df[(metrics_df.model == m) & (metrics_df.split == "test")]["recall"].iloc[0]) for m in models]
    test_spec = [float(metrics_df[(metrics_df.model == m) & (metrics_df.split == "test")]["specificity"].iloc[0]) for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    x = np.arange(len(models))
    w = 0.34

    b1 = axes[0].bar(x - w / 2, val_f1, w, label="Validation F1", color="#4C72B0")
    b2 = axes[0].bar(x + w / 2, test_f1, w, label="Held-out Test F1", color="#DD8452")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0.5, 1.05)
    axes[0].set_ylabel("F1 Score (PNEUMONIA = 1)")
    axes[0].set_title("Validation vs. Test F1 Score Comparison")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].annotate(
                f"{h:.3f}",
                (bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
            )

    w2 = 0.25
    b3 = axes[1].bar(x - w2, test_prec, w2, label="Precision", color="#55A868")
    b4 = axes[1].bar(x, test_rec, w2, label="Recall (Sensitivity)", color="#C44E52")
    b5 = axes[1].bar(x + w2, test_spec, w2, label="Specificity (NORMAL)", color="#8172B3")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylim(0.0, 1.08)
    axes[1].set_ylabel("Score")
    axes[1].set_title("Held-out Test Trade-offs (n = 624)")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bars in (b3, b4, b5):
        for bar in bars:
            h = bar.get_height()
            axes[1].annotate(
                f"{h:.2f}",
                (bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_confusion_matrices(metrics_df, out_path):
    models = ["cnn", "vgg16", "mobilenetv2"]
    titles = {"cnn": "Custom CNN", "vgg16": "VGG16", "mobilenetv2": "MobileNetV2"}

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, m in zip(axes, models):
        row = metrics_df[(metrics_df.model == m) & (metrics_df.split == "test")].iloc[0]
        cm = np.array([[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(400, cm.max()))
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred NORMAL", "Pred PNEUMONIA"], fontsize=8.5)
        ax.set_yticklabels(["True NORMAL", "True PNEUMONIA"], fontsize=8.5)
        ax.set_title(f"{titles[m]}\nTest F1 = {row['f1']:.3f} | Acc = {row['accuracy']:.3f}", fontsize=9.5)
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                color = "white" if val > cm.max() * 0.55 else "black"
                ax.text(j, i, f"{val}", ha="center", va="center", color=color, fontsize=12, fontweight="bold")
    fig.suptitle("Held-out Test Set Confusion Matrices (n = 624: 234 NORMAL, 390 PNEUMONIA)", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_training_and_evaluation(manifest_path="outputs/data_manifest.csv", output_dir="outputs", batch_size=32, epochs_override=None, models_to_run=None):
    seed_all(SEED)
    out = Path(output_dir)
    ckpt_dir = out / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    all_models = ("cnn", "vgg16", "mobilenetv2")
    target_models = all_models if models_to_run is None else tuple(models_to_run)

    manifest_df = pd.read_csv(manifest_path)
    X_train, y_train, _ = separate_inputs_targets(manifest_df, "train")
    X_val, y_val, val_df = separate_inputs_targets(manifest_df, "validation")
    X_test, y_test, test_df = separate_inputs_targets(manifest_df, "test")

    class_weights = compute_train_class_weights(manifest_df)
    augmentation = build_augmentation_pipeline(SEED)

    env_info = {
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "seed": SEED,
        "batch_size": batch_size,
        "class_weights": class_weights,
        "gpu": [str(d) for d in tf.config.list_physical_devices("GPU")],
        "cpu_count": os.cpu_count(),
    }
    (out / "environment.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")

    history_rows = []
    metric_rows = []
    pred_rows = []
    threshold_info = {}

    if set(target_models) != set(all_models):
        if (out / "training_history.csv").exists():
            old_h = pd.read_csv(out / "training_history.csv")
            history_rows = old_h[~old_h["model"].isin(target_models)].to_dict("records")
        if (out / "metrics.csv").exists():
            old_m = pd.read_csv(out / "metrics.csv")
            metric_rows = old_m[~old_m["model"].isin(target_models)].to_dict("records")
        if (out / "predictions.csv").exists():
            old_p = pd.read_csv(out / "predictions.csv")
            pred_rows = old_p[~old_p["model"].isin(target_models)].to_dict("records")
        if (out / "threshold_analysis.json").exists():
            threshold_info = json.loads((out / "threshold_analysis.json").read_text(encoding="utf-8"))

    for name in target_models:
        seed_all(SEED)
        epochs = DEFAULT_EPOCHS[name] if epochs_override is None else epochs_override
        print(f"\n=== Training {name.upper()} (max {epochs} epochs, class_weights={class_weights}) ===")

        train_ds = build_tf_dataset(X_train, y_train, name, batch_size, training=True, augmentation=augmentation)
        val_ds = build_tf_dataset(X_val, y_val, name, batch_size, training=False)
        test_ds = build_tf_dataset(X_test, y_test, name, batch_size, training=False)

        model = build_model(name)
        checkpoint = ckpt_dir / f"{name}.keras"
        callbacks = [
            ValidationF1Callback(val_ds, y_val, threshold=0.5),
            tf.keras.callbacks.ModelCheckpoint(checkpoint, monitor="val_loss", save_best_only=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ]

        t0 = time.perf_counter()
        hist = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=2,
        )
        train_seconds = time.perf_counter() - t0

        n_ep = len(hist.history["loss"])
        for ep in range(n_ep):
            history_rows.append(
                {
                    "model": name,
                    "epoch": ep + 1,
                    "loss": float(hist.history["loss"][ep]),
                    "val_loss": float(hist.history["val_loss"][ep]),
                    "accuracy": float(hist.history["accuracy"][ep]),
                    "val_accuracy": float(hist.history["val_accuracy"][ep]),
                    "auc": float(hist.history["auc"][ep]),
                    "val_auc": float(hist.history["val_auc"][ep]),
                    "val_f1": float(hist.history["val_f1"][ep]),
                    "val_precision": float(hist.history["val_precision"][ep]),
                    "val_recall": float(hist.history["val_recall"][ep]),
                    "val_specificity": float(hist.history["val_specificity"][ep]),
                }
            )

        best_model = tf.keras.models.load_model(checkpoint, compile=False)
        for split_name, ds, y_true, frame in (
            ("validation", val_ds, y_val, val_df),
            ("test", test_ds, y_test, test_df),
        ):
            probs = best_model.predict(ds, verbose=0).reshape(-1)
            m = compute_metrics(y_true, probs, threshold=0.5)
            metric_rows.append(
                {
                    "model": name,
                    "split": split_name,
                    "n": len(y_true),
                    "train_seconds": round(train_seconds, 2),
                    "epochs_run": n_ep,
                    **m,
                }
            )
            for p_path, y_i, prob in zip(frame["path"], y_true, probs):
                pred_rows.append(
                    {
                        "model": name,
                        "split": split_name,
                        "path": p_path,
                        "label": int(y_i),
                        "p_pneumonia": float(prob),
                    }
                )
            if split_name == "validation":
                threshold_info[name] = analyze_validation_thresholds(y_true, probs)

    history_df = pd.DataFrame(history_rows)
    metrics_df = pd.DataFrame(metric_rows)
    preds_df = pd.DataFrame(pred_rows)

    history_df.to_csv(out / "training_history.csv", index=False)
    metrics_df.to_csv(out / "metrics.csv", index=False)
    preds_df.to_csv(out / "predictions.csv", index=False)
    (out / "threshold_analysis.json").write_text(json.dumps(threshold_info, indent=2), encoding="utf-8")

    save_learning_curves(history_df, out / "figure2_learning_curves.png")
    save_model_comparison_chart(metrics_df, out / "figure2b_model_comparison.png")
    save_confusion_matrices(metrics_df, out / "figure2c_confusion_matrices.png")

    val_metrics = metrics_df[metrics_df["split"] == "validation"]
    selected_model = val_metrics.sort_values(["f1", "roc_auc"], ascending=False).iloc[0]["model"]
    selection = {"selected_model_by_validation_f1": selected_model}
    (out / "selected_model.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")

    print("\n=== Summary Metrics ===")
    print(metrics_df[["model", "split", "n", "f1", "precision", "recall", "specificity", "accuracy", "roc_auc", "tn", "fp", "fn", "tp"]].to_string(index=False))
    print("\nSelected model by validation F1:", selected_model)
    return metrics_df, selected_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="outputs/data_manifest.csv")
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--models", nargs="+", default=None)
    args = parser.parse_args()
    run_training_and_evaluation(args.manifest, args.output, args.batch_size, args.epochs, args.models)


if __name__ == "__main__":
    main()
