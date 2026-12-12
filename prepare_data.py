import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.utils.class_weight import compute_class_weight

SEED = 33
IMAGE_SIZE = (224, 224)
CLASSES = ("NORMAL", "PNEUMONIA")
EXTENSIONS = {".jpeg", ".jpg", ".png"}


def find_root(path):
    if path is None:
        import kagglehub
        path = Path(kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia"))
    else:
        path = Path(path)
    for root in (path, path / "chest_xray"):
        if all((root / split / label).is_dir() for split in ("train", "test") for label in CLASSES):
            return root.resolve()
    raise FileNotFoundError(f"Expected train/test with NORMAL/PNEUMONIA under {path}")


def scan_images(root):
    rows, excluded = [], []
    for source_split in ("train", "val", "test"):
        for label, class_name in enumerate(CLASSES):
            folder = root / source_split / class_name
            if not folder.exists():
                continue
            for path in sorted(folder.iterdir()):
                if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                    continue
                try:
                    with Image.open(path) as img:
                        img.verify()
                    with Image.open(path) as img:
                        width, height = img.size
                        mode = img.mode
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    rows.append(
                        {
                            "path": str(path.resolve()),
                            "filename": path.name,
                            "source_split": source_split,
                            "label": int(label),
                            "class_name": class_name,
                            "width": int(width),
                            "height": int(height),
                            "mode": mode,
                            "sha256": digest,
                        }
                    )
                except (OSError, ValueError, UnidentifiedImageError) as exc:
                    excluded.append({"path": str(path), "reason": str(exc)})
    return rows, excluded


def _patient_or_hash_key(row):
    match = re.match(r"person(\d+)[_.]", row["filename"], re.I)
    if match and row["label"] == 1:
        return f"person:{match.group(1)}"
    return f"hash:{row['sha256']}"


def assign_splits(rows, val_fraction=0.2, seed=SEED):
    rng = np.random.default_rng(seed)
    test_keys = {_patient_or_hash_key(r) for r in rows if r["source_split"] == "test"}

    for label in range(len(CLASSES)):
        eligible = []
        for row in rows:
            if row["source_split"] != "train" or row["label"] != label:
                continue
            if _patient_or_hash_key(row) in test_keys:
                row["split"] = "excluded_test_overlap"
            else:
                eligible.append(row)

        if len(eligible) < 2:
            raise ValueError(f"Insufficient training images for class {CLASSES[label]}")

        grouped = {}
        for row in eligible:
            grouped.setdefault(_patient_or_hash_key(row), []).append(row)
        groups = list(grouped.values())
        order = rng.permutation(len(groups))

        target_val = max(1, round(val_fraction * len(eligible)))
        val_count = 0
        for idx in order:
            grp = groups[idx]
            target_split = "validation" if val_count < target_val else "train"
            for row in grp:
                row["split"] = target_split
            if target_split == "validation":
                val_count += len(grp)

    for row in rows:
        if row["source_split"] == "test":
            row["split"] = "test"
        elif row["source_split"] == "val":
            row["split"] = "excluded_original_val"


def separate_inputs_targets(manifest_df, split_name):
    subset = manifest_df[manifest_df["split"] == split_name].reset_index(drop=True)
    X_paths = subset["path"].astype(str).to_numpy()
    y_labels = subset["label"].astype(np.int32).to_numpy()
    return X_paths, y_labels, subset


def load_sample_xy_arrays(manifest_df, split_name="train", max_items=16):
    X_paths, y_labels, _ = separate_inputs_targets(manifest_df, split_name)
    X_list = []
    for p in X_paths[:max_items]:
        with Image.open(p) as img:
            arr = np.asarray(img.convert("RGB").resize(IMAGE_SIZE), dtype=np.float32)
        X_list.append(arr)
    return np.stack(X_list, axis=0), y_labels[:max_items]


def compute_train_class_weights(manifest_df):
    _, y_train, _ = separate_inputs_targets(manifest_df, "train")
    weights = compute_class_weight(class_weight="balanced", classes=np.array([0, 1]), y=y_train)
    return {0: float(weights[0]), 1: float(weights[1])}


def save_example_figure(manifest_df, out_path):
    train_df = manifest_df[manifest_df["split"] == "train"]
    normal_rows = train_df[train_df["class_name"] == "NORMAL"].head(2)
    pneum_rows = train_df[train_df["class_name"] == "PNEUMONIA"].head(2)
    selected = pd.concat([normal_rows, pneum_rows], ignore_index=True)

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    for ax, row in zip(axes, selected.itertuples()):
        with Image.open(row.path) as img:
            ax.imshow(img.convert("RGB"))
        ax.set_title(
            f"{row.class_name} (y={row.label})\n{row.filename}\n{row.width}x{row.height} ({row.mode})",
            fontsize=8.5,
        )
        ax.axis("off")
    fig.suptitle("Representative Training Chest X-Ray Examples (NORMAL=0, PNEUMONIA=1)", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_distribution_figure(counts, out_path):
    splits = ["train", "validation", "test"]
    normal_counts = [counts[s].get("NORMAL", 0) for s in splits]
    pneum_counts = [counts[s].get("PNEUMONIA", 0) for s in splits]

    x = np.arange(len(splits))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    b1 = ax.bar(x - width / 2, normal_counts, width, label="NORMAL (0)", color="#4C72B0")
    b2 = ax.bar(x + width / 2, pneum_counts, width, label="PNEUMONIA (1)", color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels(["Train (80%)", "Validation (20%)", "Test (Held-out)"])
    ax.set_ylabel("Number of Images")
    ax.set_title("Class Distribution Across Active Dataset Splits")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_prepare_data(data_path=None, output_dir="outputs"):
    root = find_root(data_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows, excluded = scan_images(root)
    if not rows:
        raise ValueError(f"No readable images found under {root}")
    assign_splits(rows)

    hashes = Counter(r["sha256"] for r in rows)
    repeated = {h for h, c in hashes.items() if c > 1}
    for row in rows:
        row["exact_duplicate"] = row["sha256"] in repeated

    manifest_fields = [
        "path", "filename", "source_split", "split", "label",
        "class_name", "width", "height", "mode", "sha256", "exact_duplicate",
    ]
    write_csv(out / "data_manifest.csv", rows, manifest_fields)
    write_csv(out / "excluded_images.csv", excluded, ["path", "reason"])

    manifest_df = pd.DataFrame(rows)
    active_df = manifest_df[manifest_df["split"].isin(["train", "validation", "test"])]
    cross_dup = int((active_df.groupby("sha256")["split"].nunique() > 1).sum())

    sample_X, sample_y = load_sample_xy_arrays(manifest_df, "train", max_items=8)
    class_weights = compute_train_class_weights(manifest_df)

    all_splits = ("train", "validation", "test", "excluded_original_val", "excluded_test_overlap")
    counts = {
        s: dict(Counter(r["class_name"] for r in rows if r["split"] == s))
        for s in all_splits
    }
    mode_counts = dict(Counter(r["mode"] for r in rows))

    save_example_figure(manifest_df, out / "figure1_examples.png")
    save_distribution_figure(counts, out / "figure1b_class_distribution.png")

    summary = {
        "data_root": str(root),
        "seed": SEED,
        "positive_class": "PNEUMONIA",
        "negative_class": "NORMAL",
        "label_mapping": {"NORMAL": 0, "PNEUMONIA": 1},
        "input_size": [IMAGE_SIZE[0], IMAGE_SIZE[1], 3],
        "sample_X_shape": list(sample_X.shape),
        "sample_X_dtype": str(sample_X.dtype),
        "sample_y_shape": list(sample_y.shape),
        "sample_y_dtype": str(sample_y.dtype),
        "train_validation_rule": (
            "class-stratified 80/20 split by identifiable pneumonia person ID or SHA-256 hash "
            "within Kaggle train; Kaggle test held out; original 16-image val excluded from tuning; "
            "training images sharing a person ID/hash with test excluded"
        ),
        "counts": counts,
        "total_scanned_images": len(rows),
        "unreadable_count": len(excluded),
        "original_color_modes": mode_counts,
        "exact_duplicate_entries": int(sum(r["exact_duplicate"] for r in rows)),
        "cross_split_exact_duplicates": cross_dup,
        "train_class_weights": class_weights,
        "preprocessing": {
            "cnn": "RGB, resize 224x224, float32 / 255.0",
            "vgg16": "RGB, resize 224x224, keras.applications.vgg16.preprocess_input",
            "mobilenetv2": "RGB, resize 224x224, keras.applications.mobilenet_v2.preprocess_input",
        },
        "training_augmentation": "RandomRotation(±9 deg), RandomTranslation(±5%), RandomZoom(±5%), constant black fill; applied to training split only",
    }
    (out / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return manifest_df, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/chest_xray")
    parser.add_argument("--output", default="outputs")
    args = parser.parse_args()
    _, summary = run_prepare_data(args.data, args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
