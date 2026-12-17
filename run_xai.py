import argparse
import json
import math
import os
import platform
import time
from importlib.metadata import version as pkg_version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import tensorflow as tf

from models import IMAGE_SIZE, LAST_CONV_LAYERS, SEED, preprocess_tensor
from prepare_data import CLASSES, compute_train_class_weights


def load_image_pair(img_path, model_name):
    raw = tf.io.read_file(str(img_path))
    decoded = tf.io.decode_image(raw, channels=3, expand_animations=False)
    decoded.set_shape((None, None, 3))
    resized = tf.image.resize(tf.cast(decoded, tf.float32), IMAGE_SIZE)
    rgb = np.clip(resized.numpy(), 0.0, 255.0).astype(np.float32)
    preprocessed = preprocess_tensor(resized, model_name).numpy()
    return rgb, preprocessed


def select_cases(preds_df, model_name):
    sub = preds_df[(preds_df["model"] == model_name) & (preds_df["split"] == "test")].copy()
    sub["predicted"] = (sub["p_pneumonia"] >= 0.5).astype(int)

    def _outcome(r):
        if r["label"] == 0 and r["predicted"] == 0:
            return "TN"
        if r["label"] == 1 and r["predicted"] == 1:
            return "TP"
        if r["label"] == 0 and r["predicted"] == 1:
            return "FP"
        return "FN"

    sub["outcome"] = sub.apply(_outcome, axis=1)
    picks = []
    sort_rules = {
        "TN": ("p_pneumonia", True),
        "TP": ("p_pneumonia", False),
        "FP": ("p_pneumonia", False),
        "FN": ("p_pneumonia", True),
    }
    for outcome, (col, asc) in sort_rules.items():
        pool = sub[sub["outcome"] == outcome].sort_values([col, "path"], ascending=[asc, True])
        if not pool.empty:
            picks.append(pool.iloc[0:1])
    if not picks:
        raise ValueError("No test predictions available to select XAI cases.")
    return pd.concat(picks, ignore_index=True)


def compute_gradcam(model, model_name, preprocessed_img, target_class=1):
    conv_layer_name = LAST_CONV_LAYERS[model_name]
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(conv_layer_name).output, model.get_layer("logits").output],
    )
    img_batch = tf.convert_to_tensor(preprocessed_img[None], dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_outputs, logits = grad_model(img_batch, training=False)
        target_score = logits[:, 0] if target_class == 1 else -logits[:, 0]

    grads = tape.gradient(target_score, conv_outputs)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(conv_outputs * weights, axis=-1))[0]
    cam = tf.image.resize(cam[..., None], IMAGE_SIZE, method="bilinear")[..., 0].numpy()
    raw_max = float(cam.max())
    raw_mean = float(cam.mean())
    norm_cam = (cam / raw_max) if raw_max > 1e-8 else np.zeros(IMAGE_SIZE, dtype=np.float32)
    return norm_cam, raw_max, raw_mean


def compute_rise(model, preprocessed_img, target_class=1, masks=1000, grid=8, p_keep=0.5, batch_size=64, seed=SEED):
    rng = np.random.default_rng(seed)
    h, w = IMAGE_SIZE
    cell_h = math.ceil(h / grid)
    cell_w = math.ceil(w / grid)
    up_h = (grid + 1) * cell_h
    up_w = (grid + 1) * cell_w

    weighted_sum = np.zeros((h, w), dtype=np.float64)
    mask_sum = np.zeros((h, w), dtype=np.float64)

    for start in range(0, masks, batch_size):
        n = min(batch_size, masks - start)
        small = (rng.random((n, grid + 1, grid + 1, 1)) < p_keep).astype(np.float32)
        upsampled = tf.image.resize(small, (up_h, up_w), method="bilinear").numpy()[..., 0]

        dx = rng.integers(0, cell_h, size=n)
        dy = rng.integers(0, cell_w, size=n)
        cropped = np.empty((n, h, w), dtype=np.float32)
        for idx in range(n):
            cropped[idx] = upsampled[idx, dx[idx]:dx[idx] + h, dy[idx]:dy[idx] + w]

        masked_batch = preprocessed_img[None] * cropped[..., None]
        probs = model.predict(masked_batch, verbose=0).reshape(-1)
        if target_class == 0:
            probs = 1.0 - probs

        weighted_sum += np.einsum("n,nij->ij", probs, cropped)
        mask_sum += cropped.sum(axis=0)

    saliency = weighted_sum / np.maximum(mask_sum, 1e-8)
    saliency -= saliency.min()
    max_val = float(saliency.max())
    return (saliency / max_val).astype(np.float32) if max_val > 1e-8 else np.zeros(IMAGE_SIZE, dtype=np.float32)


def deletion_drop(model, logit_model, preprocessed_img, heatmap, base_prob, base_logit, fraction=0.15):
    flat = heatmap.reshape(-1)
    k = max(1, int(round(fraction * flat.size)))
    top_idx = np.argpartition(flat, -k)[-k:]
    keep_mask = np.ones(flat.size, dtype=np.float32)
    keep_mask[top_idx] = 0.0
    keep_mask = keep_mask.reshape(IMAGE_SIZE)[..., None]
    masked = preprocessed_img * keep_mask
    new_prob = float(model.predict(masked[None], verbose=0).reshape(-1)[0])
    new_logit = float(logit_model(masked[None], training=False).numpy().reshape(-1)[0])
    return float(base_prob - new_prob), float(base_logit - new_logit)


def corner_ablation_test(model, logit_model, preprocessed_img, patch_size=48):
    base_prob = float(model.predict(preprocessed_img[None], verbose=0).reshape(-1)[0])
    base_logit = float(logit_model(preprocessed_img[None], training=False).numpy().reshape(-1)[0])

    ul = preprocessed_img.copy()
    ul[:patch_size, :patch_size, :] = 0.0
    ul_prob = float(model.predict(ul[None], verbose=0).reshape(-1)[0])
    ul_logit = float(logit_model(ul[None], training=False).numpy().reshape(-1)[0])

    ur = preprocessed_img.copy()
    ur[:patch_size, -patch_size:, :] = 0.0
    ur_prob = float(model.predict(ur[None], verbose=0).reshape(-1)[0])
    ur_logit = float(logit_model(ur[None], training=False).numpy().reshape(-1)[0])

    return {
        "base_prob": round(base_prob, 6),
        "base_logit": round(base_logit, 4),
        "upper_left_48x48_masked_prob": round(ul_prob, 6),
        "upper_left_48x48_masked_logit": round(ul_logit, 4),
        "upper_left_logit_drop": round(base_logit - ul_logit, 4),
        "upper_right_48x48_masked_prob": round(ur_prob, 6),
        "upper_right_48x48_masked_logit": round(ur_logit, 4),
        "upper_right_logit_drop": round(base_logit - ur_logit, 4),
    }


def save_single_xai_figure(rgb, heat, out_path, method_name, case_row, explained_class="PNEUMONIA"):
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1))
    stem = Path(case_row.path).name
    axes[0].imshow(rgb.astype(np.uint8))
    axes[0].set_title(f"Original ({case_row.outcome})\nTrue: {CLASSES[case_row.label]} | Pred: {CLASSES[case_row.predicted]}", fontsize=9)

    im1 = axes[1].imshow(heat, cmap="jet", vmin=0.0, vmax=1.0)
    axes[1].set_title(f"{method_name} Saliency Map\nExplained Class: {explained_class}", fontsize=9)

    axes[2].imshow(rgb.astype(np.uint8))
    axes[2].imshow(heat, cmap="jet", alpha=0.42, vmin=0.0, vmax=1.0)
    axes[2].set_title(f"Overlay | P(PNEUMONIA) = {case_row.p_pneumonia:.3f}\n{stem}", fontsize=9)

    for ax in axes:
        ax.axis("off")

    cbar = fig.colorbar(im1, ax=axes.ravel().tolist(), shrink=0.82, pad=0.02)
    cbar.set_label("Relative Attribution (0–1, per image)", fontsize=8.5)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_method_grid(case_items, key, method_title, out_path):
    n = len(case_items)
    fig, axes = plt.subplots(n, 3, figsize=(12.6, 3.8 * n))
    if n == 1:
        axes = axes[None, :]
    for row_idx, item in enumerate(case_items):
        c = item["case"]
        rgb = item["rgb"]
        heat = item[key]
        fname = Path(c.path).name

        axes[row_idx, 0].imshow(rgb.astype(np.uint8))
        axes[row_idx, 0].set_title(
            f"{c.outcome} | {fname}\nTrue={CLASSES[c.label]} | Pred={CLASSES[c.predicted]} | P={c.p_pneumonia:.3f}",
            fontsize=8.2,
        )
        im = axes[row_idx, 1].imshow(heat, cmap="jet", vmin=0.0, vmax=1.0)
        axes[row_idx, 1].set_title(f"{method_title} Heatmap\n(Target: PNEUMONIA)", fontsize=8.5)

        axes[row_idx, 2].imshow(rgb.astype(np.uint8))
        axes[row_idx, 2].imshow(heat, cmap="jet", alpha=0.42, vmin=0.0, vmax=1.0)
        axes[row_idx, 2].set_title(f"{method_title} Overlay", fontsize=8.5)
        for col_idx in range(3):
            axes[row_idx, col_idx].axis("off")

    fig.subplots_adjust(left=0.02, right=0.89, top=0.92, bottom=0.02, wspace=0.14, hspace=0.28)
    cax = fig.add_axes([0.91, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Normalized Attribution (0–1)", fontsize=9)
    fig.suptitle(f"{method_title} Explanations on Held-Out Test Cases (Explained Class: PNEUMONIA)", fontsize=11.5, y=0.98)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_comparison_grid(case_items, out_path):
    n = len(case_items)
    fig, axes = plt.subplots(n, 3, figsize=(11.5, 3.6 * n))
    if n == 1:
        axes = axes[None, :]
    for row_idx, item in enumerate(case_items):
        c = item["case"]
        rgb = item["rgb"]
        fname = Path(c.path).name

        axes[row_idx, 0].imshow(rgb.astype(np.uint8))
        axes[row_idx, 0].set_title(
            f"{c.outcome} | {fname}\nTrue={CLASSES[c.label]} | Pred={CLASSES[c.predicted]} | P={c.p_pneumonia:.3f}",
            fontsize=8.5,
        )
        axes[row_idx, 1].imshow(rgb.astype(np.uint8))
        axes[row_idx, 1].imshow(item["gradcam"], cmap="jet", alpha=0.42, vmin=0.0, vmax=1.0)
        axes[row_idx, 1].set_title("Grad-CAM (Target: PNEUMONIA)", fontsize=8.5)

        axes[row_idx, 2].imshow(rgb.astype(np.uint8))
        axes[row_idx, 2].imshow(item["rise"], cmap="jet", alpha=0.42, vmin=0.0, vmax=1.0)
        axes[row_idx, 2].set_title("RISE (Target: PNEUMONIA, N=1000)", fontsize=8.5)
        for col_idx in range(3):
            axes[row_idx, col_idx].axis("off")

    fig.suptitle("Comparison of Grad-CAM vs. RISE on Identical Test Cases & Model", fontsize=11.5, y=1.01)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def update_environment_json(out):
    manifest_df = pd.read_csv(out / "data_manifest.csv")
    class_weights = compute_train_class_weights(manifest_df)
    libs = {}
    for pkg in ("tensorflow", "keras", "scikit-learn", "scipy", "numpy", "pandas", "matplotlib", "pillow", "kagglehub"):
        try:
            libs[pkg] = pkg_version(pkg)
        except Exception:
            pass
    env_info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "seed": SEED,
        "batch_size": 32,
        "class_weights": class_weights,
        "gpu": [str(d) for d in tf.config.list_physical_devices("GPU")],
        "cpu_count": os.cpu_count(),
        "libraries": libs,
    }
    (out / "environment.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")


def run_xai_pipeline(output_dir="outputs", model_name=None, rise_masks=1000):
    out = Path(output_dir)
    if model_name is None:
        model_name = json.loads((out / "selected_model.json").read_text(encoding="utf-8"))["selected_model_by_validation_f1"]

    ckpt_path = out / "checkpoints" / f"{model_name}.keras"
    model = tf.keras.models.load_model(ckpt_path, compile=False)
    logit_model = tf.keras.Model(inputs=model.inputs, outputs=model.get_layer("logits").output)
    preds_df = pd.read_csv(out / "predictions.csv")

    cases_df = select_cases(preds_df, model_name)
    cases_df.to_csv(out / "cases.csv", index=False)

    _, first_img = load_image_pair(cases_df.iloc[0]["path"], model_name)
    _ = compute_gradcam(model, model_name, first_img, target_class=1)
    _ = model.predict(first_img[None], verbose=0)

    case_items = []
    per_case_metrics = []
    rng_del = np.random.default_rng(SEED)

    for case in cases_df.itertuples():
        rgb, img = load_image_pair(case.path, model_name)
        live_prob = float(model.predict(img[None], verbose=0).reshape(-1)[0])
        live_logit = float(logit_model(img[None], training=False).numpy().reshape(-1)[0])
        assert abs(live_prob - case.p_pneumonia) < 1e-4, f"Input mismatch: {live_prob} vs {case.p_pneumonia}"

        stem = Path(case.path).stem

        t0 = time.perf_counter()
        gcam_map, gcam_raw_max, gcam_raw_mean = compute_gradcam(model, model_name, img, target_class=1)
        gcam_sec = time.perf_counter() - t0

        t0 = time.perf_counter()
        rise_map = compute_rise(model, img, target_class=1, masks=rise_masks, grid=8, p_keep=0.5, batch_size=64, seed=SEED)
        rise_sec = time.perf_counter() - t0

        rise_map_alt = compute_rise(model, img, target_class=1, masks=rise_masks, grid=8, p_keep=0.5, batch_size=64, seed=SEED + 66)
        r_pearson = float(pearsonr(rise_map.ravel(), rise_map_alt.ravel())[0])
        r_spearman = float(spearmanr(rise_map.ravel(), rise_map_alt.ravel())[0])
        gcam_rise_corr = float(pearsonr(gcam_map.ravel(), rise_map.ravel())[0])

        gcam_drop, gcam_logit_drop = deletion_drop(model, logit_model, img, gcam_map, live_prob, live_logit, fraction=0.15)
        rise_drop, rise_logit_drop = deletion_drop(model, logit_model, img, rise_map, live_prob, live_logit, fraction=0.15)
        rand_map = rng_del.random(IMAGE_SIZE).astype(np.float32)
        rand_drop, rand_logit_drop = deletion_drop(model, logit_model, img, rand_map, live_prob, live_logit, fraction=0.15)

        corner_check = corner_ablation_test(model, logit_model, img, patch_size=48)

        save_single_xai_figure(rgb, gcam_map, out / f"gradcam_{case.outcome}_{stem}.png", "Grad-CAM", case, "PNEUMONIA")
        save_single_xai_figure(rgb, rise_map, out / f"rise_{case.outcome}_{stem}.png", "RISE", case, "PNEUMONIA")

        case_items.append({"case": case, "rgb": rgb, "gradcam": gcam_map, "rise": rise_map})
        per_case_metrics.append(
            {
                "outcome": case.outcome,
                "filename": Path(case.path).name,
                "true_label": CLASSES[case.label],
                "predicted_label": CLASSES[case.predicted],
                "p_pneumonia": float(case.p_pneumonia),
                "live_p_pneumonia": round(live_prob, 8),
                "live_logit": round(live_logit, 4),
                "gradcam_seconds": round(gcam_sec, 4),
                "gradcam_raw_max": round(gcam_raw_max, 4),
                "gradcam_raw_mean": round(gcam_raw_mean, 4),
                "rise_seconds": round(rise_sec, 3),
                "rise_seed_stability_pearson": round(r_pearson, 4),
                "rise_seed_stability_spearman": round(r_spearman, 4),
                "gradcam_vs_rise_pearson": round(gcam_rise_corr, 4),
                "deletion_15pct_prob_drop_gradcam": round(gcam_drop, 4),
                "deletion_15pct_prob_drop_rise": round(rise_drop, 4),
                "deletion_15pct_prob_drop_random": round(rand_drop, 4),
                "deletion_15pct_logit_drop_gradcam": round(gcam_logit_drop, 4),
                "deletion_15pct_logit_drop_rise": round(rise_logit_drop, 4),
                "deletion_15pct_logit_drop_random": round(rand_logit_drop, 4),
                "corner_ablation_48x48": corner_check,
            }
        )

    fp_sub = preds_df[(preds_df["model"] == model_name) & (preds_df["split"] == "test") & (preds_df["label"] == 0) & (preds_df["p_pneumonia"] >= 0.5)]
    fp_ul_flips, fp_ur_flips = 0, 0
    fp_ul_drops, fp_ur_drops = [], []
    for row in fp_sub.itertuples():
        _, fp_img = load_image_pair(row.path, model_name)
        res = corner_ablation_test(model, logit_model, fp_img, patch_size=48)
        fp_ul_drops.append(res["upper_left_logit_drop"])
        fp_ur_drops.append(res["upper_right_logit_drop"])
        if res["upper_left_48x48_masked_prob"] < 0.5:
            fp_ul_flips += 1
        if res["upper_right_48x48_masked_prob"] < 0.5:
            fp_ur_flips += 1

    save_method_grid(case_items, "gradcam", "Grad-CAM", out / "figure3_gradcam_cases.png")
    save_method_grid(case_items, "rise", "RISE", out / "figure4_rise_cases.png")
    save_comparison_grid(case_items, out / "figure5_xai_comparison.png")
    update_environment_json(out)

    xai_summary = {
        "explained_model": model_name,
        "checkpoint": str(ckpt_path),
        "explained_class": "PNEUMONIA (class 1)",
        "gradcam_config": {
            "target_layer": LAST_CONV_LAYERS[model_name],
            "target_output": "pre-sigmoid logit (logits[:, 0])",
            "normalization": "ReLU + per-image min-max [0, 1]",
        },
        "rise_config": {
            "masks": rise_masks,
            "grid": "8x8 (with random spatial crop on 9x9 upsampled grid)",
            "p_keep": 0.5,
            "baseline": "0.0 in model-preprocessed space (ImageNet mean mid-gray)",
            "normalization": "per-pixel mask-coverage division + per-image min-max [0, 1]",
            "seeds_tested": [SEED, SEED + 66],
        },
        "fp_corner_ablation_summary": {
            "total_fp_images": int(len(fp_sub)),
            "upper_left_48x48_flipped_to_normal": fp_ul_flips,
            "upper_left_mean_logit_drop": round(float(np.mean(fp_ul_drops)), 4),
            "upper_right_48x48_flipped_to_normal": fp_ur_flips,
            "upper_right_mean_logit_drop": round(float(np.mean(fp_ur_drops)), 4),
        },
        "cases": per_case_metrics,
    }
    (out / "xai_metrics.json").write_text(json.dumps(xai_summary, indent=2), encoding="utf-8")
    print("\n=== XAI Metrics ===")
    print(json.dumps(xai_summary, indent=2))
    return xai_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--model", default=None)
    parser.add_argument("--masks", type=int, default=1000)
    args = parser.parse_args()
    run_xai_pipeline(args.output, args.model, args.masks)


if __name__ == "__main__":
    main()
