import argparse
import shutil
from pathlib import Path

from prepare_data import run_prepare_data
from train_eval import run_training_and_evaluation
from run_xai import run_xai_pipeline


def clean_stale_outputs(out_dir):
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/chest_xray")
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--masks", type=int, default=1000)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()

    if args.clean:
        clean_stale_outputs(args.output)

    run_prepare_data(args.data, args.output)
    manifest_path = str(Path(args.output) / "data_manifest.csv")
    _, selected_model = run_training_and_evaluation(manifest_path, args.output, batch_size=args.batch_size)
    run_xai_pipeline(args.output, model_name=selected_model, rise_masks=args.masks)


if __name__ == "__main__":
    main()
