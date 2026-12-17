"""Small, reproducible CNN hyperparameter search using validation ROC-AUC."""
import argparse
import json
from pathlib import Path
import tensorflow as tf
from .data import build_dataset, calculate_class_weights
from .models import build_cnn
from .utils import set_seed, timestamp, write_json


def run_search(data_dir, output_dir, config_seed=42, trials=6):
    set_seed(config_seed)
    train_ds, labels, _ = build_dataset(Path(data_dir) / "train", training=True, seed=config_seed)
    val_ds, _, _ = build_dataset(Path(data_dir) / "val")
    candidates = [
        {"filters": (16, 32, 64), "dropout": 0.25, "learning_rate": 1e-3},
        {"filters": (32, 64, 128), "dropout": 0.35, "learning_rate": 1e-3},
        {"filters": (32, 64, 128), "dropout": 0.50, "learning_rate": 3e-4},
        {"filters": (32, 64, 128), "dropout": 0.25, "learning_rate": 3e-4},
        {"filters": (16, 32, 64), "dropout": 0.40, "learning_rate": 3e-4},
        {"filters": (32, 64, 128), "dropout": 0.40, "learning_rate": 1e-4},
    ][:trials]
    results = []
    run_dir = Path(output_dir) / f"search-{timestamp()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    weights = calculate_class_weights(labels)
    for index, params in enumerate(candidates, start=1):
        tf.keras.backend.clear_session()
        set_seed(config_seed + index)
        model = build_cnn(filters=params["filters"], dropout=params["dropout"])
        model.compile(
            optimizer=tf.keras.optimizers.Adam(params["learning_rate"]),
            loss="binary_crossentropy",
            metrics=[tf.keras.metrics.AUC(name="roc_auc")],
        )
        history = model.fit(
            train_ds, validation_data=val_ds, epochs=12,
            callbacks=[tf.keras.callbacks.EarlyStopping(
                monitor="val_roc_auc", mode="max", patience=3,
                restore_best_weights=True)],
            class_weight=weights, verbose=1,
        )
        best_auc = max(history.history.get("val_roc_auc", [0.0]))
        results.append({"trial": index, "params": params, "best_val_roc_auc": float(best_auc)})
    results.sort(key=lambda item: item["best_val_roc_auc"], reverse=True)
    write_json({"seed": config_seed, "trials": results, "selection_metric": "validation ROC-AUC"},
               run_dir / "search_results.json")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--output-dir", default="artifacts/tuning")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=6)
    args = parser.parse_args()
    if not 1 <= args.trials <= 6:
        parser.error("--trials must be between 1 and 6")
    print(json.dumps(run_search(args.data_dir, args.output_dir, args.seed, args.trials), indent=2))


if __name__ == "__main__":
    main()
