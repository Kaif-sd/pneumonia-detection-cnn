import argparse, json, re, shutil
from collections import Counter
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

CLASSES = ("NORMAL", "PNEUMONIA")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

def patient_group(filename):
    match = re.search(r"(person\d+)", filename.lower())
    return match.group(1) if match else Path(filename).stem.lower()

def collect_images(directory):
    rows = []
    for label in CLASSES:
        folder = directory / label
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing class directory: {folder}")
        rows.extend((p, label, patient_group(p.name)) for p in sorted(folder.rglob("*"))
                    if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not rows:
        raise ValueError(f"No supported images found under {directory}")
    return rows

def prepare_data(data_dir, output_dir, val_size=0.15, seed=42):
    source, output = Path(data_dir), Path(output_dir)
    train_rows = collect_images(source / "train")
    test_rows = collect_images(source / "test")
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    train_idx, val_idx = next(splitter.split(train_rows, [r[1] for r in train_rows],
                                              [r[2] for r in train_rows]))
    partitions = {"train": [train_rows[i] for i in train_idx],
                  "val": [train_rows[i] for i in val_idx], "test": test_rows}
    overlap = {r[2] for r in partitions["train"]} & {r[2] for r in partitions["val"]}
    if overlap:
        raise RuntimeError(f"Patient-group leakage: {sorted(overlap)[:5]}")
    summary = {"seed": seed, "validation_size": val_size,
               "group_overlap_train_val": len(overlap), "splits": {}}
    for split, rows in partitions.items():
        summary["splits"][split] = {
            "total": len(rows), "classes": dict(Counter(r[1] for r in rows))}
        for source_path, label, _ in rows:
            target = output / split / label / source_path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, target)
    output.mkdir(parents=True, exist_ok=True)
    (output / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(prepare_data(args.data_dir, args.output_dir, args.val_size, args.seed), indent=2))

if __name__ == "__main__":
    main()
