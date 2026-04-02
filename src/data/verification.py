"""
Data integrity verification.

Checks that image files exist, labels are valid, and there is no patient
leakage between splits.
"""

from pathlib import Path

import pandas as pd

from src.config import LABEL_ANEMIC, LABEL_NORMAL, SPLITS_DIR


def verify_split_integrity(
    splits_dir: str | Path = SPLITS_DIR,
    image_root: str | Path | None = None,
) -> dict[str, list[str]]:
    """Run all integrity checks on the data splits.

    Returns:
        Dict mapping check names to lists of issues (empty = passed).
    """
    splits_dir = Path(splits_dir)
    issues: dict[str, list[str]] = {}

    # Load splits
    try:
        train = pd.read_csv(splits_dir / "train.csv")
        val = pd.read_csv(splits_dir / "val.csv")
        test = pd.read_csv(splits_dir / "test.csv")
    except FileNotFoundError as e:
        return {"file_missing": [str(e)]}

    # 1. Check required columns
    col_issues = []
    required = {"image_path", "label", "patient_id"}
    for name, df in [("train", train), ("val", val), ("test", test)]:
        missing = required - set(df.columns)
        if missing:
            col_issues.append(f"{name}.csv missing columns: {missing}")
    issues["columns"] = col_issues

    # 2. Check label values
    label_issues = []
    valid_labels = {LABEL_NORMAL, LABEL_ANEMIC}
    for name, df in [("train", train), ("val", val), ("test", test)]:
        invalid = set(df["label"].unique()) - valid_labels
        if invalid:
            label_issues.append(f"{name}.csv has invalid labels: {invalid}")
    issues["labels"] = label_issues

    # 3. Check patient leakage between splits
    leakage_issues = []
    train_patients = set(train["patient_id"])
    val_patients = set(val["patient_id"])
    test_patients = set(test["patient_id"])

    tv_overlap = train_patients & val_patients
    tt_overlap = train_patients & test_patients
    vt_overlap = val_patients & test_patients

    if tv_overlap:
        leakage_issues.append(
            f"Train-Val patient overlap ({len(tv_overlap)}): {tv_overlap}"
        )
    if tt_overlap:
        leakage_issues.append(
            f"Train-Test patient overlap ({len(tt_overlap)}): {tt_overlap}"
        )
    if vt_overlap:
        leakage_issues.append(
            f"Val-Test patient overlap ({len(vt_overlap)}): {vt_overlap}"
        )
    issues["leakage"] = leakage_issues

    # 4. Check image files exist (if root provided)
    file_issues = []
    if image_root:
        image_root = Path(image_root)
        for name, df in [("train", train), ("val", val), ("test", test)]:
            for _, row in df.iterrows():
                img_path = image_root / row["image_path"]
                if not img_path.exists():
                    file_issues.append(f"{name}: missing {img_path}")
            if len(file_issues) > 20:
                file_issues.append("... (truncated, too many missing files)")
                break
    issues["files"] = file_issues

    # 5. Print summary
    total_issues = sum(len(v) for v in issues.values())
    if total_issues == 0:
        print("✅ All integrity checks passed!")
    else:
        print(f"⚠️  Found {total_issues} issue(s):")
        for check, check_issues in issues.items():
            if check_issues:
                print(f"\n  [{check}]")
                for issue in check_issues:
                    print(f"    • {issue}")

    return issues


def print_split_stats(splits_dir: str | Path = SPLITS_DIR) -> None:
    """Print class distribution for each split."""
    splits_dir = Path(splits_dir)
    print("\n── Split Statistics ──")
    for name in ("train", "val", "test"):
        csv_path = splits_dir / f"{name}.csv"
        if not csv_path.exists():
            print(f"  {name}: not found")
            continue
        df = pd.read_csv(csv_path)
        n_patients = df["patient_id"].nunique()
        anemic = (df["label"] == LABEL_ANEMIC).sum()
        normal = (df["label"] == LABEL_NORMAL).sum()
        print(
            f"  {name:5s}: {len(df):>5d} images | {n_patients:>4d} patients | "
            f"anemic={anemic} ({anemic/len(df):.0%}) normal={normal} ({normal/len(df):.0%})"
        )
