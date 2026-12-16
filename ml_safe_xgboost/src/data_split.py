import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

DATA_PATH = "data/processed/master_maternal_risk_dataset_clean.csv"

FEATURES = [
    "Age",
    "SBP",
    "DBP",
    "Temp_F",
    "HR",
    "BMI",
]

LABEL_MAP = {
    "High": 0,
    "Low": 1,
    "Mid": 2,
}

LABEL_NAMES = ["High", "Low", "Mid"]

RANDOM_STATE = 42


def load_and_split_data(
    data_path: str = DATA_PATH,
    random_state: int = RANDOM_STATE,
):
    """Load dataset and create grouped stratified 70/10/20 train/val/test splits.

    Rows sharing identical six-feature profiles are grouped together so no
    feature profile appears in more than one split.
    """
    df = pd.read_csv(data_path)
    df = df.dropna(subset=["risk_original"]).copy()
    df["risk_original"] = df["risk_original"].astype(str).str.strip()

    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    y = df["risk_original"].map(LABEL_MAP)

    valid = y.notna()
    df_valid = df.loc[valid].reset_index(drop=True)
    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].astype(int).reset_index(drop=True)

    groups = (
        df_valid[FEATURES]
        .astype(str)
        .agg("|".join, axis=1)
        .reset_index(drop=True)
    )

    # 80% development (train + val) / 20% held-out test
    outer_cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=random_state,
    )
    dev_idx, test_idx = next(outer_cv.split(X, y, groups))

    # Split the 80% development set into 7/8 train (70% total) and 1/8 val (10% total)
    val_cv = StratifiedGroupKFold(
        n_splits=8,
        shuffle=True,
        random_state=random_state,
    )
    train_rel_idx, val_rel_idx = next(
        val_cv.split(X.iloc[dev_idx], y.iloc[dev_idx], groups.iloc[dev_idx])
    )
    train_idx = dev_idx[train_rel_idx]
    val_idx = dev_idx[val_rel_idx]

    train_groups = set(groups.iloc[train_idx])
    val_groups = set(groups.iloc[val_idx])
    test_groups = set(groups.iloc[test_idx])

    overlap_train_val = train_groups & val_groups
    overlap_train_test = train_groups & test_groups
    overlap_val_test = val_groups & test_groups

    if overlap_train_val or overlap_train_test or overlap_val_test:
        raise ValueError(
            "Identical feature profiles leaked across splits: "
            f"train&val={len(overlap_train_val)}, "
            f"train&test={len(overlap_train_test)}, "
            f"val&test={len(overlap_val_test)}"
        )

    return {
        "df": df_valid,
        "X": X,
        "y": y,
        "groups": groups,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "X_train": X.iloc[train_idx],
        "X_val": X.iloc[val_idx],
        "X_test": X.iloc[test_idx],
        "y_train": y.iloc[train_idx],
        "y_val": y.iloc[val_idx],
        "y_test": y.iloc[test_idx],
        "groups_train": groups.iloc[train_idx],
        "groups_val": groups.iloc[val_idx],
        "groups_test": groups.iloc[test_idx],
    }
