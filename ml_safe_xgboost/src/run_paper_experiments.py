import json
import os
import sys
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = str(Path(__file__).resolve().parent.parent)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
from scipy.stats import binomtest
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from xgboost import XGBClassifier

try:
    from data_split import DATA_PATH, LABEL_NAMES, RANDOM_STATE, load_and_split_data
    from features import BASE_FEATURES, ClinicalFeatureEngineer, EXTENDED_CLINICAL_FEATURES
    from clinical_safety import (
        apply_clinical_safety_batch,
        apply_temperature_scaling,
        compute_ece,
        compute_ood_bounds,
        fit_temperature_scaler,
        load_safety_config,
        predict_with_thresholds,
        tune_safety_thresholds,
    )
except ImportError:
    from src.data_split import DATA_PATH, LABEL_NAMES, RANDOM_STATE, load_and_split_data
    from src.features import BASE_FEATURES, ClinicalFeatureEngineer, EXTENDED_CLINICAL_FEATURES
    from src.clinical_safety import (
        apply_clinical_safety_batch,
        apply_temperature_scaling,
        compute_ece,
        compute_ood_bounds,
        fit_temperature_scaler,
        load_safety_config,
        predict_with_thresholds,
        tune_safety_thresholds,
    )

OUT_DIR = "reports/paper_experiments"
MODEL_PATH = "models/optimized_xgboost_pipeline.joblib"
SAFETY_CONFIG_PATH = "models/clinical_safety_config.json"

os.makedirs(OUT_DIR, exist_ok=True)


def eval_metrics(name: str, y_true, y_pred, probs) -> dict:
    """Compute standardized paper benchmark metrics for a model/configuration."""
    y_arr = np.asarray(y_true, dtype=int)
    pred_arr = np.asarray(y_pred, dtype=int)
    probs_arr = np.asarray(probs, dtype=float)
    cm = confusion_matrix(y_arr, pred_arr, labels=[0, 1, 2])
    y_bin = label_binarize(y_arr, classes=[0, 1, 2])

    brier = float(
        np.mean([brier_score_loss(y_bin[:, i], probs_arr[:, i]) for i in range(3)])
    )
    ece = compute_ece(y_arr, probs_arr)["top_label_ece"]

    try:
        macro_auc = float(roc_auc_score(y_bin, probs_arr, average="macro"))
        high_auc = float(roc_auc_score(y_bin[:, 0], probs_arr[:, 0]))
    except ValueError:
        macro_auc = float("nan")
        high_auc = float("nan")

    return {
        "Model": name,
        "Accuracy": float(accuracy_score(y_arr, pred_arr)),
        "Macro_Precision": float(
            precision_score(y_arr, pred_arr, average="macro", zero_division=0)
        ),
        "Macro_Recall": float(
            recall_score(y_arr, pred_arr, average="macro", zero_division=0)
        ),
        "Macro_F1": float(f1_score(y_arr, pred_arr, average="macro", zero_division=0)),
        "High_Recall": float(
            recall_score(y_arr, pred_arr, labels=[0], average="macro", zero_division=0)
        ),
        "High_Precision": float(
            precision_score(y_arr, pred_arr, labels=[0], average="macro", zero_division=0)
        ),
        "High_ROC_AUC": high_auc,
        "Macro_ROC_AUC": macro_auc,
        "Macro_Brier": brier,
        "Top_ECE": ece,
        "High_to_Low_Misses": int(cm[0, 1]),
        "High_to_Mid_Misses": int(cm[0, 2]),
        "Mid_to_Low_Misses": int(cm[2, 1]),
    }


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Exact McNemar binomial test comparing correctness of two classifiers."""
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    b_only_a = int(np.sum(correct_a & ~correct_b))
    c_only_b = int(np.sum(~correct_a & correct_b))
    total = b_only_a + c_only_b
    p_value = (
        float(binomtest(min(b_only_a, c_only_b), n=total, p=0.5).pvalue)
        if total > 0
        else 1.0
    )
    return {
        "model_a_only_correct": b_only_a,
        "model_b_only_correct": c_only_b,
        "discordant_pairs": total,
        "p_value": p_value,
    }


def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    n_boot: int = 1000,
    seed: int = RANDOM_STATE,
) -> dict:
    """Compute 95% percentile bootstrap confidence intervals on the test set."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    stats = {
        "accuracy": [],
        "macro_f1": [],
        "high_recall": [],
        "high_roc_auc": [],
        "macro_brier": [],
    }
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        pr = probs[idx]
        yb = label_binarize(yt, classes=[0, 1, 2])
        stats["accuracy"].append(accuracy_score(yt, yp))
        stats["macro_f1"].append(f1_score(yt, yp, average="macro", zero_division=0))
        stats["high_recall"].append(
            recall_score(yt, yp, labels=[0], average="macro", zero_division=0)
        )
        if len(np.unique(yb[:, 0])) == 2:
            stats["high_roc_auc"].append(roc_auc_score(yb[:, 0], pr[:, 0]))
        stats["macro_brier"].append(
            np.mean([brier_score_loss(yb[:, i], pr[:, i]) for i in range(3)])
        )

    summary = {}
    for k, vals in stats.items():
        arr = np.asarray(vals, dtype=float)
        summary[k] = {
            "mean": float(np.mean(arr)),
            "ci_95_low": float(np.percentile(arr, 2.5)),
            "ci_95_high": float(np.percentile(arr, 97.5)),
        }
    return summary


def run_experiments():
    print("Loading 70/10/20 splits and deployed Safe-XGBoost artifacts...")
    splits = load_and_split_data(DATA_PATH, random_state=RANDOM_STATE)
    df_all = splits["df"]
    X_train, X_val, X_test = splits["X_train"], splits["X_val"], splits["X_test"]
    y_train = splits["y_train"].to_numpy()
    y_val = splits["y_val"].to_numpy()
    y_test = splits["y_test"].to_numpy()

    safe_model = joblib.load(MODEL_PATH)
    safety_config = load_safety_config(SAFETY_CONFIG_PATH)

    # ==========================================================
    # 1. MULTI-MODEL BENCHMARK (SAME 70/10/20 SPLIT)
    # ==========================================================
    print("\n[1/5] Running multi-model benchmark...")
    benchmark_models = {
        "Logistic Regression (Baseline)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("features", ClinicalFeatureEngineer()),
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=400, random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
        "Extra Trees": Pipeline([
            ("features", ClinicalFeatureEngineer()),
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", ExtraTreesClassifier(n_estimators=400, random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
        "HistGradientBoosting": Pipeline([
            ("features", ClinicalFeatureEngineer()),
            ("clf", HistGradientBoostingClassifier(max_iter=400, random_state=RANDOM_STATE)),
        ]),
        "MLP Neural Network": Pipeline([
            ("features", ClinicalFeatureEngineer()),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=RANDOM_STATE)),
        ]),
        "Baseline XGBoost (6 Vitals, Argmax)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            (
                "xgb",
                XGBClassifier(
                    objective="multi:softprob",
                    num_class=3,
                    eval_metric="mlogloss",
                    n_estimators=600,
                    max_depth=5,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.9,
                    min_child_weight=3,
                    reg_alpha=0.01,
                    reg_lambda=10,
                    random_state=RANDOM_STATE,
                    n_jobs=4,
                    tree_method="hist",
                ),
            ),
        ]),
    }

    benchmark_rows = []
    baseline_xgb_preds = None
    for name, pipe in benchmark_models.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)
        if name.startswith("Baseline XGBoost"):
            baseline_xgb_preds = preds
        benchmark_rows.append(eval_metrics(name, y_test, preds, probs))

    safe_raw_probs = safe_model.predict_proba(X_test)
    safe_raw_preds = np.argmax(safe_raw_probs, axis=1)
    benchmark_rows.append(
        eval_metrics("Safe-XGBoost (ML Argmax Only)", y_test, safe_raw_preds, safe_raw_probs)
    )

    safe_out = apply_clinical_safety_batch(X_test, safe_raw_probs, safety_config)
    safe_preds = safe_out["predictions"]
    safe_cal_probs = safe_out["calibrated_probabilities"]
    benchmark_rows.append(
        eval_metrics(
            "MAATRICARE Safe-XGBoost (+ Calibration + Threshold + Red-Flags)",
            y_test,
            safe_preds,
            safe_cal_probs,
        )
    )

    benchmark_df = pd.DataFrame(benchmark_rows)
    benchmark_df.to_csv(os.path.join(OUT_DIR, "01_model_benchmark.csv"), index=False)

    # ==========================================================
    # 2. ABLATION STUDY (INCLUDING EXTENDED CLINICAL FEATURES)
    # ==========================================================
    print("[2/5] Running ablation study...")
    ablation_rows = []

    # Step 1: Baseline 6 vitals
    ablation_rows.append(benchmark_rows[-3])  # Baseline XGBoost

    # Step 2: + Hemodynamic features & native NaN (unweighted default XGB)
    pipe_feat = Pipeline([
        ("features", ClinicalFeatureEngineer()),
        (
            "xgb",
            XGBClassifier(
                objective="multi:softprob",
                num_class=3,
                eval_metric="mlogloss",
                n_estimators=600,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.9,
                min_child_weight=3,
                reg_alpha=0.01,
                reg_lambda=10,
                random_state=RANDOM_STATE,
                n_jobs=4,
                tree_method="hist",
            ),
        ),
    ])
    pipe_feat.fit(X_train, y_train)
    ablation_rows.append(
        eval_metrics(
            "+ Hemodynamic Features & Native NaN",
            y_test,
            pipe_feat.predict(X_test),
            pipe_feat.predict_proba(X_test),
        )
    )

    # Step 3: + Optuna + Sample Weights (Raw ML argmax)
    ablation_rows.append(
        eval_metrics(
            "+ Optuna & Cost-Sensitive Weights (ML Argmax)",
            y_test,
            safe_raw_preds,
            safe_raw_probs,
        )
    )

    # Step 4: + Calibration + Thresholds (without deterministic red flags)
    cal_thresh_preds = predict_with_thresholds(
        safe_cal_probs,
        safety_config["tau_high"],
        safety_config["tau_non_low"],
    )
    ablation_rows.append(
        eval_metrics(
            "+ Temperature Scaling & Asymmetric Thresholds",
            y_test,
            cal_thresh_preds,
            safe_cal_probs,
        )
    )

    # Step 5: + Deterministic Vital-Sign Red-Flag Overrides (Full Safe System)
    ablation_rows.append(
        eval_metrics(
            "+ Deterministic Clinical Red-Flag Overrides (Full System)",
            y_test,
            safe_preds,
            safe_cal_probs,
        )
    )

    # Step 6: Extended Clinical Features (BS_mmolL + Comorbidities + Native NaN)
    ext_cols = BASE_FEATURES + EXTENDED_CLINICAL_FEATURES
    df_ext = df_all[ext_cols].apply(pd.to_numeric, errors="coerce")
    eng_tr = ClinicalFeatureEngineer().transform(X_train)
    eng_va = ClinicalFeatureEngineer().transform(X_val)
    eng_te = ClinicalFeatureEngineer().transform(X_test)
    X_ext_tr = pd.concat([eng_tr, df_ext.iloc[splits["train_idx"]][EXTENDED_CLINICAL_FEATURES]], axis=1)
    X_ext_va = pd.concat([eng_va, df_ext.iloc[splits["val_idx"]][EXTENDED_CLINICAL_FEATURES]], axis=1)
    X_ext_te = pd.concat([eng_te, df_ext.iloc[splits["test_idx"]][EXTENDED_CLINICAL_FEATURES]], axis=1)

    xgb_ext = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        n_estimators=600,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.9,
        min_child_weight=3,
        reg_alpha=0.01,
        reg_lambda=10,
        random_state=RANDOM_STATE,
        n_jobs=4,
        tree_method="hist",
    )
    sw_map = safety_config.get("sample_weights", {"high_weight": 1.0, "mid_weight": 1.0})
    sw_ext = np.asarray(
        [
            sw_map["high_weight"] if l == 0 else (sw_map["mid_weight"] if l == 2 else 1.0)
            for l in y_train
        ]
    )
    xgb_ext.fit(X_ext_tr, y_train, sample_weight=sw_ext)
    ext_raw_probs = xgb_ext.predict_proba(X_ext_te)
    ext_val_probs = xgb_ext.predict_proba(X_ext_va)
    ext_temp = fit_temperature_scaler(ext_val_probs, y_val)
    ext_cal_val = apply_temperature_scaling(ext_val_probs, ext_temp)
    ext_thresh = tune_safety_thresholds(ext_cal_val, y_val, target_high_recall=0.985)
    ext_safety_cfg = {
        "temperature": ext_temp,
        "tau_high": ext_thresh["tau_high"],
        "tau_non_low": ext_thresh["tau_non_low"],
        "ood_bounds": compute_ood_bounds(X_train),
    }
    ext_safe_out = apply_clinical_safety_batch(X_test, ext_raw_probs, ext_safety_cfg)
    ablation_rows.append(
        eval_metrics(
            "Extended Model (+ BS_mmolL & Medical History + Safety)",
            y_test,
            ext_safe_out["predictions"],
            ext_safe_out["calibrated_probabilities"],
        )
    )

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(os.path.join(OUT_DIR, "02_ablation_study.csv"), index=False)

    # ==========================================================
    # 3. STATISTICAL VALIDATION (BOOTSTRAP CIs & MCNEMAR TEST)
    # ==========================================================
    print("[3/5] Running bootstrap 95% CIs and McNemar's test...")
    ci_baseline = bootstrap_confidence_intervals(
        y_test, baseline_xgb_preds, benchmark_models["Baseline XGBoost (6 Vitals, Argmax)"].predict_proba(X_test)
    )
    ci_safe = bootstrap_confidence_intervals(y_test, safe_preds, safe_cal_probs)

    high_mask = y_test == 0
    mcnemar_overall = mcnemar_test(y_test, baseline_xgb_preds, safe_preds)
    mcnemar_high_recall = mcnemar_test(
        y_test[high_mask], baseline_xgb_preds[high_mask], safe_preds[high_mask]
    )

    stat_summary = {
        "bootstrap_resamples": 1000,
        "baseline_6vitals_ci_95": ci_baseline,
        "maatricare_safe_xgboost_ci_95": ci_safe,
        "mcnemar_overall_accuracy": mcnemar_overall,
        "mcnemar_high_risk_recall": mcnemar_high_recall,
    }
    with open(os.path.join(OUT_DIR, "03_statistical_validation.json"), "w") as f:
        json.dump(stat_summary, f, indent=4)

    # ==========================================================
    # 4. LEAVE-ONE-DATASET-OUT (LODO) EXTERNAL VALIDATION
    # ==========================================================
    print("[4/5] Running Leave-One-Dataset-Out (LODO) validation...")
    lodo_rows = []
    sources = sorted(df_all["source"].unique())
    best_xgb_params = safe_model.named_steps["xgb"].get_params()
    clean_xgb_params = {
        k: best_xgb_params[k]
        for k in [
            "n_estimators",
            "max_depth",
            "learning_rate",
            "subsample",
            "colsample_bytree",
            "min_child_weight",
            "gamma",
            "reg_alpha",
            "reg_lambda",
        ]
    }

    for held_out_source in sources:
        tr_mask = df_all["source"] != held_out_source
        te_mask = df_all["source"] == held_out_source

        X_lodo_tr = splits["X"].loc[tr_mask]
        y_lodo_tr = splits["y"].loc[tr_mask].to_numpy()
        X_lodo_te = splits["X"].loc[te_mask]
        y_lodo_te = splits["y"].loc[te_mask].to_numpy()

        lodo_pipe = Pipeline([
            ("features", ClinicalFeatureEngineer()),
            (
                "xgb",
                XGBClassifier(
                    objective="multi:softprob",
                    num_class=3,
                    eval_metric="mlogloss",
                    random_state=RANDOM_STATE,
                    n_jobs=4,
                    tree_method="hist",
                    **clean_xgb_params,
                ),
            ),
        ])
        lodo_pipe.fit(X_lodo_tr, y_lodo_tr)
        lodo_probs = lodo_pipe.predict_proba(X_lodo_te)
        lodo_safe = apply_clinical_safety_batch(X_lodo_te, lodo_probs, safety_config)
        lodo_preds = lodo_safe["predictions"]

        high_rec = float(
            recall_score(y_lodo_te, lodo_preds, labels=[0], average="macro", zero_division=0)
        )
        high_prec = float(
            precision_score(y_lodo_te, lodo_preds, labels=[0], average="macro", zero_division=0)
        )
        # Binary High vs Non-High AUC (robust even when Mid class count is 0)
        y_bin_high = (y_lodo_te == 0).astype(int)
        high_auc = (
            float(roc_auc_score(y_bin_high, lodo_probs[:, 0]))
            if len(np.unique(y_bin_high)) == 2
            else float("nan")
        )
        lodo_rows.append({
            "Held_Out_Cohort": held_out_source,
            "Train_Rows": int(len(X_lodo_tr)),
            "Test_Rows": int(len(X_lodo_te)),
            "Accuracy": float(accuracy_score(y_lodo_te, lodo_preds)),
            "Macro_F1": float(f1_score(y_lodo_te, lodo_preds, average="macro", zero_division=0)),
            "High_Recall": high_rec,
            "High_Precision": high_prec,
            "High_vs_Rest_ROC_AUC": high_auc,
            "High_to_Low_Misses": int(np.sum((y_lodo_te == 0) & (lodo_preds == 1))),
        })

    lodo_df = pd.DataFrame(lodo_rows)
    lodo_df.to_csv(os.path.join(OUT_DIR, "04_lodo_cohort_validation.csv"), index=False)

    # ==========================================================
    # 5. SUBGROUP FAIRNESS ANALYSIS (AGE & COHORT ON TEST SET)
    # ==========================================================
    print("[5/5] Running subgroup fairness analysis & generating paper figures...")
    test_meta = df_all.iloc[splits["test_idx"]].copy().reset_index(drop=True)
    test_meta["y_true"] = y_test
    test_meta["y_pred"] = safe_preds
    test_meta["age_group"] = pd.cut(
        test_meta["Age"],
        bins=[0, 19.99, 34.99, 120],
        labels=["Adolescent (<20)", "Standard (20-34)", "Advanced (>=35)"],
    )

    subgroup_rows = []
    for col in ["age_group", "source"]:
        for val, grp in test_meta.groupby(col, observed=False):
            if len(grp) == 0:
                continue
            yt = grp["y_true"].to_numpy()
            yp = grp["y_pred"].to_numpy()
            subgroup_rows.append({
                "Subgroup_Type": col,
                "Subgroup": str(val),
                "Support": int(len(grp)),
                "Accuracy": float(accuracy_score(yt, yp)),
                "Macro_F1": float(f1_score(yt, yp, average="macro", zero_division=0)),
                "High_Recall": float(
                    recall_score(yt, yp, labels=[0], average="macro", zero_division=0)
                ),
                "High_to_Low_Misses": int(np.sum((yt == 0) & (yp == 1))),
            })

    subgroup_df = pd.DataFrame(subgroup_rows)
    subgroup_df.to_csv(os.path.join(OUT_DIR, "05_subgroup_fairness.csv"), index=False)

    # ==========================================================
    # 6. PAPER FIGURES (DCA, SAFETY TRADEOFF, ABLATION)
    # ==========================================================
    # Figure 1: Decision Curve Analysis (High Risk vs Rest)
    thresholds = np.linspace(0.05, 0.70, 50)
    y_high_true = (y_test == 0).astype(int)
    prevalence = float(np.mean(y_high_true))
    p_high_cal = safe_cal_probs[:, 0]

    net_benefit_model = []
    net_benefit_all = []
    for pt in thresholds:
        treat = p_high_cal >= pt
        tp = np.sum(treat & (y_high_true == 1))
        fp = np.sum(treat & (y_high_true == 0))
        n = len(y_high_true)
        nb = (tp / n) - (fp / n) * (pt / (1.0 - pt))
        nb_all = prevalence - (1.0 - prevalence) * (pt / (1.0 - pt))
        net_benefit_model.append(nb)
        net_benefit_all.append(nb_all)

    plt.figure(figsize=(8.5, 5.5))
    plt.plot(thresholds, net_benefit_model, linewidth=2.5, label="MAATRICARE Safe-XGBoost")
    plt.plot(thresholds, net_benefit_all, linestyle="--", label="Escalate All Patients")
    plt.axhline(0, color="black", linestyle=":", label="Escalate None")
    plt.ylim(-0.05, prevalence + 0.05)
    plt.xlabel("High-Risk Escalation Threshold Probability")
    plt.ylabel("Net Benefit (High-Risk Triage)")
    plt.title("Decision Curve Analysis (High-Risk Maternal Triage)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig1_decision_curve_high_risk.png"), dpi=300)
    plt.close()

    # Figure 2: Safety Tradeoff Curve (High Recall vs High->Low Misses across tau_high)
    tau_grid = np.linspace(0.10, 0.60, 26)
    recalls = []
    h2l_misses = []
    over_triage = []
    for t_h in tau_grid:
        preds_t = predict_with_thresholds(safe_cal_probs, float(t_h), safety_config["tau_non_low"])
        recalls.append(recall_score(y_test, preds_t, labels=[0], average="macro", zero_division=0))
        h2l_misses.append(int(np.sum((y_test == 0) & (preds_t == 1))))
        over_triage.append(float(np.mean((y_test == 1) & (preds_t == 0))))

    fig, ax1 = plt.subplots(figsize=(9, 5.5))
    ax1.plot(tau_grid, recalls, marker="o", color="tab:blue", label="High-Risk Recall")
    ax1.axvline(
        safety_config["tau_high"],
        color="tab:green",
        linestyle="--",
        label=f"Selected tau_high = {safety_config['tau_high']:.3f}",
    )
    ax1.set_xlabel("High-Risk Threshold (tau_high)")
    ax1.set_ylabel("High-Risk Recall", color="tab:blue")
    ax1.set_ylim(0.88, 1.01)

    ax2 = ax1.twinx()
    ax2.plot(tau_grid, h2l_misses, marker="s", color="tab:red", linestyle="-.", label="High->Low Misses (Count)")
    ax2.set_ylabel("High -> Low Misses (Count)", color="tab:red")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center left")
    plt.title("Clinical Safety Tradeoff: High-Risk Sensitivity vs. Under-Triage Misses")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig2_safety_tradeoff_curve.png"), dpi=300)
    plt.close()

    # Figure 3: Ablation Comparison Chart
    plt.figure(figsize=(10, 5.5))
    x = np.arange(len(ablation_df))
    width = 0.25
    plt.bar(x - width, ablation_df["Accuracy"], width, label="Accuracy")
    plt.bar(x, ablation_df["Macro_F1"], width, label="Macro F1")
    plt.bar(x + width, ablation_df["High_Recall"], width, label="High-Risk Recall")
    plt.xticks(
        x,
        ["Baseline\n(6 Vitals)", "+Hemodynamic\n& Native NaN", "+Optuna &\nWeights", "+Calib &\nThresholds", "+Red-Flag\nOverrides", "Extended\n(+BS/Hist)"],
        rotation=15,
    )
    plt.ylim(0.90, 1.005)
    plt.ylabel("Score")
    plt.title("Ablation Study on 70/10/20 Grouped Stratified Test Set")
    plt.legend(loc="lower right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig3_ablation_comparison.png"), dpi=300)
    plt.close()

    print("\nPaper experiments completed successfully. Outputs saved in:", OUT_DIR)


if __name__ == "__main__":
    run_experiments()
