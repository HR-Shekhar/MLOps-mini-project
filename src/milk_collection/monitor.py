"""Monitoring (PSI drift, group MAE), v2 retraining, promotion rule, and holdout predictions."""

from pathlib import Path
from typing import Any, Dict, List
import joblib
import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
import yaml

from src.milk_collection.clean import clean_dataframe
from src.milk_collection.train import build_pipeline
from src.milk_collection.utils import compute_sha256, load_params


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between expected (train) and actual (later)."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    # Use quantile-based bin edges from the expected distribution
    quantiles = np.linspace(0, 1, bins + 1)
    bin_edges = np.unique(np.quantile(expected, quantiles))
    if len(bin_edges) < 2:
        return 0.0
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    expected_counts, _ = np.histogram(expected, bins=bin_edges)
    actual_counts, _ = np.histogram(actual, bins=bin_edges)

    expected_pct = np.clip(expected_counts / len(expected), 1e-6, None)
    actual_pct = np.clip(actual_counts / len(actual), 1e-6, None)

    psi_value = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return round(float(psi_value), 4)


def run_monitoring_and_retrain(repo_root: str = ".") -> Dict[str, Any]:
    """Run Stage 4: PSI drift, slice MAE, v2 retraining, promotion rule, and holdout predictions."""
    root_path = Path(repo_root).resolve()
    params = load_params(str(root_path / "params.yaml"))

    raw_train_path = root_path / params["paths"]["raw_train"]
    raw_later_path = root_path / params["paths"]["raw_later"]
    raw_holdout_path = root_path / params["paths"]["raw_holdout"]
    model_path = root_path / params["paths"]["model_path"]
    predictions_path = root_path / params["paths"]["predictions_path"]
    findings_path = root_path / params["paths"]["findings"]

    # Load and clean datasets
    train_raw = pd.read_csv(raw_train_path)
    clean_train, median_buff = clean_dataframe(train_raw, is_train=True)

    later_raw = pd.read_csv(raw_later_path)
    clean_later, _ = clean_dataframe(later_raw, is_train=False, buffalo_median=median_buff)

    numeric_cols: List[str] = params["features"]["numeric"]
    categorical_cols: List[str] = params["features"]["categorical"]
    feature_cols = numeric_cols + categorical_cols
    target_col: str = params["features"]["target"]
    cluster_col: str = params["features"]["cluster_column"]
    date_col: str = params["features"]["date_column"]

    # 1. Compute PSI for every numeric column (10 bins)
    psi_results: Dict[str, float] = {}
    for col in numeric_cols:
        psi_results[col] = compute_psi(clean_train[col].values, clean_later[col].values, bins=10)

    most_drifted_feature = max(psi_results, key=psi_results.get)
    print("PSI results:", psi_results)
    print("Most drifted feature:", most_drifted_feature)

    # 2. Load v1 model and compute MAE on later.csv per village_cluster
    v1_model = joblib.load(model_path)
    clean_later["v1_pred"] = v1_model.predict(clean_later[feature_cols])

    mae_by_group: Dict[str, float] = {}
    for group_val in ["Cluster A", "Cluster B", "Cluster C"]:
        subset = clean_later[clean_later[cluster_col] == group_val]
        group_mae = float(mean_absolute_error(subset[target_col], subset["v1_pred"]))
        mae_by_group[group_val] = round(group_mae, 4)

    worst_served_group = max(mae_by_group, key=mae_by_group.get)
    print("MAE by group:", mae_by_group)
    print("Worst served group:", worst_served_group)

    # 3. Sort later.csv by date and split 70% / 30%
    later_sorted = clean_later.drop(columns=["v1_pred"]).sort_values(date_col).reset_index(drop=True)
    split_idx = int(len(later_sorted) * 0.70)
    later_first_70 = later_sorted.iloc[:split_idx]
    later_last_30 = later_sorted.iloc[split_idx:]

    retrain_df = pd.concat([clean_train, later_first_70], ignore_index=True)

    # Train v2 on cleaned train + first 70% of later.csv
    v2_model = build_pipeline(Ridge(alpha=1.0, random_state=42), numeric_cols, categorical_cols)
    v2_model.fit(retrain_df[feature_cols], retrain_df[target_col])

    # Evaluate v1 and v2 on the last 30% of later.csv
    v1_check_preds = v1_model.predict(later_last_30[feature_cols])
    v2_check_preds = v2_model.predict(later_last_30[feature_cols])

    mae_v1_on_check = round(float(mean_absolute_error(later_last_30[target_col], v1_check_preds)), 4)
    mae_v2_on_check = round(float(mean_absolute_error(later_last_30[target_col], v2_check_preds)), 4)

    # 4. Promotion rule: promote v2 only if its MAE is at least 8% lower than v1's
    threshold_mae = 0.92 * mae_v1_on_check
    if mae_v2_on_check <= threshold_mae:
        decision = "promote"
    else:
        decision = "keep"

    print(f"MAE v1 on check (last 30%): {mae_v1_on_check}")
    print(f"MAE v2 on check (last 30%): {mae_v2_on_check} (8% threshold <= {threshold_mae:.4f})")
    print(f"Promotion decision: {decision}")

    # 5. Log v2 to MLflow and register version 2
    db_path = (root_path / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")

    with open(findings_path, "r", encoding="utf-8") as f:
        findings_data = yaml.safe_load(f)

    experiment_name = findings_data["tracking"]["experiment_name"]
    registered_model_name = findings_data["tracking"]["registered_model_name"]
    mlflow.set_experiment(experiment_name)

    data_sha256 = compute_sha256(str(raw_train_path))
    with mlflow.start_run(run_name="v2_retrained") as run:
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("model_type", "Ridge_v2_retrained")
        mlflow.log_param("retrain_rows", len(retrain_df))
        mlflow.log_metric("mae_v1_on_check", mae_v1_on_check)
        mlflow.log_metric("mae_v2_on_check", mae_v2_on_check)
        mlflow.log_metric("mae", mae_v2_on_check)
        mlflow.sklearn.log_model(
            sk_model=v2_model,
            artifact_path="model",
            serialization_format="cloudpickle",
        )
        v2_run_id = run.info.run_id

    client = MlflowClient()
    reg_v2 = mlflow.register_model(model_uri=f"runs:/{v2_run_id}/model", name=registered_model_name)
    v2_version = str(reg_v2.version)

    if decision == "promote":
        client.set_registered_model_alias(name=registered_model_name, alias="champion", version=v2_version)
        champion_model = v2_model
        champion_version = int(v2_version)
        joblib.dump(champion_model, model_path)
        print(f"Promoted v2 (version {v2_version}) to @champion and updated {model_path}")
    else:
        champion_model = v1_model
        champion_version = int(findings_data["tracking"]["champion_version"])
        print(f"Kept v1 (version {champion_version}) as @champion")

    # 6. Predict holdout_features.csv using @champion
    holdout_df = pd.read_csv(raw_holdout_path)
    holdout_preds = champion_model.predict(holdout_df[feature_cols])

    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame({
        "record_id": holdout_df["record_id"],
        "prediction": np.round(holdout_preds, 4),
    })
    out_df.to_csv(predictions_path, index=False)
    print(f"Saved {len(out_df)} holdout predictions to {predictions_path}")

    # 7. Update findings.yaml and reports/findings.yaml
    monitoring_section = {
        "psi": psi_results,
        "most_drifted_feature": most_drifted_feature,
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_served_group,
        "mae_v1_on_check": mae_v1_on_check,
        "mae_v2_on_check": mae_v2_on_check,
        "decision": decision,
    }

    for f_path in [findings_path, root_path / "findings.yaml"]:
        if f_path.is_file():
            with open(f_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            data["tracking"]["champion_version"] = champion_version
            data["monitoring"] = monitoring_section
            with open(f_path, "w", encoding="utf-8") as f:
                yaml.dump(data, f, sort_keys=False)
            print(f"Updated monitoring section in {f_path}")

    return monitoring_section


if __name__ == "__main__":
    run_monitoring_and_retrain()
