import json
import shutil
import joblib
import logging
import pandas as pd
from pathlib import Path
from typing import Any, Final
from datetime import datetime
from dataclasses import asdict

from src.models.const import (
    ExperimentResult,
    ExperimentSummaryColumn,
    MODEL_EXT, 
    METRICS_EXT, 
    SUMMARY_CSV_NAME, 
    SAVED_MODELS_DIR, 
    REPORTS_DIR, 
    METRICS_DIR,
)
from src.utils.time_utils import get_current_timestamp_for_filename
from src.utils.run_utils import ensure_dir_exists, get_run_id_from_env, resolve_run_path

logger = logging.getLogger(__name__)


def save_model(
    model: Any,
    model_name: str,
    output_dir: Path = SAVED_MODELS_DIR,
    model_ext: str = MODEL_EXT
) -> Path:
    """Save a trained model or pipeline to a joblib file.

    Args:
        model (Any): The fitted model or pipeline to save.
        model_name (str): Unique name for the model file.
        output_dir (Path): The directory where the model file should be saved.

    Returns:
        Path: The path to the saved model file.
    """
    ensure_dir_exists(output_dir)
    file_path = output_dir / f"{model_name}{model_ext}"

    logger.info(f"Saving model to {file_path}...")
    joblib.dump(model, file_path)

    return file_path


def load_model(file_path: Path) -> Any:
    """Load a model or pipeline from a joblib file.

    Args:
        file_path (Path): The path to the joblib file containing the model or pipeline.

    Returns:
        Any: The loaded model or pipeline.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Model file not found at {file_path}")
    
    logger.info(f"Loading model from {file_path}...")
    return joblib.load(file_path)
    

def cleanup_experiment_results_dirs(
    run_id: str | None = None,
    base_reports_dir: Path = REPORTS_DIR,
    base_metrics_dir: Path = METRICS_DIR,
    summary_csv_name: str = SUMMARY_CSV_NAME
) -> None:
    """
    Delete existing experiment metrics directories and summary CSV file for a given run if they exist.

    Args:
        run_id (str | None): The unique run ID. If None, it will be resolved from the environment variable.
        base_reports_dir (Path): The base directory for reports.
        base_metrics_dir (Path): The base directory for metrics.
        summary_csv_name (str): The name of the summary CSV file.

    Returns:
        None
    """
    resolved_run_id = run_id if run_id is not None else get_run_id_from_env()

    # Resolve paths for metrics and reports
    resolved_metrics_dir = resolve_run_path(
        target_path=base_metrics_dir, 
        run_id=resolved_run_id, 
        base_dir=base_reports_dir
    )
    resolved_summary_dir = resolve_run_path(
        target_path=base_reports_dir, 
        run_id=resolved_run_id, 
        base_dir=base_reports_dir
    )
    resolved_summary_csv_path = resolved_summary_dir / summary_csv_name

    # Delete existing metrics directory
    if resolved_metrics_dir.exists():
        shutil.rmtree(resolved_metrics_dir)
        logger.info(f"Deleted existing metrics directory at '{resolved_metrics_dir}'.")

    # Delete existing summary CSV file
    if resolved_summary_csv_path.exists():
        resolved_summary_csv_path.unlink(missing_ok=True)
        logger.info(f"Deleted existing summary CSV file at '{resolved_summary_csv_path}'.")


def save_experiment_results(
    experiment_result: ExperimentResult,
    experiment_name: str,
    run_id: str | None = None,
    base_metrics_dir: Path = METRICS_DIR,
    base_reports_dir: Path = REPORTS_DIR,
    metrics_ext: str = METRICS_EXT,
    summary_csv_name: str = SUMMARY_CSV_NAME,
) -> None:
    """
    Save detailed experiment metrics and parameters to JSON.
    Create or update an experiment summary CSV file.

    Args:
        experiment_result (ExperimentResult): The experiment results object containing metrics and parameters to save.
        experiment_name (str): The name of the experiment.
        run_id (str | None): The unique run ID. If None, it will be resolved from the environment variable.
        base_metrics_dir (Path): The directory for detailed JSON report.
        base_reports_dir (Path): The base directory of reports and the summary CSV.
        metrics_ext (str): The file extension for the JSON report.
        summary_csv_name (str): The name of the summary CSV file.

    Returns:
        None
    """
    # Resolve run_id if not provided
    resolved_run_id = run_id if run_id is not None else get_run_id_from_env()

    # Resolve run-specific paths for metrics and reports
    resolved_metrics_dir = resolve_run_path(
        target_path=base_metrics_dir, 
        run_id=resolved_run_id, 
        base_dir=base_reports_dir
    )
    resolved_summary_dir = resolve_run_path(
        target_path=base_reports_dir, 
        run_id=resolved_run_id, 
        base_dir=base_reports_dir
    )
    
    # Save metrics to JSON and update summary CSV
    _save_metrics_to_json(experiment_result, experiment_name, resolved_metrics_dir, metrics_ext)
    _update_summary_results(experiment_result, resolved_summary_dir, summary_csv_name)


def _save_metrics_to_json(
    experiment_result: ExperimentResult,
    experiment_name: str,
    target_dir: Path,
    extension: str
) -> None:
    """Save experiment metrics and parameters to a JSON file.
    
    Args:
        experiment_result (ExperimentResult): The experiment results object containing metrics and parameters to save.
        experiment_name (str): The name of the experiment.
        target_dir (Path): The directory where the JSON file should be saved.
        extension (str): The file extension for the JSON file.

    Returns:
        None
    """
    ensure_dir_exists(target_dir)

    current_timestamp = get_current_timestamp_for_filename()
    target_path = target_dir / f"{experiment_name}_{current_timestamp}{extension}"

    logger.info(f"Saving experiment metrics to {target_path}...")
    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(asdict(experiment_result), f, indent=4)


def _update_summary_results(
    experiment_result: ExperimentResult,
    summary_dir: Path,
    summary_csv_name: str
) -> None:
    """Append experiment results to the global summary CSV file.

    Args:
        experiment_result (ExperimentResult): The experiment results object containing metrics and parameters to save.
        summary_dir (Path): The directory where the global summary CSV file is saved.
        summary_csv_name (str): The name of the global summary CSV file.

    Returns:
        None
    """
    ensure_dir_exists(summary_dir)
    summary_path = summary_dir / summary_csv_name

    summary_row = {
        ExperimentSummaryColumn.ALGORITHM: experiment_result.algorithm.value,
        ExperimentSummaryColumn.VARIANT: experiment_result.variant_name,
        ExperimentSummaryColumn.TIMESTAMP: experiment_result.timestamp,
        ExperimentSummaryColumn.DURATION_SECONDS: experiment_result.duration_seconds,
        ExperimentSummaryColumn.FEATURES_COUNT: len(experiment_result.feature_names)
    }

    for k, v in experiment_result.mean_metrics.items():
        summary_row[f"mean_{k}"] = v
    for k, v in experiment_result.std_metrics.items():
        summary_row[f"std_{k}"] = v

    df_row = pd.DataFrame([summary_row])
    
    header = not summary_path.exists()
    df_row.to_csv(summary_path, mode="a", index=False, header=header)
    logger.info(f"Experiment summary updated in {summary_path}")
