import logging

from src.utils.logging_config import setup_logging
from src.models.experiment_orchestrator import ExperimentOrchestrator
from src.models.const import ModelAlgorithm
from src.data.file_loader import load_csv_data
from src.utils.const import (
    PROCESSED_DATA_DIR, 
    PROCESSED_FEATURES_DATASET_FILENAME, 
    LOGS_DIR,
    EXPERIMENT_RUN_LOG_FILENAME,
)
from src.utils.time_utils import get_current_timestamp_for_filename
from src.utils.run_utils import get_run_id_from_env, is_run_id_in_env, ensure_dir_exists

logger = logging.getLogger(__name__)


def _setup_logging_for_experiment() -> None:
    """Setup logging configuration for the experiment run."""
    # Get the current run ID from the environment variable or a default value
    current_run_id = get_run_id_from_env()
    # If the run ID is not set in the environment, append a timestamp to default value to ensure uniqueness
    if not is_run_id_in_env():
        current_run_id = f"{current_run_id}_{get_current_timestamp_for_filename()}"
    
    log_filename = f"{EXPERIMENT_RUN_LOG_FILENAME}_{current_run_id}.log"
    log_file_path = LOGS_DIR / log_filename
    ensure_dir_exists(LOGS_DIR)
    setup_logging(log_file=log_file_path)


def run_full_experiment() -> None:
    """Run full experiment for all algorithms."""
    logger.info(' --- Starting full experiment ---')

    # Load processed dataset
    data_path = PROCESSED_DATA_DIR / PROCESSED_FEATURES_DATASET_FILENAME
    data = load_csv_data(data_path)

    # Extract all ModelAlgorithms into list
    all_experiment_algorithms: list[ModelAlgorithm] = list(ModelAlgorithm)

    # Create ExperimentOrchestrator and run full experiment
    experiment_orchestrator = ExperimentOrchestrator(data)
    experiment_orchestrator.run_full_experiment(algorithms=all_experiment_algorithms)


if __name__ == "__main__":
    _setup_logging_for_experiment()
    run_full_experiment()