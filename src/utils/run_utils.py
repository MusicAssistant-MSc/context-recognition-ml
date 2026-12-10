from uuid import uuid4
import os
from pathlib import Path
import argparse

from src.utils.time_utils import get_current_timestamp_for_filename
from src.utils.const import CliArgsConfigKeys, PIPELINE_RUN_ID_ENV_VAR, PIPELINE_RUN_ID_ENV_VAR_DEFAULT


def generate_run_id() -> str:
    """Generate a unique run ID based on the current UTC timestamp and a random UUID.

    Returns:
        str: A unique run ID.
    """
    timestamp = get_current_timestamp_for_filename()
    unique_id = uuid4().hex[:8]  # Use the first 8 characters of the UUID
    return f"{timestamp}_{unique_id}"


def get_run_id_from_env() -> str:
    """Retrieve the run ID from the environment variable, or return a default value if not set.
    
    Returns:
        str: The run ID from the environment variable or a default value.
    """
    run_id = os.environ.get(PIPELINE_RUN_ID_ENV_VAR, "").strip()
    return run_id if run_id else PIPELINE_RUN_ID_ENV_VAR_DEFAULT


def is_run_id_in_env() -> bool:
    """Check if the run ID environment variable is set and not empty.

    Returns:
        bool: True if the run ID environment variable is set and not empty, False otherwise.
    """
    return bool(os.environ.get(PIPELINE_RUN_ID_ENV_VAR, "").strip())


def resolve_run_path(target_path: Path, run_id: str, base_dir: Path) -> Path:
    """Resolve the full path for a file or directory within the run-specific directory.

    Args:
        target_path (Path): The relative path to the target file or directory.
        run_id (str): The unique run ID.
        base_dir (Path): The base directory for the run-specific files.

    Returns:
        Path: The resolved full path for the target file or directory.
    """
    try:
        # Ensure the target_path is relative to the base_dir
        relative_target_path = target_path.relative_to(base_dir)
    except ValueError as e:
        raise ValueError(f"Target path '{target_path}' is not relative to base directory '{base_dir}'.") from e
    
    return base_dir / run_id / relative_target_path


def parse_args(description: str, *flag_groups: list[dict[str, str]]) -> argparse.Namespace:
    """Parse command-line arguments for the pipeline.

    Args:
        description (str): Description of the command-line interface.
        *flag_groups (list[dict[str, str]]): Variable number of argument flag groups.

    Returns:
        argparse.Namespace: Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(description=description)
    exclusive_groups: dict[str, argparse._MutuallyExclusiveGroup] = {}
    
    for group in flag_groups:
        if isinstance(group, list):
            for flag in group:
                # Check if the flag belongs to an exclusive group
                exclusive_group_name = flag.get(CliArgsConfigKeys.EXCLUSIVE_GROUP)
                
                if exclusive_group_name:
                    # Create the exclusive group if it doesn't exist yet
                    if exclusive_group_name not in exclusive_groups:
                        exclusive_groups[exclusive_group_name] = parser.add_mutually_exclusive_group()
                    add_to_target = exclusive_groups[exclusive_group_name]
                else:
                    add_to_target = parser
                
                # Add the argument to the appropriate target (parser or exclusive group)
                add_to_target.add_argument(
                    flag.get(CliArgsConfigKeys.NAME),
                    dest=flag.get(CliArgsConfigKeys.DEST),
                    action=flag.get(CliArgsConfigKeys.ACTION),
                    help=flag.get(CliArgsConfigKeys.HELP)
                )
        else:
            parser.add_argument(
                group.get(CliArgsConfigKeys.NAME),
                dest=group.get(CliArgsConfigKeys.DEST),
                action=group.get(CliArgsConfigKeys.ACTION),
                help=group.get(CliArgsConfigKeys.HELP)
            )

    return parser.parse_args()


def build_cli_str_args(args: argparse.Namespace, flag_group: list[dict[str, str]]) -> list[str]:
    """Build a list of command-line string arguments based on the provided argparse.Namespace and flag group.

    Args:
        args (argparse.Namespace): Parsed command-line arguments.
        flag_group (list[dict[str, str]]): A list of argument flag dictionaries.

    Returns:
        list[str]: A list of command-line string arguments.
    """
    return [
        flag.get(CliArgsConfigKeys.NAME)
        for flag in flag_group
        if getattr(args, flag.get(CliArgsConfigKeys.DEST), False)
    ]


def ensure_dir_exists(path: str | Path) -> bool:
    """Ensure that the specified directory or file parent directory exists; create it if it does not.

    Args:
        path (str | Path): The path to the directory or file to check or create.

    Returns:
        bool: True if the directory exists or was created successfully, False otherwise.
    """
    str_path = os.fspath(path)
    path = Path(path)

    if path.exists():
        return True
    if str_path.endswith(('/', '\\')) or not path.suffix:
        dir_path = path
    else:
        dir_path = path.parent

    try:
        dir_path.mkdir(parents=True, exist_ok=True)
        return True
    except OSError:
        return False