import logging
import os
from datetime import datetime
from re import sub
from typing import Optional

logging.getLogger("numba").setLevel(logging.WARNING)


def init_results_directory(
    model_name: str,
    logging_flag: bool,
    results_mode: str,
    scenario_name: Optional[str] = None,
    timestamp: Optional[str] = None,
) -> str:
    if results_mode == "new":
        ts = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
        if logging_flag:
            if scenario_name:
                safe_scenario = sub(r"[^a-zA-Z0-9_\-]", "_", scenario_name.lower())
                results_dir = os.path.join("results", f"{model_name}_{safe_scenario}_{ts}")
            else:
                results_dir = os.path.join("results", f"{model_name}_{ts}")
        else:
            results_dir = os.path.join("results", "temp")
    elif results_mode == "latest":
        base_dir = "results"
        if os.path.exists(base_dir):
            dirs = [
                os.path.join(base_dir, d) for d in os.listdir(base_dir)
                if os.path.isdir(os.path.join(base_dir, d)) and "temp" not in d.lower()
            ]
            if dirs:
                results_dir = max(dirs, key=os.path.getctime)
            else:
                raise FileNotFoundError("No previous results found.")
        else:
            raise FileNotFoundError("No previous results found.")
    else:
        results_dir = results_mode

    return results_dir


def init_model_logger(results_dir: Optional[str] = None) -> logging.Logger:
    """
    Initialize a logger for the model run, configured to log both to console and
    (when `results_dir` is provided) to `<results_dir>/log.txt`.
    Logger does not work within JIT compiled code.
    """
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    if results_dir is not None:
        os.makedirs(results_dir, exist_ok=True)
        log_path = os.path.join(results_dir, "log.txt")
        file_handler = logging.FileHandler(log_path)
        file_handler.setLevel(logging.DEBUG)
        file_format = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter("%(message)s"))

    logger.addHandler(console_handler)
    logger.propagate = False

    if results_dir is not None:
        logger.info(f"Logger initialized. Writing to {os.path.join(results_dir, 'log.txt')}")
    return logger
