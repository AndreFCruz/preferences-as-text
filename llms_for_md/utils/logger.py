import logging
from pathlib import Path


def setup_log_file(
    logger_name: str,
    file_path: str | Path,
    console_level: int = logging.WARNING,
    file_level: int = logging.INFO,
) -> None:
    """Setup the given logger with a file handler that logs all levels.

    This function configures the logger identified by `name` by adding a file handler
    that records all log messages (i.e. from DEBUG level upwards) to the file located at
    `file_path`. This is independent of any console handlers that might be configured with
    different log levels.

    Parameters
    ----------
    logger_name : str
        The name of the logger to configure. If `None`, then the root logger will be used.
    file_path : str | Path
        The file path for the log file where messages will be recorded.
    console_level : int
        The log level for the console handler.

    Examples
    --------
    >>> setup_global_logger("my_app_logger", "logs/app.log")
    """
    # Obtain the logger with the specified name
    logger = logging.getLogger(logger_name)

    # Set logger level to the lowest level to ensure it processes all messages
    logger.setLevel(min(file_level, console_level))

    # Create a file handler that logs every message (DEBUG and above)
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(file_path)
    file_handler.setLevel(file_level)

    # Create a console handler with the specified level
    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)

    # Define a formatter for better readability of the logged messages
    formatter = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    # Add the handlers to the logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
