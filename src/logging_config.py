import logging
import warnings
import os
import sys

def silence_telemetry_and_noise():
    """
    Silence Chroma / telemetry / deprecation noise
    without changing dependency versions.
    """

    # ---- Environment flags (best effort) ----
    os.environ["ANONYMIZED_TELEMETRY"] = "False"
    os.environ["CHROMA_TELEMETRY"] = "False"

    # ---- Python warnings ----
    warnings.filterwarnings(
        "ignore",
        message=".*telemetry.*",
    )
    warnings.filterwarnings(
        "ignore",
        message=".*deprecated.*",
    )
    warnings.filterwarnings(
        "ignore",
        category=DeprecationWarning,
    )

    # ---- Logging levels ----
    noisy_loggers = [
        "chromadb",
        "chromadb.telemetry",
        "chromadb.api",
        "posthog",
        "opentelemetry",
        "langchain",
    ]

    for logger_name in noisy_loggers:
        logging.getLogger(logger_name).setLevel(logging.CRITICAL)

    # ---- Root logger: keep errors only ----
    logging.basicConfig(
        level=logging.ERROR,
        format="%(levelname)s:%(name)s:%(message)s",
        stream=sys.stderr,
    )
