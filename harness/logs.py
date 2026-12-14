"""Logging setup shared by the controller, the launcher, and the check scripts."""

from __future__ import annotations

import logging

LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s %(message)s"

#: Libraries whose debug output would bury this project's own records. Harbor's
#: dataset clients alone emit hundreds of HTTP/2 frame logs per run.
NOISY_LOGGERS = ("httpx", "httpcore", "hpack", "urllib3", "asyncio", "filelock")


def configure_logging(*, verbose: bool = False) -> None:
    """Configure root logging once for a command line entry point.

    Args:
        verbose: Emit debug records from this project. Third-party libraries stay
            at warning level either way.
    """
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format=LOG_FORMAT,
        datefmt="%H:%M:%S",
    )
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
