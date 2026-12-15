"""Command-line logging without side effects on library import."""
import logging


def configure_logging() -> None:
    """Send progress to stderr, leaving stdout for command results."""
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')
