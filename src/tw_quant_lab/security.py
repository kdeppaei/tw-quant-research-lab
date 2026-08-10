"""Production-safe error reporting for the interactive dashboard."""

from __future__ import annotations

import logging
import os
from typing import Any
from uuid import uuid4

LOGGER = logging.getLogger(__name__)
_NON_PRODUCTION = {"dev", "development", "local", "test", "testing"}


def is_production() -> bool:
    """Use a secure default when the deployment environment is unspecified."""
    return os.environ.get("TW_QUANT_ENV", "production").strip().lower() not in _NON_PRODUCTION


def public_error_message(reference: str) -> str:
    """Return a stable message that contains no exception or schema details."""
    return f"The request could not be completed. Reference: {reference}"


def render_safe_error(streamlit: Any, error: Exception, *, context: str) -> str:
    """Log full diagnostics server-side and render only a reference in production."""
    reference = uuid4().hex[:12]
    LOGGER.error(
        "%s [reference=%s]",
        context,
        reference,
        exc_info=(type(error), error, error.__traceback__),
    )
    if is_production():
        streamlit.error(public_error_message(reference))
    else:
        streamlit.exception(error)
    return reference
