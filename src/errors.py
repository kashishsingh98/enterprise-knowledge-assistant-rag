"""Turn exceptions into short, friendly messages. Used by the Streamlit app and the debug CLI.

Matching is by class NAME along the exception's MRO, so OpenAI SDK subclasses (e.g. APITimeoutError, a subclass of
APIConnectionError) are handled without importing the SDK here, and raw tracebacks never reach the user.
"""
from __future__ import annotations

from src.config import MissingAPIKeyError

# Checked in order; the first class name found anywhere in the exception's MRO wins.
_RULES: list[tuple[str, str]] = [
    ("MissingAPIKeyError", "The OpenAI API key is missing. Add OPENAI_API_KEY to your .env file and restart the app."),
    ("AuthenticationError", "OpenAI rejected the API key. Check OPENAI_API_KEY in your .env file."),
    ("PermissionDeniedError", "Your OpenAI key does not have access to the configured model. Check your OpenAI project settings."),
    ("RateLimitError", "OpenAI's rate limit or quota was reached. Wait a moment and try again, or check your OpenAI usage and billing."),
    ("APITimeoutError", "OpenAI took too long to respond. Please try again."),
    ("APIConnectionError", "Couldn't reach OpenAI. Check your internet connection and try again."),
    ("BadRequestError", "That question couldn't be processed. Try shortening or rephrasing it."),
    ("InternalServerError", "OpenAI is having problems right now. Please try again shortly."),
]
GENERIC = "Something went wrong while answering. Please try again."


def friendly_error(exc: BaseException) -> str:
    if isinstance(exc, ValueError):  # our own input checks (blank / too-long question) are already user-readable
        return str(exc)
    names = [c.__name__ for c in type(exc).__mro__]
    for cls_name, message in _RULES:
        if cls_name in names:
            return message
    if isinstance(exc, MissingAPIKeyError):  # pragma: no cover - covered by the name rule
        return _RULES[0][1]
    return GENERIC
