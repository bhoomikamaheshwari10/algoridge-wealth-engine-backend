"""Consistent error format for Module 2.

FastAPI's default validation error is a long list. For URLs under the Module 2
prefix we return the SAME shape as every other Module 2 error:
  {"detail": {"error_code": "invalid_request", "message": "...", "fields": [...]}}
Every other URL (for example Module 1) keeps FastAPI's default behaviour.
"""
from typing import List, Tuple

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

MODULE2_PREFIX = ("/api/v1/market-analysis", "/api/v1/portfolio")  # Modules 2 and 3
_LOCATION_WORDS = {"query", "body", "path", "header", "cookie"}
MAX_LISTED = 5


def _field_path(loc) -> str:
    """('body', 'investments', 1, 'symbol') -> 'investments[1].symbol'."""
    parts: List[str] = []
    for item in loc:
        if isinstance(item, int):
            if parts:
                parts[-1] = f"{parts[-1]}[{item}]"
            continue
        if not parts and item in _LOCATION_WORDS:
            continue
        parts.append(str(item))
    return ".".join(parts) or "request"


def _problem(error: dict) -> Tuple[str, str]:
    """Return (field, plain-language problem) for one validation error."""
    kind = error.get("type", "")
    ctx = error.get("ctx") or {}
    field = _field_path(error.get("loc", ()))

    if kind.startswith("json"):
        return "request", "The request body is not valid JSON."
    if kind == "missing":
        if field == "request":
            return "request", "A JSON request body is required."
        return field, "is required."
    if kind == "string_too_short":
        return field, f"must have at least {ctx.get('min_length', 1)} character(s)."
    if kind == "string_too_long":
        return field, f"must have at most {ctx.get('max_length')} characters."
    if kind == "string_pattern_mismatch":
        # Module 2 only uses patterns for symbols and identifiers
        return field, "has an invalid format. Allowed characters: letters, digits and . - ^ = & _"
    if kind == "too_short":
        return field, f"must contain at least {ctx.get('min_length')} item(s)."
    if kind == "too_long":
        return field, f"must contain at most {ctx.get('max_length')} item(s)."
    if kind == "enum":
        return field, f"must be one of: {ctx.get('expected')}."
    if kind in ("int_parsing", "int_type"):
        return field, "must be a whole number."
    return field, str(error.get("msg", "is invalid."))


async def _validation_handler(request: Request, exc: RequestValidationError):
    if not request.url.path.startswith(MODULE2_PREFIX):
        return await request_validation_exception_handler(request, exc)

    fields = []
    for error in exc.errors():
        field, problem = _problem(error)
        fields.append({"field": field, "message": problem})

    listed = "; ".join(f"{f['field']}: {f['message']}" for f in fields[:MAX_LISTED])
    message = f"Invalid input. {listed}"
    if len(fields) > MAX_LISTED:
        message += f" (and {len(fields) - MAX_LISTED} more)"

    return JSONResponse(
        status_code=422,
        content={"detail": {"error_code": "invalid_request", "message": message, "fields": fields}},
    )


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(RequestValidationError, _validation_handler)