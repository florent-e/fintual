"""HTTP error mapping for the API (Spanish messages)."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from portfolio_opt.domain.errors import (
    InfeasibleConstraintsError,
    InsufficientDataError,
    PortfolioOptimizationError,
    SolverFailureError,
    ValidationError,
)

logger = logging.getLogger("portfolio_opt")


def _error_payload(message: str, code: str) -> dict[str, Any]:
    return {"detail": message, "error": {"code": code, "message": message}}


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ValidationError)
    async def handle_validation(request: Request, exc: ValidationError) -> JSONResponse:
        _log_http_error(request, 422, "invalid_input", exc)
        return JSONResponse(status_code=422, content=_error_payload(str(exc), "invalid_input"))

    @app.exception_handler(InsufficientDataError)
    async def handle_insufficient(request: Request, exc: InsufficientDataError) -> JSONResponse:
        _log_http_error(request, 422, "insufficient_data", exc)
        return JSONResponse(status_code=422, content=_error_payload(str(exc), "insufficient_data"))

    @app.exception_handler(InfeasibleConstraintsError)
    async def handle_infeasible(request: Request, exc: InfeasibleConstraintsError) -> JSONResponse:
        _log_http_error(request, 422, "infeasible_constraints", exc)
        return JSONResponse(
            status_code=422, content=_error_payload(str(exc), "infeasible_constraints")
        )

    @app.exception_handler(SolverFailureError)
    async def handle_solver(request: Request, exc: SolverFailureError) -> JSONResponse:
        _log_http_error(request, 500, "solver_error", exc, level="error")
        return JSONResponse(
            status_code=500,
            content=_error_payload(
                "No se pudo calcular un portafolio óptimo. Intenta de nuevo más tarde.",
                "solver_error",
            ),
        )

    @app.exception_handler(PortfolioOptimizationError)
    async def handle_domain(request: Request, exc: PortfolioOptimizationError) -> JSONResponse:
        _log_http_error(request, 422, "domain_error", exc)
        return JSONResponse(
            status_code=422,
            content=_error_payload("La solicitud no pudo ser procesada.", "domain_error"),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        message = _friendly_validation_message(exc)
        _log_http_error(request, 422, "invalid_request", exc, message=message)
        return JSONResponse(status_code=422, content=_error_payload(message, "invalid_request"))

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = "http_error"
        if exc.status_code == 413:
            detail = "El archivo excede el tamaño máximo permitido."
            code = "payload_too_large"
        elif exc.status_code == 429:
            detail = "Demasiadas solicitudes. Intenta nuevamente más tarde."
            code = "rate_limited"
        elif exc.status_code == 400:
            detail = "La solicitud es inválida."
            code = "bad_request"
        elif exc.status_code == 404:
            detail = "El recurso solicitado no existe."
            code = "not_found"
        elif exc.status_code == 405:
            detail = "El método HTTP no está permitido para este recurso."
            code = "method_not_allowed"
        elif exc.status_code == 415:
            detail = "El tipo de contenido de la solicitud no es compatible."
            code = "unsupported_media_type"
        else:
            detail = (
                exc.detail if isinstance(exc.detail, str) else "La solicitud no pudo ser procesada."
            )
            # avoid leaking English internals
            if exc.status_code >= 500:
                detail = "Ocurrió un error interno inesperado."
                code = "internal_error"
        _log_http_error(request, exc.status_code, code, exc, message=detail)
        return JSONResponse(status_code=exc.status_code, content=_error_payload(detail, code))

    @app.exception_handler(TimeoutError)
    async def handle_timeout(request: Request, exc: TimeoutError) -> JSONResponse:
        _log_http_error(request, 503, "optimization_timeout", exc, level="warning")
        return JSONResponse(
            status_code=503,
            content=_error_payload(
                "El cálculo del portafolio tardó demasiado. Intenta de nuevo.",
                "optimization_timeout",
            ),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        _log_http_error(request, 500, "internal_error", exc, level="exception")
        return JSONResponse(
            status_code=500,
            content=_error_payload("Ocurrió un error interno inesperado.", "internal_error"),
        )


def _log_http_error(
    request: Request,
    status_code: int,
    code: str,
    exc: Exception,
    *,
    message: str | None = None,
    level: str = "warning",
) -> None:
    payload = {
        "event": "http_error",
        "request_id": getattr(request.state, "request_id", None),
        "method": request.method,
        "path": request.url.path,
        "status_code": status_code,
        "error_code": code,
        "error_type": type(exc).__name__,
    }
    if message:
        payload["error_message"] = message
    log = logger.warning
    if level == "error":
        log = logger.error
    elif level == "exception":
        logger.exception("http_error", extra={"fields": payload})
        return
    log("http_error", extra={"fields": payload})


def _friendly_validation_message(exc: RequestValidationError) -> str:
    errors = exc.errors()
    for err in errors:
        loc = {str(x) for x in err.get("loc", [])}
        err_type = str(err.get("type", ""))
        if "file" in loc:
            if err_type == "missing":
                return "El campo 'file' es obligatorio."
            return "El archivo enviado no es válido."
        if "risk_level" in loc:
            if err_type == "missing":
                return "El campo 'risk_level' es obligatorio."
            return "El campo 'risk_level' debe ser un número válido."
        if "max_weight" in loc:
            if err_type == "missing":
                return "El campo 'max_weight' es obligatorio."
            return "El campo 'max_weight' debe ser un número válido."
    return "La solicitud es inválida. Verifica los campos requeridos."
