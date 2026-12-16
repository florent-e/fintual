"""FastAPI application."""

from __future__ import annotations

import asyncio
import logging
import math
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.responses import JSONResponse

from portfolio_opt.adapters.csv_parser import ParserLimits, parse_returns_csv
from portfolio_opt.adapters.http.errors import _error_payload, install_error_handlers
from portfolio_opt.application.formatting import format_optimal_portfolio
from portfolio_opt.application.optimize_portfolio import (
    OptimizePortfolio,
    OptimizePortfolioRequest,
)
from portfolio_opt.domain.errors import ValidationError
from portfolio_opt.domain.models import CleanReturns
from portfolio_opt.logging_config import configure_logging
from portfolio_opt.settings import Settings

logger = logging.getLogger("portfolio_opt")


@dataclass
class RateLimiter:
    max_requests: int
    window_seconds: int

    def __post_init__(self) -> None:
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = asyncio.Lock()

    async def check(self, key: str) -> tuple[bool, int]:
        now = time.monotonic()
        async with self._lock:
            events = self._events[key]
            window_start = now - self.window_seconds
            while events and events[0] < window_start:
                events.popleft()
            if len(events) >= self.max_requests:
                retry_after = max(1, int(math.ceil(events[0] + self.window_seconds - now)))
                return False, retry_after
            events.append(now)
            return True, 0


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    configure_logging(settings.log_level)
    docs_url = "/docs" if settings.docs_enabled else None
    redoc_url = "/redoc" if settings.docs_enabled else None
    openapi_url = "/openapi.json" if settings.docs_enabled else None

    app = FastAPI(
        title="Portfolio Optimization API",
        version="0.1.0",
        description="API para estimar portafolios óptimos a partir de retornos diarios.",
        docs_url=docs_url,
        redoc_url=redoc_url,
        openapi_url=openapi_url,
    )

    limits = ParserLimits(
        max_rows=settings.max_rows,
        max_assets=settings.max_assets,
        max_missing_ratio=settings.max_missing_ratio,
    )

    def parser(content: bytes) -> CleanReturns:
        return parse_returns_csv(content, limits=limits)

    use_case = OptimizePortfolio(parser=parser)

    app.state.settings = settings
    app.state.use_case = use_case
    app.state.optimizer_semaphore = asyncio.Semaphore(settings.max_concurrent_optimizations)
    app.state.rate_limiter = RateLimiter(
        max_requests=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window_seconds,
    )
    app.state.solver_timeout_seconds = settings.solver_timeout_seconds

    install_error_handlers(app)
    _install_middleware(app)
    _install_routes(app)
    return app


def get_settings(request: Request) -> Settings:
    return request.app.state.settings  # type: ignore[no-any-return]


def _install_middleware(app: FastAPI) -> None:
    @app.middleware("http")
    async def security_and_logging_middleware(request: Request, call_next: Any) -> JSONResponse:
        request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
        request.state.request_id = request_id
        start = time.monotonic()

        limiter: RateLimiter = request.app.state.rate_limiter
        client_ip = request.client.host if request.client else "unknown"
        allowed, retry_after = await limiter.check(client_ip)
        if not allowed:
            response = JSONResponse(
                status_code=429,
                content=_error_payload(
                    "Demasiadas solicitudes. Intenta nuevamente más tarde.",
                    "rate_limited",
                ),
            )
            response.headers["Retry-After"] = str(retry_after)
        else:
            response = await call_next(request)

        duration_ms = round((time.monotonic() - start) * 1000, 2)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'"
        response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"

        logger.info(
            "http_request",
            extra={
                "fields": {
                    "event": "http_request",
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": duration_ms,
                    "client_ip": client_ip,
                }
            },
        )
        return response


def _install_routes(app: FastAPI) -> None:
    @app.get(
        "/health",
        tags=["health"],
        summary="Verifica el estado del servicio",
    )
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post(
        "/optimize-portfolio",
        tags=["portfolio"],
        summary="Calcula un portafolio óptimo",
        description=("Recibe un CSV de retornos diarios y devuelve los pesos óptimos por activo."),
    )
    async def optimize_portfolio_endpoint(
        request: Request,
        file: UploadFile = File(..., description="Archivo CSV con retornos diarios"),  # noqa: B008
        risk_level: float = Form(..., description="Nivel de aversión al riesgo (0.1 a 100)"),  # noqa: B008
        max_weight: float = Form(..., description="Peso máximo por activo (0, 1]"),  # noqa: B008
        settings: Settings = Depends(get_settings),  # noqa: B008
    ) -> dict[str, Any]:
        request_id = getattr(request.state, "request_id", None)
        logger.info(
            "optimize_portfolio_request_received",
            extra={
                "fields": {
                    "event": "optimize_portfolio_request_received",
                    "request_id": request_id,
                    "risk_level": risk_level,
                    "max_weight": max_weight,
                    "content_type": file.content_type,
                    "upload_filename_present": bool(file.filename),
                }
            },
        )
        content = await _read_upload_with_limit(file, settings.max_upload_bytes)
        logger.info(
            "optimize_portfolio_request_validated_size",
            extra={
                "fields": {
                    "event": "optimize_portfolio_request_validated_size",
                    "request_id": request_id,
                    "risk_level": risk_level,
                    "max_weight": max_weight,
                    "file_size_bytes": len(content),
                }
            },
        )
        use_case: OptimizePortfolio = request.app.state.use_case
        semaphore: asyncio.Semaphore = request.app.state.optimizer_semaphore

        async with semaphore:
            result = await asyncio.wait_for(
                asyncio.to_thread(
                    use_case.execute,
                    OptimizePortfolioRequest(
                        csv_content=content,
                        risk_level=risk_level,
                        max_weight=max_weight,
                    ),
                ),
                timeout=settings.solver_timeout_seconds + 1.0,
            )

        logger.info(
            "optimize_portfolio_request_completed",
            extra={
                "fields": {
                    "event": "optimize_portfolio_request_completed",
                    "request_id": request_id,
                    "risk_level": risk_level,
                    "max_weight": max_weight,
                    "assets_count": len(result.tickers),
                    "warnings_count": len(result.warnings),
                }
            },
        )
        return format_optimal_portfolio(result)


async def _read_upload_with_limit(upload: UploadFile, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(64 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise _payload_too_large()
        chunks.append(chunk)
    content = b"".join(chunks)
    if not content:
        raise ValidationError("El archivo CSV está vacío.")
    return content


def _payload_too_large() -> HTTPException:
    return HTTPException(
        status_code=413,
        detail="El archivo excede el tamaño máximo permitido.",
    )
