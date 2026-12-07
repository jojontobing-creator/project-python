"""Global exception handlers for consistent JSON API errors."""
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from .logging_config import logger


class LabError(Exception):
    """Domain error with explicit HTTP status code."""

    def __init__(self, message: str, status_code: int = 400, code: str = "LAB_ERROR"):
        self.message = message
        self.status_code = status_code
        self.code = code
        super().__init__(message)


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(LabError)
    async def lab_error_handler(_: Request, exc: LabError):
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "error_code": exc.code},
        )

    @app.exception_handler(HTTPException)
    async def http_error_handler(_: Request, exc: HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail, "error_code": f"HTTP_{exc.status_code}"},
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(_: Request, exc: Exception):
        logger.exception("Unhandled server exception: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": f"Terjadi kesalahan internal: {exc}", "error_code": "INTERNAL_ERROR"},
        )
