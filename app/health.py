import logfire
from fastapi import APIRouter,  Request
from fastapi.responses import JSONResponse

from app.services.health.connection_checker import check_all_connections

router = APIRouter(tags=["health"])

@router.get("/health")
def health():
    """Liveness probe — returns 200 if the process is running."""
    return {"status": "ok"}

@router.get("/ready")
def ready():
    """Readiness probe — returns 200 if the process is ready to serve requests."""
    try:
        results = check_all_connections()
        checks = {name: result.to_dict()['status'] for name, result in results.items()}
        healthy = all(r.healthy for r in results.values())

        if not healthy:
            logfire.warning("Readiness check failed", checks=checks)
            return JSONResponse(
                status_code=503,
                content={"status": "not_ready", "checks": checks},
            )

        return JSONResponse(
            status_code=200,
            content={"status": "ready", "checks": checks},
        )
    except Exception as e:
        logfire.error(f"Readiness check failed: {e}")
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": str(e)},
        )