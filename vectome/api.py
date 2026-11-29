from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response

from .config import PipelineConfig, TracingMode, UpscaleStrategy
from .pipeline import VTracerPipeline

app = FastAPI(
    title="Vectome — VTracer V1 Adaptive Vectorization API",
    version="1.2.0",
)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "engine": "vectome-v1-enhanced"}


@app.get("/modes")
def list_modes() -> Dict[str, Any]:
    return {
        "modes": [m.value for m in TracingMode],
        "upscale_strategies": [s.value for s in UpscaleStrategy],
        "max_upscale_cap": 8,
    }


@app.post("/trace")
async def trace_endpoint(
    file: UploadFile = File(...),
    mode: str = Form(TracingMode.CLEAN_FLAT.value),
    adaptive_upscale_enabled: bool = Form(True),
    max_upscale_factor: int = Form(8),
    forced_upscale_factor: Optional[int] = Form(None),
    debug: bool = Form(False),
) -> Response:
    try:
        t_mode = TracingMode(mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid tracing mode: {mode}") from exc

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty uploaded file")

    try:
        cfg = PipelineConfig.for_mode(
            t_mode,
            adaptive_upscale_enabled=adaptive_upscale_enabled,
            max_upscale_factor=min(8, max(1, max_upscale_factor)),
            forced_upscale_factor=forced_upscale_factor,
            debug=debug,
            include_debug_svg_metadata=debug,
        )
        res = VTracerPipeline(cfg).trace(raw)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Vectorization failed: {exc}") from exc

    if debug:
        return JSONResponse(
            content={
                "svg": res.svg,
                "diagnostics": res.diagnostics.to_dict(),
            }
        )
    return Response(content=res.svg, media_type="image/svg+xml")
