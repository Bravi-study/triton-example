from fastapi import Depends, FastAPI, HTTPException
from schemas import HealthResponse, PredictRequest, PredictResponse, TritonReadyResponse
from starlette.concurrency import run_in_threadpool
from triton_service import TritonInferenceError, TritonService, TritonUnavailableError


def create_app(triton_service: TritonService | None = None) -> FastAPI:
    app = FastAPI(
        title="FastAPI + Triton demo",
        summary="A flat FastAPI gateway that sends single requests to Triton, while Triton handles dynamic batching.",
        version="0.1.0",
    )

    app.state.triton_service = triton_service or TritonService()

    def get_triton_service() -> TritonService:
        return app.state.triton_service

    @app.get("/healthz")
    async def healthz(
        service: TritonService = Depends(get_triton_service),
    ) -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_name=service.settings.model_name,
            triton_url=service.settings.url,
        )

    @app.get("/triton/ready")
    async def triton_ready(
        service: TritonService = Depends(get_triton_service),
    ) -> TritonReadyResponse:
        server_ready, model_ready = await run_in_threadpool(service.readiness)
        return TritonReadyResponse(
            server_ready=server_ready,
            model_ready=model_ready,
            model_name=service.settings.model_name,
        )

    @app.post("/predict")
    async def predict(
        payload: PredictRequest,
        service: TritonService = Depends(get_triton_service),
    ) -> PredictResponse:
        try:
            result = await run_in_threadpool(service.predict, payload.values)
        except TritonUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except TritonInferenceError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return PredictResponse(**result)

    return app


app = create_app()
