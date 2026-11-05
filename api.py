"""Minimal API factory; model loading is intentionally deferred."""

from fastapi import FastAPI, HTTPException


def create_app() -> FastAPI:
    app = FastAPI(title="Milestone 1 Road Segmentation API")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model": "not_configured"}

    @app.post("/predict")
    def predict() -> None:
        raise HTTPException(
            status_code=503,
            detail="No trained model is configured; training and model selection are deferred.",
        )

    return app


app = create_app()
