from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


class TritonUnavailableError(RuntimeError):
    pass


class TritonInferenceError(RuntimeError):
    pass


@dataclass(frozen=True)
class TritonSettings:
    url: str
    model_name: str
    model_version: str
    timeout_seconds: float

    @classmethod
    def from_env(cls) -> "TritonSettings":
        return cls(
            url=os.getenv("TRITON_URL", "localhost:8000"),
            model_name=os.getenv("TRITON_MODEL_NAME", "vector_transform"),
            model_version=os.getenv("TRITON_MODEL_VERSION", ""),
            timeout_seconds=float(os.getenv("TRITON_TIMEOUT_SECONDS", "5.0")),
        )


class TritonService:
    def __init__(
        self,
        settings: TritonSettings | None = None,
        client: Any | None = None,
    ) -> None:
        self.settings = settings or TritonSettings.from_env()
        self._client = client

    def readiness(self) -> tuple[bool, bool]:
        client = self._get_client()

        try:
            server_ready = bool(client.is_server_ready())
        except Exception:
            return False, False

        if not server_ready:
            return False, False

        try:
            model_ready = bool(
                client.is_model_ready(
                    self.settings.model_name,
                    self.settings.model_version,
                )
            )
        except Exception:
            return True, False

        return True, model_ready

    def predict(self, values: Sequence[float]) -> dict[str, Any]:
        client = self._get_client()
        httpclient = self._httpclient()
        values_array = np.asarray(values, dtype=np.float32)
        batched_values = np.expand_dims(values_array, axis=0)

        infer_input = httpclient.InferInput("values", batched_values.shape, "FP32")
        infer_input.set_data_from_numpy(batched_values)

        requested_outputs = [
            httpclient.InferRequestedOutput("scaled_values"),
            httpclient.InferRequestedOutput("sum"),
        ]

        try:
            response = client.infer(
                model_name=self.settings.model_name,
                model_version=self.settings.model_version,
                inputs=[infer_input],
                outputs=requested_outputs,
                client_timeout=self.settings.timeout_seconds,
            )
        except self._inference_server_exception() as exc:
            if self._looks_like_unavailable(exc):
                raise TritonUnavailableError(
                    f"Triton is unavailable at {self.settings.url}."
                ) from exc
            raise TritonInferenceError(f"Triton inference failed: {exc}") from exc
        except OSError as exc:
            raise TritonUnavailableError(f"Triton is unavailable at {self.settings.url}.") from exc

        scaled_values = self._strip_batch_dim(response.as_numpy("scaled_values"))
        scaled_sum = float(self._strip_batch_dim(response.as_numpy("sum")).reshape(-1)[0])

        return {
            "model_name": self.settings.model_name,
            "input_values": values_array.tolist(),
            "scaled_values": scaled_values.tolist(),
            "scaled_sum": scaled_sum,
        }

    @staticmethod
    def _strip_batch_dim(array: np.ndarray) -> np.ndarray:
        if array.ndim > 1 and array.shape[0] == 1:
            return array[0]
        return array

    @staticmethod
    def _looks_like_unavailable(exc: Exception) -> bool:
        message = str(exc).lower()
        return any(
            token in message
            for token in (
                "connection",
                "unavailable",
                "refused",
                "timed out",
                "failed to establish",
            )
        )

    def _get_client(self) -> Any:
        if self._client is None:
            httpclient = self._httpclient()
            self._client = httpclient.InferenceServerClient(
                url=self.settings.url,
                verbose=False,
            )
        return self._client

    @staticmethod
    def _httpclient() -> Any:
        import tritonclient.http as httpclient

        return httpclient

    @staticmethod
    def _inference_server_exception() -> type[Exception]:
        from tritonclient.utils import InferenceServerException

        return InferenceServerException
