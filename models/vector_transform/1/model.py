import json

import numpy as np
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    def initialize(self, args):
        model_config = json.loads(args["model_config"])
        parameters = model_config.get("parameters", {})
        scale_parameter = parameters.get("scale_factor", {}).get("string_value", "1.0")
        self.scale_factor = np.float32(scale_parameter)
        pb_utils.Logger.log_info(
            f"Loaded vector_transform with scale_factor={float(self.scale_factor)}"
        )

    def execute(self, requests):
        pb_utils.Logger.log_info(
            f"vector_transform execute called with request_count={len(requests)}"
        )
        responses = []

        for request in requests:
            try:
                values_tensor = pb_utils.get_input_tensor_by_name(request, "values")
                if values_tensor is None:
                    responses.append(
                        pb_utils.InferenceResponse(
                            error=pb_utils.TritonError(
                                "Missing required input 'values'",
                                pb_utils.TritonError.INVALID_ARG,
                            )
                        )
                    )
                    continue

                values = values_tensor.as_numpy().astype(np.float32, copy=False)
                scaled_values = values * self.scale_factor
                scaled_sum = np.sum(
                    scaled_values,
                    axis=-1,
                    keepdims=True,
                    dtype=np.float32,
                )

                responses.append(
                    pb_utils.InferenceResponse(
                        output_tensors=[
                            pb_utils.Tensor("scaled_values", scaled_values),
                            pb_utils.Tensor("sum", scaled_sum.astype(np.float32, copy=False)),
                        ]
                    )
                )
            except Exception as exc:
                responses.append(pb_utils.InferenceResponse(error=pb_utils.TritonError(str(exc))))

        return responses

    def finalize(self):
        pb_utils.Logger.log_info("Unloading vector_transform")
