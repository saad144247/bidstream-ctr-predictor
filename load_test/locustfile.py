import os
import time
from typing import List
from locust import HttpUser, between, events, task
import numpy as np

TARGET_MODEL_NAME = os.getenv("TRITON_MODEL_NAME", "ctr_fm_onnx")
BATCH_SIZE = int(os.getenv("LOCUST_BATCH_SIZE", "32"))
NUM_FIELDS = int(os.getenv("LOCUST_NUM_FIELDS", "10"))
NUM_CATEGORIES = int(os.getenv("LOCUST_NUM_CATEGORIES", "128"))
P99_SLA_MS = float(os.getenv("TARGET_P99_LATENCY_MS", "20.0"))

_latencies_ms: List[float] = []
_rng = np.random.default_rng(42)


def _build_triton_v2_payload(batch_size: int, num_fields: int, num_categories: int) -> dict:
    batch_indices = _rng.integers(
        low=0,
        high=max(2, num_categories),
        size=(batch_size, num_fields),
        dtype=np.int64,
    )
    return {
        "inputs": [
            {
                "name": "sparse_features",
                "shape": [batch_size, num_fields],
                "datatype": "INT64",
                "data": batch_indices.flatten().tolist(),
            }
        ],
        "outputs": [
            {
                "name": "ctr_logits",
            }
        ],
    }


class BidstreamTritonUser(HttpUser):
    """Locust virtual user sending Triton Inference Server v2 HTTP inference requests."""

    wait_time = between(0.005, 0.02)

    def on_start(self) -> None:
        self.payload = _build_triton_v2_payload(BATCH_SIZE, NUM_FIELDS, NUM_CATEGORIES)
        self.endpoint = f"/v2/models/{TARGET_MODEL_NAME}/infer"

    @task
    def score_bidstream_batch(self) -> None:
        start_perf = time.perf_counter()
        with self.client.post(
            self.endpoint,
            json=self.payload,
            name="triton_ctr_infer_v2",
            catch_response=True,
        ) as response:
            elapsed_ms = (time.perf_counter() - start_perf) * 1000.0
            _latencies_ms.append(elapsed_ms)

            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}: {response.text[:200]}")
                return

            try:
                body = response.json()
                if "outputs" not in body or len(body["outputs"]) == 0:
                    response.failure("Missing outputs in Triton response payload")
                    return
                response.success()
            except ValueError as exc:
                response.failure(f"Invalid JSON response: {exc}")


@events.quitting.add_listener
def on_locust_quitting(environment, **kwargs) -> None:
    if not _latencies_ms:
        print("No requests recorded during load test.")
        return

    arr = np.array(_latencies_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    max_ms = float(np.max(arr))

    print("\n================ BIDSTREAM CTR P99 LATENCY SUMMARY ================")
    print(f"Total requests : {len(arr)}")
    print(f"p50 latency    : {p50:.2f} ms")
    print(f"p95 latency    : {p95:.2f} ms")
    print(f"p99 latency    : {p99:.2f} ms (Target SLA: < {P99_SLA_MS:.2f} ms)")
    print(f"Max latency    : {max_ms:.2f} ms")

    if p99 >= P99_SLA_MS:
        print(f"SLA BREACH: p99 ({p99:.2f} ms) >= target ({P99_SLA_MS:.2f} ms)")
        environment.process_exit_code = 1
    else:
        print(f"SLA PASSED: p99 ({p99:.2f} ms) < target ({P99_SLA_MS:.2f} ms)")