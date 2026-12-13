\# Real-Time Ad-Tech Bidstream CTR Predictor



A low-latency Click-Through-Rate (CTR) prediction pipeline engineered for real-time ad-tech bidstreams using \*\*Python\*\*, \*\*PyTorch\*\*, \*\*Factorization Machines (FM + Deep MLP)\*\*, \*\*ONNX Runtime\*\*, \*\*Triton Inference Server\*\*, and \*\*Locust\*\*.



\## Architecture \& How It Works



1\. \*\*Bidstream Feature Ingestion \& Dataset (`src/data/bidstream\_dataset.py`)\*\*:

&#x20;  - Models sparse categorical ad-tech bidstream attributes (`advertiser\_id`, `campaign\_id`, `creative\_id`, `ad\_slot\_id`, `publisher\_id`, `device\_os`, `device\_type`, `country\_code`, `hour\_of\_day`, `day\_of\_week`).

&#x20;  - Maps per-field category IDs into a unified embedding index space using cumulative field offsets (`compute\_field\_offsets`) and splits data into training, validation, and test sets.



2\. \*\*Factorization Machine CTR Model (`src/models/factorization\_machine.py`)\*\*:

&#x20;  - Computes first-order linear weights via `nn.Embedding(..., 1)`.

&#x20;  - Computes second-order pairwise feature interactions in $O(F \\cdot k)$ time using the algebraic identity:

&#x20;    $$\\text{FM}\_2(x) = \\frac{1}{2}\\sum\_{d=1}^{k}\\left\[\\left(\\sum\_{f=1}^{F} v\_{f,d}\\right)^2 - \\sum\_{f=1}^{F} v\_{f,d}^2\\right]$$

&#x20;  - Optionally adds a deep feed-forward MLP branch (`use\_deep\_branch: true`) over flattened field embeddings and outputs raw CTR logits.



3\. \*\*Training Pipeline (`src/training/train.py`)\*\*:

&#x20;  - Trains with `BCEWithLogitsLoss`, `AdamW`, and gradient norm clipping.

&#x20;  - Tracks validation `LogLoss` and `PR-AUC`, saves the best checkpoint (`artifacts/fm\_ctr\_best.pt`), and records training metrics (`artifacts/training\_summary.json`).



4\. \*\*ONNX Export, INT8 Quantization \& Triton Staging (`src/export/export\_onnx.py`)\*\*:

&#x20;  - Exports the trained PyTorch model to ONNX with a dynamic `batch\_size` axis on `sparse\_features` -> `ctr\_logits`.

&#x20;  - Applies dynamic INT8 quantization via `onnxruntime.quantization.quantize\_dynamic` (`ctr\_fm\_int8.onnx`).

&#x20;  - Verifies numerical parity against PyTorch and copies the ONNX model to `model\_repository/ctr\_fm\_onnx/1/model.onnx`.



5\. \*\*Evaluation \& Calibration (`src/evaluation/evaluate.py`)\*\*:

&#x20;  - Evaluates PyTorch, ONNX FP32, and ONNX INT8 models on the test set using \*\*PR-AUC\*\*, \*\*LogLoss\*\*, \*\*Brier Score\*\*, \*\*Expected Calibration Error (ECE)\*\*, and \*\*Maximum Calibration Error (MCE)\*\* across configurable probability bins.



6\. \*\*Triton Inference Server \& Locust Load Testing (`model\_repository/ctr\_fm\_onnx/config.pbtxt`, `load\_test/locustfile.py`)\*\*:

&#x20;  - Configures Triton dynamic batching (`preferred\_batch\_size`, `max\_queue\_delay\_microseconds`) and CPU execution instances.

&#x20;  - Simulates concurrent bidstream scoring traffic with Locust against `/v2/models/ctr\_fm\_onnx/infer` and checks `p99` latency against the sub-20ms target.



\## Setup \& Execution



```bash

python -m venv .venv

source .venv/bin/activate  # On Windows PowerShell: .venv\\Scripts\\Activate.ps1

pip install -r requirements.txt

