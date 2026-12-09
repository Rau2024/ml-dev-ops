# 🚀 Computer Vision Production Inference Engine

Welcome to the **Computer Vision Production Inference Engine** project! 

This repository implements a containerized inference stack using **NVIDIA Triton Inference Server**. It serves ResNet50 image classification and YOLO11n object detection through ONNX and PyTorch/TorchScript backends. ResNet50 ONNX has two selectable pretrained revisions (ImageNet V1 and V2). The stack includes dynamic batching, Prometheus metrics, and a provisioned Grafana dashboard.

---

## 📋 System Overview

Before starting, it is helpful to understand the architecture:
*   **Inference Server (Triton)**: Hosts the model files and serves HTTP/gRPC requests. Models are loaded/unloaded dynamically via API to optimize VRAM.
*   **Observability Stack**: **Prometheus** scrapes inference performance metrics from Triton; **Grafana** visualizes real-time metrics (throughput, latency, GPU utilization).
*   **Client**: A Python script that preprocesses sample images, queries the Triton server, post-processes the outputs, and logs inference results.

---

## 🛠️ Prerequisites

To run this project, make sure your machine has:
1.  **Docker** installed and running.
2.  **Windows Subsystem for Linux (WSL)** (if on Windows) or a Linux/macOS environment.
3.  **Python 3.8+** installed.
4.  **`make`** command utility installed.
5.  *Optional but Recommended*: **NVIDIA GPU** with CUDA drivers. If no GPU is found, the system will automatically fall back to CPU mode.

---

## 🚀 Step-by-Step Execution Guide

If you are running this project for the first time, follow these steps:

### 1. Set Up the Environment
Create a localized Python virtual environment and install the required dependencies:
```bash
make setup
```
*What this does:* Creates a virtual environment in `/opt/ml-dev-ops-venv` (or locally) and installs deep learning tools (`torch`, `onnx`, `ultralytics`, etc.) for exporting models and running the client.

#### Configure Environment (Optional)
You can customize container names, ports, and model directories by copying `.env.example` to `.env` and editing the values:
```bash
cp .env.example .env
```
Both the `Makefile` and `deployment/run_triton.sh` script will automatically load and apply these environment variables.

### 2. Export the Deep Learning Models
Download pretrained weights and export them into formats optimized for Triton (ONNX and TorchScript):
```bash
make export-models
```
*What this does:* Downloads ResNet50 ImageNet V1 and V2 weights and YOLO11n weights, exports them with matching input/output layers, and places them into Triton's versioned model folders. The ResNet50 ONNX model has versions `1` and `2`; both are served by the same model name.

### 3. Build the Triton Server Image
Build a thin, customized Triton Docker image wrapping the official NVIDIA runtime:
```bash
make build
```

### 4. Start the Service Stack
Launch the containers (Triton server, Prometheus, Grafana) in the background:
```bash
make up
```

### 5. Load the Models into Memory
Trigger Triton to load the models:
```bash
make load-models
```
*Why this is needed:* Triton runs in `explicit` control mode. It starts with zero models in VRAM to prevent Out-Of-Memory (OOM) crashes. Models must be explicitly loaded to active memory.

### Serving and Switching Model Versions

ResNet50 ONNX versions are stored under `models/resnet50_onnx/1/` and `models/resnet50_onnx/2/`. Version `1` uses `IMAGENET1K_V1` weights and version `2` uses `IMAGENET1K_V2`. `config.pbtxt` uses `version_policy { all {} }`, so loading `resnet50_onnx` makes both available:

```bash
make load-resnet50-onnx
curl -sS localhost:8000/v2/models/resnet50_onnx/versions/1
curl -sS localhost:8000/v2/models/resnet50_onnx/versions/2
```

Select the version in the client request by passing `model_version`:

```python
from client.inference_client import TritonInferenceClient

client = TritonInferenceClient()
for version in ("1", "2"):
    results, is_resnet, latency = client.run(
        "resnet50_onnx",
        "client/samples/img1.jpg",
        model_version=version,
    )
    print(version, results, latency)
```

To replace or add a version, first unload the model, put the new ONNX file in its numeric version directory, then reload it. In explicit model-control mode Triton scans the repository on load:

```bash
curl -sS -X POST localhost:8000/v2/repository/models/resnet50_onnx/unload
# Add or replace models/resnet50_onnx/<version>/model.onnx
curl -sS -X POST localhost:8000/v2/repository/models/resnet50_onnx/load
curl -sS -X POST localhost:8000/v2/repository/index
```

The index response should list both `resnet50_onnx` versions as `READY`. `make export-resnet` generates the two bundled ResNet50 ONNX revisions and the TorchScript V1 model.

### 6. Run Inference and Verify
Run the test suite to execute batch predictions on sample images:
```bash
make infer
```

#### Run Unit Tests
To run the client unit tests (verifying preprocessing, postprocessing, and logging):
```bash
make test
```

---

## 💡 Quick Start (All-in-One)
Alternatively, you can run the entire pipeline from scratch with a single command:
```bash
make quickstart
```

---

## 🔍 How to Check and Verify the Project

Once you have started the project, here is how you check if it is running correctly:

### A. Check Container States
Run the status check to see active containers, ports, and health:
```bash
make status
```
You should see three running containers:
*   `triton-cv` (running on ports `8000`, `8001`, `8002`)
*   `prometheus-mon` (running on port `9090`)
*   `grafana-viz` (running on port `3000`)

### B. Verify Model States
To check if the models loaded successfully, run:
```bash
curl -s -X POST localhost:8000/v2/repository/index
```
You should get a JSON response indicating both ResNet50 ONNX versions and the other models are in the `"READY"` state:
```json
[
  {"name":"resnet50_notonnx","version":"1","state":"READY"},
  {"name":"resnet50_onnx","version":"1","state":"READY"},
  {"name":"resnet50_onnx","version":"2","state":"READY"},
  {"name":"yolo_notonnx","version":"1","state":"READY"},
  {"name":"yolo_onnx","version":"1","state":"READY"}
]
```

### C. Verify Inference Logs
The test outputs are saved in your workspace folder. Open the file to verify results:
```bash
cat logs/inference_history.csv
```
You should see rows indicating the model name, sample image tested, model classification/detection, confidence score, and latency.

### D. Check Real-Time Observability
1. **Prometheus**: Open [http://localhost:9090](http://localhost:9090), go to **Status > Targets**, and verify `triton-metrics` is `UP`.
2. **Grafana**: Open [http://localhost:3000](http://localhost:3000) (login `admin` / `admin`). The Prometheus data source and the **Triton Inference** dashboard are provisioned automatically. The dashboard displays request throughput, average inference latency, and GPU utilization.
3. GPU utilization is only available when Triton has access to a supported NVIDIA GPU. On CPU-only hosts the GPU panel has no data; this is expected.

### Benchmark Method

`make infer` runs 50 measured requests per model after three warmup requests, using the same sample image. The ResNet50 ONNX benchmark pins version `1` to match the TorchScript V1 baseline; requests without a pinned version use Triton's latest available version. Average request latency and throughput are printed and appended to `logs/benchmark_results.csv`. For a meaningful ONNX-versus-PyTorch comparison, run both on the same host with the same model inputs and report the device (CPU/GPU), software versions, and results.

---

## 🕹️ Model Control (Managing Memory)

You can load and unload individual models manually to free up hardware resources:
*   **Unload Model** (frees up VRAM/RAM immediately):
    ```bash
    make unload-resnet50-onnx
    ```
*   **Load Model**:
    ```bash
    make load-resnet50-onnx
    ```

To make changes to Grafana provisioning or the dashboard take effect, recreate the stack with `make up`.

---

## 🧹 Cleanup
To stop the services and clean up generated model binary files when you are done:
```bash
make clean
```
This stops the containers, deletes them, and removes exported model weights.
