# Example API Stress & Load Testing Harness

## Overview

This directory provides a standalone, plug-and-play load and stress testing example designed to demonstrate continuous performance telemetry collection and automated ingestion into the centralized **Benchmark Hub** (`http://localhost:3000`).

It contains a lightweight mock API server (`server.py`) serving JSON endpoints (`/api/hello`, `/api/health`), a Locust user simulation scenario (`locustfile.py`), and a Taurus configuration (`taurus.yaml`) that automatically executes the test and pushes the results to Benchmark Hub upon completion.

## Key Technologies and Libraries

- **Taurus (`bzt`)**: Declarative test automation orchestrator and SLA pass/fail validation engine.
- **Locust**: Concurrent user simulation framework generating high HTTP throughput against target endpoints.
- **Benchmark Hub**: Self-hosted on-premise performance registry on port `3000` tracking latency percentiles, throughput regressions, and version-by-version comparisons.
- **Chart.js**: Client-side interactive visualization library powering saturation curves and timeline charts.
- **Python Standard Library (`http.server`, `urllib.request`)**: Minimalistic, zero-dependency HTTP server and multipart telemetry client.

## Directory Structure

```text
stress/
├── .env.example          # Environment configuration template
├── Makefile              # Quick execution shortcuts (run-server, stress, locust, clean)
├── README.md             # Documentation and usage guide
├── export_bencher.py     # Standalone BMF JSON exporter & Bencher CLI / Hub submitter
├── generate_report.py    # Generates HTML/Markdown reports and pushes to Benchmark Hub
├── locustfile.py         # Locust user simulation scenario (/api/hello, /api/health)
├── run_stress.sh         # Executable runner script
├── server.py             # Lightweight Hello World mock API server
└── taurus.yaml           # Taurus load profile & shellexec post-process hook
```

## How Taurus Natively Pushes to Benchmark Hub

Taurus leverages its native `shellexec` service hook configured in `taurus.yaml`:

```yaml
services:
- module: shellexec
  post-process:
  - python3 generate_report.py
```

1. Taurus executes the simulated user load via Locust.
2. At the conclusion of the test run, Taurus invokes `post-process`.
3. `generate_report.py` compiles the execution metrics (`p95`, `p50`, `avg`, `tps`, `error_rate`), generates an interactive HTML dashboard (`reporte_rendimiento.html`), and sends a `POST` request to `http://localhost:3000/api/benchmarks/upload`.
4. Benchmark Hub compares the run against previous records under the same project and calculates the latency regression delta.

## Step-by-Step Usage

### 1. (Optional) Start the Mock API Server

In a terminal, start the local Hello World mock server:

```bash
make run-server
# Server starts on http://localhost:8080
```

> **Note**: You can also point the test to any existing local or remote API by updating `TARGET_HOST` in `.env` (e.g. `TARGET_HOST=https://httpbin.org`).

### 2. Verify Benchmark Hub is Running

Ensure the centralized Benchmark Hub container is active:

```bash
cd "/home/william.rodriguez/Documents/w_libraries/imagenesDocker/02 devops/08 bencher"
make status
# Should show benchmark_hub Up on port 3000
```

### 3. Run the Stress Test

To execute the test suite (50 concurrent users, 1 minute duration):

```bash
make stress
```

Or execute directly via the runner:

```bash
./run_stress.sh
```

### 4. Inspect Results

1. **Terminal**: Live ASCII console summary and SLA validation table.
2. **Benchmark Hub Web UI**: Open [http://localhost:3000](http://localhost:3000) in your browser. Select `hello-world-api` to view the historical latency progression chart, version comparison deltas, and embedded HTML report.
3. **Local Files**:
   - `reporte_rendimiento.html`: Standalone interactive report with Chart.js diagrams.
   - `reporte_rendimiento.md`: Markdown summary.
   - `artifacts/bencher_metric.json`: Standardized BMF JSON payload.

### 5. Standalone BMF Export & Manual Dispatch

You can also run [`export_bencher.py`](file:///home/william.rodriguez/Documents/w_libraries/imagenesDocker/02%20devops/08%20bencher/example%20to%20use/stress/export_bencher.py) directly:

```bash
# Export metrics to BMF JSON from the latest Taurus run
make export-bmf

# Or submit directly to Bencher Self-Hosted
make export-push
```
