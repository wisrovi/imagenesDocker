# Benchmark Hub - Production Docker Deployment

Production Docker Compose deployment for **Benchmark Hub**, providing a centralized continuous benchmarking dashboard, BMF (Bencher Metric Format) telemetry ingestion endpoints, and historical performance tracking.

---

## Key Technologies and Libraries

| Technology / Component | Purpose & Role |
| :--- | :--- |
| **Docker & Docker Compose** | Containerized runtime orchestration and lifecycle management. |
| **Docker Hub Registry** | Distribution of the pre-built public image `wisrovi/benchmark-hub:latest`. |
| **FastAPI & Uvicorn** | High-performance ASGI microservice serving REST endpoints and the responsive executive dashboard. |
| **Chart.js** | Client-side responsive charting rendering latency-versus-concurrency curves and SLA zones. |
| **JSON-File Log Driver** | Bounded container log rotation preventing disk saturation in production. |
| **Volume Persistence** | Host volume mount (`./data:/app/data`) preserving project databases and interactive HTML reports. |

---

## Directory Overview

```text
production/docker/
├── docker-compose.yml   # Production Compose definition referencing wisrovi/benchmark-hub:latest
├── Makefile             # Operations runner (make start, make update, make logs)
├── .env.example         # Template for configurable deployment parameters
├── .gitignore           # Ignores runtime data and active .env
└── README.md            # Deployment guide (this document)
```

---

## Deployment Instructions

### 1. Prerequisites
- Docker Engine 24.0+ and Docker Compose v2.20+.
- Port `3000` open on the host (or configured via reverse proxy like Nginx / Traefik).

### 2. Configuration (Optional)
If you wish to customize ports or host storage paths:
```bash
cp .env.example .env
```

### 3. Start the Service
```bash
make start
```
This pulls the official published image `wisrovi/benchmark-hub:latest` and launches the container with automatic restart policies and resource safeguards.

### 4. Verify Operation
```bash
make status
```
Check health via curl:
```bash
curl -f http://localhost:3000/api/overview
```
Or open `http://<HOST_IP>:3000` in your web browser.

---

## Operational Commands

| Command | Action |
| :--- | :--- |
| `make start` | Pulls image and starts container in detached mode. |
| `make stop` | Gracefully shuts down the container. |
| `make restart` | Restarts the running container. |
| `make logs` | Streams live container logs. |
| `make status` | Displays container status and health check state. |
| `make update` | Pulls the newest image from Docker Hub and updates the running container. |

---

## Data Backup and Persistence

All persistent telemetry is stored in the `./data` directory on the host:
- `data/projects/`: JSON files containing metrics, SLA status, and concurrency curves per project.
- `data/reports/`: Full standalone interactive HTML stress reports.

To back up production data:
```bash
tar -czvf benchmark_hub_backup_$(date +%Y%m%d).tar.gz ./data
```
