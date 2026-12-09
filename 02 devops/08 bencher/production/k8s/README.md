# Benchmark Hub - Kubernetes Production Deployment

Production Kubernetes deployment manifests for **Benchmark Hub**, providing distributed persistent storage on Longhorn, zero-downtime rolling updates, and Ingress routing.

---

## Key Technologies and Libraries

| Technology / Component | Purpose & Role |
| :--- | :--- |
| **Kubernetes (v1.28+)** | Container orchestration, health probes, and automatic self-healing. |
| **Longhorn CSI** | Distributed block storage providing high availability and replication for `/app/data`. |
| **Nginx Ingress Controller** | Reverse proxy and HTTP/HTTPS routing for incoming benchmark traffic. |
| **wisrovi/benchmark-hub** | Production pre-built Docker image deployed directly from Docker Hub. |

---

## Manifest Inventory

| File | Resource | Details |
| :--- | :--- | :--- |
| `pvc.yaml` | `PersistentVolumeClaim` | 5Gi storage on `longhorn` storage class for `/app/data`. |
| `deployment.yaml` | `Deployment` | Single replica with readiness/liveness probes and CPU/memory limits. |
| `service.yaml` | `Service` | ClusterIP routing port 80 to container port 3000. |
| `ingress.yaml` | `Ingress` | Nginx ingress routing `bencher.ecapturedtech.com` to the service. |
| `Makefile` | Operations | Quick deployment commands (`make start`, `make status`, `make logs`). |

---

## Deployment Quickstart

```bash
# Deploy all resources
make start

# Check pod and PVC readiness
make status

# Follow startup logs
make logs
```
