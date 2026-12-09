# ==============================================================================
# Benchmark Hub Kubernetes Production Makefile
# ==============================================================================

NAMESPACE := default

.PHONY: help start stop restart status logs describe test

help:
	@echo "=================================================================="
	@echo " Benchmark Hub Kubernetes Operations"
	@echo "=================================================================="
	@echo " make start     - Apply PVC, Deployment, Service, and Ingress"
	@echo " make stop      - Delete resources (preserves PVC to avoid data loss)"
	@echo " make restart   - Rollout restart deployment"
	@echo " make status    - Check pods, pvc, svc, and ingress"
	@echo " make logs      - Follow live pod logs"
	@echo " make describe  - Describe deployment"
	@echo "=================================================================="

start:
	kubectl apply -n $(NAMESPACE) -f pvc.yaml -f deployment.yaml -f service.yaml -f ingress.yaml

stop:
	kubectl delete -n $(NAMESPACE) -f deployment.yaml -f service.yaml -f ingress.yaml

restart:
	kubectl rollout restart deployment/benchmark-hub -n $(NAMESPACE)

status:
	kubectl get pods,pvc,svc,ingress -n $(NAMESPACE) -l app=benchmark-hub

logs:
	kubectl logs -n $(NAMESPACE) -l app=benchmark-hub -f --tail=100

describe:
	kubectl describe deployment/benchmark-hub -n $(NAMESPACE)
