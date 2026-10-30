# ==============================================================================
# Makefile - Example API Load & Stress Testing
# ==============================================================================

SHELL := /bin/bash

# Automatically load environment variables from .env if present
ifneq (,$(wildcard .env))
    include .env
    export
endif

.PHONY: help run-server stress stress-smoke locust push export-bmf export-push clean

help:
	@echo "=================================================================="
	@echo " Example API Stress Test Runner"
	@echo "=================================================================="
	@echo " Usage: make [target]"
	@echo ""
	@echo " Targets:"
	@echo "   run-server    : Start the local Hello World mock API on port 8080"
	@echo "   stress        : Run Taurus load test (50 users, auto-pushes to Benchmark Hub)"
	@echo "   stress-smoke  : Quick headless Locust smoke test (1 user, 10s)"
	@echo "   locust        : Launch interactive Locust browser UI at http://localhost:8089"
	@echo "   push          : Push latest report and metrics to Benchmark Hub"
	@echo "   export-bmf    : Export Taurus KPIs to Bencher Metric Format (BMF JSON)"
	@echo "   export-push   : Export and push to Bencher Self-Hosted instance"
	@echo "   clean         : Remove temporary files and cached reports"
	@echo "=================================================================="

run-server:
	@echo "=== Starting Hello World Mock API (http://localhost:$${SERVER_PORT:-8080}) ==="
	python3 server.py

stress:
	@echo "=== Running Taurus Load & Stress Suite ==="
	./run_stress.sh

stress-smoke:
	@echo "=== Running 10s Headless Locust Smoke Test ==="
	locust -f locustfile.py --headless -u 1 -r 1 --run-time 10s --host "$${TARGET_HOST:-http://localhost:8080}"

locust:
	@echo "=== Launching Interactive Locust UI (http://localhost:8089) ==="
	locust -f locustfile.py --host "$${TARGET_HOST:-http://localhost:8080}"

push:
	@echo "=== Publishing Performance Metrics to Benchmark Hub ==="
	python3 generate_report.py

export-bmf:
	@echo "=== Exporting Taurus metrics to Bencher Metric Format (BMF) ==="
	python3 export_bencher.py

export-push:
	@echo "=== Submitting metrics to Bencher Self-Hosted ==="
	python3 export_bencher.py --push

clean:
	@echo "=== Cleaning caches ==="
	rm -rf __pycache__ .pytest_cache reporte_rendimiento.html reporte_rendimiento.md reporte_taurus.xml
