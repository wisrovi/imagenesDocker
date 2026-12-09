# ==============================================================================
# Benchmark Hub Production Management Makefile
# ==============================================================================

SHELL := /bin/bash

.PHONY: help start stop restart logs status pull update clean

help:
	@echo "=================================================================="
	@echo " Benchmark Hub Production Management"
	@echo "=================================================================="
	@echo " make start    - Pull latest image and start production container in background"
	@echo " make stop     - Gracefully stop production container"
	@echo " make restart  - Restart production container"
	@echo " make logs     - Follow live container logs"
	@echo " make status   - Check health and status of the service"
	@echo " make pull     - Pull newest wisrovi/benchmark-hub:latest image"
	@echo " make update   - Pull latest image and perform zero-downtime rolling restart"
	@echo " make clean    - Stop container (preserves data directory)"
	@echo "=================================================================="

start:
	docker compose up -d

stop:
	docker compose down

restart:
	docker compose restart

logs:
	docker compose logs -f

status:
	docker compose ps

pull:
	docker compose pull

update: pull start

clean:
	docker compose down
