.PHONY: help up down restart logs status clean build

help:
	@echo "Benchmark Hub - Continuous Performance Dashboard"
	@echo ""
	@echo "Available commands:"
	@echo "  make up       Build and start Benchmark Hub container"
	@echo "  make down     Stop Benchmark Hub container"
	@echo "  make restart  Restart Benchmark Hub service"
	@echo "  make logs     Follow container logs"
	@echo "  make status   Check running container status"
	@echo "  make build    Rebuild the Docker image"
	@echo "  make clean    Stop container and remove data volumes"

build:
	docker compose build

up:
	docker compose up -d --build

down:
	docker compose down

restart:
	docker compose restart

logs:
	docker compose logs -f

status:
	docker compose ps

clean:
	docker compose down -v
