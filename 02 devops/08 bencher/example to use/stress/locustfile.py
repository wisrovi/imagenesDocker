"""Locust Load & Concurrency Scenario for Simple Hello World API.

Simulates concurrent user traffic fetching JSON payloads from the API.
Can target either the local mock server (http://localhost:8080) or any remote API.
"""

import os
from locust import HttpUser, between, task

TARGET_HOST = os.getenv("TARGET_HOST", "http://localhost:8080")
MIN_WAIT = float(os.getenv("MIN_WAIT", "0.1"))
MAX_WAIT = float(os.getenv("MAX_WAIT", "0.5"))


class SimpleApiUser(HttpUser):
    """Simulates a client sending concurrent requests to the target API."""

    wait_time = between(MIN_WAIT, MAX_WAIT)
    host = TARGET_HOST

    @task(3)
    def test_hello_endpoint(self) -> None:
        """Simulate fetching the primary /api/hello endpoint."""
        with self.client.get("/api/hello", catch_response=True) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"Unexpected status: {response.status_code}")

    @task(1)
    def test_health_endpoint(self) -> None:
        """Simulate fetching the lightweight /api/health endpoint."""
        with self.client.get("/api/health", catch_response=True) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"Healthcheck failed: {response.status_code}")
