"""Simple Mock API Server for Stress Testing Demonstration.

Provides lightweight endpoints ('/api/hello', '/api/health', '/api/echo')
to benchmark against with Taurus and Locust.
"""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from typing import ClassVar

PORT = int(os.getenv("SERVER_PORT", "8080"))


class SimpleRequestHandler(BaseHTTPRequestHandler):
    """Minimalistic HTTP handler providing Hello World responses."""

    server_version: ClassVar[str] = "HelloWorldMock/1.0"

    def do_GET(self) -> None:  # pylint: disable=invalid-name
        """Handle incoming HTTP GET requests."""
        if self.path in ("/", "/api/hello"):
            payload = {
                "message": "Hello, World!",
                "status": "success",
                "version": "1.0.0",
            }
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/health":
            payload = {"status": "healthy"}
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404, "Endpoint not found")

    def log_message(self, format: str, *args: object) -> None:  # pylint: disable=redefined-builtin
        """Suppress high-volume stdout request logging during stress tests."""
        return


def run_server() -> None:
    """Start the HTTP server on configured port."""
    server_address = ("", PORT)
    httpd = HTTPServer(server_address, SimpleRequestHandler)
    print(f"[*] Hello World Mock API running at http://localhost:{PORT}")
    print("[*] Available endpoints:")
    print(f"    - http://localhost:{PORT}/api/hello")
    print(f"    - http://localhost:{PORT}/api/health")
    print("[*] Press Ctrl+C to stop.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Shutting down server...")
        httpd.server_close()


if __name__ == "__main__":
    run_server()
