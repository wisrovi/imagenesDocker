#!/usr/bin/env python3
"""Bencher Metric Format (BMF) Exporter and Publisher for Example API.

Parses execution results from Taurus (kpi.jtl) and transforms performance
metrics into the official Bencher Metric Format (BMF) JSON schema.
It can output the JSON locally, submit it to the local Benchmark Hub,
or push it directly to a Bencher Self-Hosted instance.

Usage:
    # Export metrics to BMF JSON from the latest Taurus run:
    python3 export_bencher.py

    # Export and push to Benchmark Hub (port 3000):
    python3 export_bencher.py --hub

    # Export and push directly to Bencher Self-Hosted (port 6610):
    python3 export_bencher.py --push --project example-api --branch master
"""

import argparse
import json
import os
import shutil
import subprocess  # nosec B404
import sys
from dataclasses import dataclass
from typing import Any

from generate_report import (
    find_latest_kpi_file,
    load_env_file,
    parse_kpi_file,
    upload_to_benchmark_hub,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(SCRIPT_DIR, "artifacts")
BENCHER_OUTPUT_PATH = os.path.join(ARTIFACTS_DIR, "bencher_metric.json")

DEFAULT_BENCHER_HOST = os.getenv("BENCHER_HOST", "http://localhost:6610")
DEFAULT_BENCHER_PROJECT = os.getenv("BENCHMARK_PROJECT", "example-api")
DEFAULT_BENCHER_BRANCH = os.getenv("BENCHMARK_VERSION", "1.0.0")
DEFAULT_BENCHER_TESTBED = os.getenv("BENCHER_TESTBED", "localhost")
DEFAULT_BENCHER_KEY = os.getenv("BENCHER_API_KEY", "")


@dataclass
class BencherConfig:
    """Configuration options for submitting benchmarks to Bencher."""

    bmf_file: str
    project: str
    branch: str
    testbed: str
    host: str
    api_key: str


load_env_file()


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments for the Bencher exporter.

    Returns:
        argparse.Namespace: Populated command line arguments.
    """
    desc = "Bencher Metric Format (BMF) Exporter and Publisher for Example API"
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument(
        "--kpi-file",
        "-k",
        type=str,
        default=None,
        help="Path to kpi.jtl file (default: finds most recent in artifacts/)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=BENCHER_OUTPUT_PATH,
        help=f"Output file path for BMF JSON (default: {BENCHER_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--hub",
        action="store_true",
        help="Submit exported metrics directly to the Benchmark Hub API (port 3000)",
    )
    parser.add_argument(
        "--push",
        action="store_true",
        help="Submit exported metrics directly to the Bencher API server",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=os.getenv("BENCHER_HOST", DEFAULT_BENCHER_HOST),
        help=f"Bencher API host URL (default: {DEFAULT_BENCHER_HOST})",
    )
    parser.add_argument(
        "--project",
        type=str,
        default=os.getenv("BENCHMARK_PROJECT", DEFAULT_BENCHER_PROJECT),
        help=f"Project identifier (default: {DEFAULT_BENCHER_PROJECT})",
    )
    parser.add_argument(
        "--branch",
        type=str,
        default=os.getenv("BENCHMARK_VERSION", DEFAULT_BENCHER_BRANCH),
        help=f"Version or branch tag (default: {DEFAULT_BENCHER_BRANCH})",
    )
    parser.add_argument(
        "--testbed",
        type=str,
        default=os.getenv("BENCHER_TESTBED", DEFAULT_BENCHER_TESTBED),
        help=f"Testbed name (default: {DEFAULT_BENCHER_TESTBED})",
    )
    parser.add_argument(
        "--key",
        type=str,
        default=os.getenv("BENCHER_API_KEY", DEFAULT_BENCHER_KEY),
        help="Bencher API Key (or via BENCHER_API_KEY env var)",
    )
    return parser.parse_args()


def build_bmf_payload(metrics: dict[str, Any]) -> dict[str, Any]:
    """Convert parsed Taurus metrics into the Bencher Metric Format (BMF) schema.

    Args:
        metrics: Dictionary containing parsed KPI statistics.

    Returns:
        dict[str, Any]: Validated BMF JSON object with latency and throughput measures.
    """
    avg_latency_ms = float(metrics.get("avg_rt", 0.0))
    p50_latency_ms = float(metrics.get("p50", 0.0))
    p95_latency_ms = float(metrics.get("p95", 0.0))
    throughput_rps = float(metrics.get("tps", 0.0))

    bmf_payload: dict[str, Any] = {
        "api_hello": {
            "latency": {
                "value": round(avg_latency_ms, 2),
                "lower_value": round(p50_latency_ms, 2),
                "upper_value": round(p95_latency_ms, 2),
            },
            "throughput": {
                "value": round(throughput_rps, 2),
            },
        }
    }
    return bmf_payload


def find_bencher_executable() -> str | None:
    """Locate the bencher CLI executable in PATH or user cargo directory.

    Returns:
        str | None: Absolute path to the bencher binary if found, None otherwise.
    """
    in_path = shutil.which("bencher")
    if in_path:
        return in_path

    home_cargo = os.path.expanduser("~/.cargo/bin/bencher")
    if os.path.isfile(home_cargo) and os.access(home_cargo, os.X_OK):
        return home_cargo

    return None


def push_to_bencher(config: BencherConfig) -> int:
    """Invoke the Bencher CLI to upload benchmark results to the API server.

    Args:
        config: Populated BencherConfig instance.

    Returns:
        int: Process exit code.
    """
    bencher_bin = find_bencher_executable()
    if not bencher_bin:
        print("[-] Bencher CLI not found. Install it via:")
        install_url = "https://bencher.dev/download/install-cli.sh"
        print(f"    curl --proto '=https' --tlsv1.2 -sSfL {install_url} | sh")
        return 1

    cmd: list[str] = [
        bencher_bin,
        "run",
        "--adapter",
        "json",
        "--file",
        config.bmf_file,
        "--project",
        config.project,
        "--branch",
        config.branch,
        "--testbed",
        config.testbed,
        "--host",
        config.host,
    ]

    if config.api_key:
        cmd.extend(["--key", config.api_key])

    print("=" * 65)
    print(" SUBMITTING PERFORMANCE METRICS TO BENCHER")
    print("=" * 65)
    print(f"Host     : {config.host}")
    print(f"Project  : {config.project}")
    print(f"Branch   : {config.branch}")
    print(f"Testbed  : {config.testbed}")
    print(f"BMF File : {config.bmf_file}")
    print("-" * 65)

    try:
        # nosec B603
        result = subprocess.run(cmd, check=False)
        return result.returncode
    except OSError as err:
        print(f"[-] Execution failed: {err}")
        return 1


def main() -> int:
    """Main execution function for BMF export and publishing.

    Returns:
        int: Exit status code (0 for success).
    """
    args = parse_arguments()

    kpi_file = args.kpi_file or find_latest_kpi_file()
    if not kpi_file or not os.path.isfile(kpi_file):
        print(f"[-] No valid kpi.jtl file found at: {kpi_file}")
        return 1

    print(f"[*] Parsing KPI data from: {kpi_file}")
    metrics = parse_kpi_file(kpi_file)
    if not metrics:
        print("[-] Failed to extract metrics from KPI file.")
        return 1

    bmf_payload = build_bmf_payload(metrics)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as out_f:
        json.dump(bmf_payload, out_f, indent=2)

    print(f"[+] Exported Bencher Metric Format (BMF) JSON to: {args.output}")
    print(json.dumps(bmf_payload, indent=2))

    if args.hub:
        html_report = os.path.join(SCRIPT_DIR, "reporte_rendimiento.html")
        pushed = upload_to_benchmark_hub(metrics, html_report, args.output)
        return 0 if pushed else 1

    if args.push:
        cfg = BencherConfig(
            bmf_file=args.output,
            project=args.project,
            branch=args.branch,
            testbed=args.testbed,
            host=args.host,
            api_key=args.key,
        )
        return push_to_bencher(cfg)

    return 0


if __name__ == "__main__":
    sys.exit(main())
