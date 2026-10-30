"""Performance & Stress Test Report Generator and Benchmark Hub Publisher.

Parses Taurus kpi.jtl CSV execution data and produces:
1. Interactive HTML Report with visual charts (reporte_rendimiento.html).
2. Markdown Summary Report (reporte_rendimiento.md).
3. Bencher Metric Format (BMF) JSON payload (artifacts/bencher_metric.json).
4. Statistical analysis of latency vs. concurrent users, pinpointing saturation.
5. Automated upload of execution results to the centralized Benchmark Hub.
"""

import csv
import glob
import json
import math
import os
import subprocess  # nosec B404
import sys
from datetime import datetime
from typing import Any, TypedDict
import urllib.error
import urllib.request
import uuid

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(SCRIPT_DIR, "artifacts")


class KpiRecord(TypedDict):
    """Raw record structure parsed from Taurus kpi.jtl log."""

    threads: int
    timestamp: int
    elapsed: float
    status_code: str
    success: bool


class SecondBin(TypedDict):
    """Aggregate stats for a 1-second time window."""

    count: int
    errors: int
    elapseds: list[float]
    threads: list[int]


class UserBin(TypedDict):
    """Aggregate stats grouped by active concurrency level."""

    count: int
    errors: int
    elapseds: list[float]


def load_env_file() -> None:
    """Load environment variables from local or parent directory .env files."""
    candidates = [
        os.path.join(os.getcwd(), ".env"),
        os.path.join(SCRIPT_DIR, ".env"),
        os.path.join(os.path.dirname(SCRIPT_DIR), ".env"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as env_f:
                    for line in env_f:
                        clean = line.strip()
                        if clean and not clean.startswith("#") and "=" in clean:
                            key, val = clean.split("=", 1)
                            key, val = key.strip(), val.strip().strip("'\"")
                            if key not in os.environ:
                                os.environ[key] = val
                return
            except OSError:
                pass


load_env_file()


def get_git_info() -> tuple[str, str]:
    """Retrieve current git branch and short commit hash.

    Returns:
        tuple[str, str]: Branch name and commit hash.
    """
    branch = os.getenv("BENCHMARK_BRANCH", "")
    commit = os.getenv("BENCHMARK_COMMIT", "")

    if not branch:
        try:
            # nosec B603, B607
            res = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
                cwd=SCRIPT_DIR,
            )
            if res.returncode == 0:
                branch = res.stdout.strip()
        except OSError:
            pass

    if not commit:
        try:
            # nosec B603, B607
            res = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
                cwd=SCRIPT_DIR,
            )
            if res.returncode == 0:
                commit = res.stdout.strip()
        except OSError:
            pass

    return branch or "master", commit


def find_latest_kpi_file(search_dir: str = ARTIFACTS_DIR) -> str | None:
    """Find the most recent kpi.jtl file within the artifacts directory.

    Args:
        search_dir: Root directory path to inspect.

    Returns:
        str | None: Absolute file path to kpi.jtl or None.
    """
    pattern = os.path.join(search_dir, "**", "kpi.jtl")
    files = glob.glob(pattern, recursive=True)
    if not files:
        alt_pattern = os.path.join(SCRIPT_DIR, "**", "kpi.jtl")
        files = glob.glob(alt_pattern, recursive=True)
    if not files:
        return None
    files.sort(key=os.path.getmtime, reverse=True)
    return files[0]


def percentile(sorted_values: list[float], p: float) -> float:
    """Calculate the p-th percentile of a sorted list of numbers.

    Args:
        sorted_values: Pre-sorted floating-point data list.
        p: Percentile value between 0.0 and 1.0.

    Returns:
        float: Computed percentile value.
    """
    if not sorted_values:
        return 0.0
    k = (len(sorted_values) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_values[int(k)]
    d0 = sorted_values[int(f)] * (c - k)
    d1 = sorted_values[int(c)] * (k - f)
    return d0 + d1


def _group_by_second(records: list[KpiRecord]) -> dict[int, SecondBin]:
    """Group execution records by 1-second interval."""
    by_second: dict[int, SecondBin] = {}
    for r in records:
        sec_bin = r["timestamp"] // 1000
        if sec_bin not in by_second:
            by_second[sec_bin] = {
                "count": 0,
                "errors": 0,
                "elapseds": [],
                "threads": [],
            }
        by_second[sec_bin]["count"] += 1
        if not r["success"]:
            by_second[sec_bin]["errors"] += 1
        by_second[sec_bin]["elapseds"].append(r["elapsed"])
        by_second[sec_bin]["threads"].append(r["threads"])
    return by_second


def _group_by_users(records: list[KpiRecord]) -> dict[int, UserBin]:
    """Group execution records by concurrent user concurrency."""
    by_users: dict[int, UserBin] = {}
    for r in records:
        u = r["threads"]
        if u not in by_users:
            by_users[u] = {"count": 0, "errors": 0, "elapseds": []}
        by_users[u]["count"] += 1
        if not r["success"]:
            by_users[u]["errors"] += 1
        by_users[u]["elapseds"].append(r["elapsed"])
    return by_users


def parse_kpi_file(file_path: str) -> dict[str, Any]:  # pylint: disable=too-many-locals
    """Parse kpi.jtl and compute statistical aggregations.

    Args:
        file_path: Path to the target kpi.jtl log file.

    Returns:
        dict[str, Any]: Aggregated performance metrics and timelines.
    """
    records: list[KpiRecord] = []
    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                threads = int(row.get("allThreads", 1))
                ts = int(row.get("timeStamp", 0))
                elapsed = float(row.get("elapsed", 0.0))
                code = str(row.get("responseCode", "200"))
                success = str(row.get("success", "true")).lower() == "true"
                records.append({
                    "threads": threads,
                    "timestamp": ts,
                    "elapsed": elapsed,
                    "status_code": code,
                    "success": success,
                })
            except (ValueError, KeyError):
                continue

    if not records:
        return {}

    total_requests = len(records)
    failed_requests = sum(1 for r in records if not r["success"])
    successful_requests = total_requests - failed_requests
    error_rate = (failed_requests / total_requests) * 100.0 if total_requests else 0.0

    elapseds = sorted(r["elapsed"] for r in records)
    avg_rt = sum(elapseds) / len(elapseds)
    p50_rt = percentile(elapseds, 0.50)
    p90_rt = percentile(elapseds, 0.90)
    p95_rt = percentile(elapseds, 0.95)
    p99_rt = percentile(elapseds, 0.99)
    max_rt = elapseds[-1]
    min_rt = elapseds[0]

    min_ts = min(r["timestamp"] for r in records)
    max_ts = max(r["timestamp"] for r in records)
    duration_sec = max((max_ts - min_ts) / 1000.0, 1.0)
    tps = total_requests / duration_sec

    status_codes: dict[str, int] = {}
    for r in records:
        status_codes[r["status_code"]] = status_codes.get(r["status_code"], 0) + 1

    by_sec = _group_by_second(records)
    sec_keys = sorted(by_sec.keys())
    tl_seconds = [(s - sec_keys[0]) for s in sec_keys]
    tl_rps = [by_sec[s]["count"] for s in sec_keys]
    tl_errors = [by_sec[s]["errors"] for s in sec_keys]
    tl_avg_rt = [
        sum(by_sec[s]["elapseds"]) / len(by_sec[s]["elapseds"])
        for s in sec_keys
    ]
    tl_users = [max(by_sec[s]["threads"]) for s in sec_keys]

    by_u = _group_by_users(records)
    u_levels = sorted(by_u.keys())
    u_avg_rt = [sum(by_u[u]["elapseds"]) / len(by_u[u]["elapseds"]) for u in u_levels]
    u_p95_rt = [percentile(sorted(by_u[u]["elapseds"]), 0.95) for u in u_levels]
    u_err_rate = [(by_u[u]["errors"] / by_u[u]["count"]) * 100.0 for u in u_levels]

    saturation_user: int | None = None
    baseline_rt = u_avg_rt[0] if u_avg_rt else 1.0
    for u, rt, err in zip(u_levels, u_avg_rt, u_err_rate):
        if err > 5.0 or (rt > baseline_rt * 2.5 and rt > 2000):
            saturation_user = u
            break

    return {
        "file_path": file_path,
        "total_requests": total_requests,
        "successful_requests": successful_requests,
        "failed_requests": failed_requests,
        "error_rate": error_rate,
        "duration_sec": duration_sec,
        "tps": tps,
        "avg_rt": avg_rt,
        "p50": p50_rt,
        "p90": p90_rt,
        "p95": p95_rt,
        "p99": p99_rt,
        "max_rt": max_rt,
        "min_rt": min_rt,
        "status_codes": status_codes,
        "saturation_user": saturation_user,
        "timeline": {
            "seconds": tl_seconds,
            "rps": tl_rps,
            "errors": tl_errors,
            "avg_rt": tl_avg_rt,
            "users": tl_users,
        },
        "users_analysis": {
            "levels": u_levels,
            "avg_rt": u_avg_rt,
            "p95_rt": u_p95_rt,
            "error_rate": u_err_rate,
        },
    }


def generate_markdown_report(metrics: dict[str, Any], output_file: str) -> str:
    """Generate Markdown summary document from parsed metrics.

    Args:
        metrics: Parsed metrics dictionary.
        output_file: Destination Markdown filepath.

    Returns:
        str: Path of generated Markdown file.
    """
    if not metrics:
        return ""

    if metrics["saturation_user"]:
        sat_msg = (
            f"WARNING: Critical saturation detected at "
            f"**{metrics['saturation_user']} concurrent users**."
        )
    else:
        sat_msg = "SUCCESS: Server remained stable across all tested concurrency levels."

    status_table = "| HTTP Code | Requests | Percentage |\n| :--- | :--- | :--- |\n"
    for code, count in sorted(metrics["status_codes"].items()):
        pct = (count / metrics["total_requests"]) * 100.0
        status_table += f"| `{code}` | {count:,} | {pct:.1f}% |\n"

    lines = [
        "# Load and Stress Performance Report: Example API",
        "",
        f"- **Analysis Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Source File:** `{os.path.basename(metrics['file_path'])}`",
        f"- **Duration:** {metrics['duration_sec']:.1f} seconds",
        "",
        "---",
        "",
        "## Executive Summary",
        "",
        sat_msg,
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| **Total Requests** | **{metrics['total_requests']:,}** |",
        f"| **Successful Requests** | **{metrics['successful_requests']:,}** "
        f"({100 - metrics['error_rate']:.2f}%) |",
        f"| **Failed Requests** | **{metrics['failed_requests']:,}** "
        f"({metrics['error_rate']:.2f}%) |",
        f"| **Mean Throughput (RPS)** | **{metrics['tps']:.2f} req/s** |",
        f"| **Average Latency** | **{metrics['avg_rt']:.1f} ms** |",
        f"| **Median Latency (p50)** | **{metrics['p50']:.1f} ms** |",
        f"| **Percentile 90 (p90)** | **{metrics['p90']:.1f} ms** |",
        f"| **Percentile 95 (p95)** | **{metrics['p95']:.1f} ms** |",
        f"| **Percentile 99 (p99)** | **{metrics['p99']:.1f} ms** |",
        f"| **Maximum Latency** | **{metrics['max_rt']:.1f} ms** |",
        "",
        "---",
        "",
        "## HTTP Status Codes",
        "",
        status_table,
        "---",
        "",
        "## Concurrency Scaling Behavior",
        "",
        "| Users | Mean Latency (ms) | Percentile 95 (ms) | Error Rate (%) |",
        "| :--- | :--- | :--- | :--- |",
    ]

    for u, avg, p95, err in zip(
        metrics["users_analysis"]["levels"],
        metrics["users_analysis"]["avg_rt"],
        metrics["users_analysis"]["p95_rt"],
        metrics["users_analysis"]["error_rate"],
    ):
        lines.append(f"| **{u}** | {avg:.1f} ms | {p95:.1f} ms | {err:.2f}% |")

    content = "\n".join(lines) + "\n"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(content)

    return output_file


def _build_html_head() -> str:
    """Build the CSS and HTML head segment."""
    return """<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Stress Report // Example API</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Orbitron:wght@700&family=Fira+Code:wght@400;600&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #030712; --card: rgba(15, 23, 42, 0.85); --border: rgba(56, 189, 248, 0.25);
      --accent: #38bdf8; --gold: #f59e0b; --text: #f8fafc; --muted: #94a3b8;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { background: var(--bg); color: var(--text); font-family: 'Inter', sans-serif; padding: 30px 20px; }
    .container { max-width: 1200px; margin: 0 auto; }
    header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 25px; border-bottom: 1px solid var(--border); padding-bottom: 20px; }
    h1 { font-family: 'Orbitron', monospace; font-size: 1.8rem; color: #fff; }
    .badge { display: inline-block; padding: 6px 14px; border-radius: 9999px; font-size: 0.85rem; font-weight: 700; font-family: 'Fira Code', monospace; }
    .badge-success { background: rgba(34, 197, 94, 0.15); border: 1px solid #22c55e; color: #4ade80; }
    .badge-warning { background: rgba(245, 158, 11, 0.15); border: 1px solid #f59e0b; color: #fbbf24; }
    .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 15px; margin-bottom: 30px; }
    .kpi-card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 20px; text-align: center; }
    .kpi-title { font-size: 0.8rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
    .kpi-value { font-size: 1.8rem; font-weight: 700; color: #fff; margin-top: 8px; font-family: 'Fira Code', monospace; }
    .chart-container { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 24px; margin-bottom: 25px; }
    .chart-title { font-size: 1.1rem; font-weight: 600; margin-bottom: 16px; display: flex; align-items: center; gap: 8px; }
    table { width: 100%; border-collapse: collapse; margin-top: 15px; font-size: 0.9rem; }
    th, td { padding: 10px 14px; text-align: left; border-bottom: 1px solid rgba(255, 255, 255, 0.06); }
    th { color: var(--muted); font-size: 0.8rem; text-transform: uppercase; }
    td { font-family: 'Fira Code', monospace; }
  </style>
</head>"""


def generate_html_report(metrics: dict[str, Any], output_file: str) -> str:
    """Generate standalone interactive HTML Dashboard with charts.

    Args:
        metrics: Parsed metrics dictionary.
        output_file: Destination HTML filepath.

    Returns:
        str: Output filepath.
    """
    if not metrics:
        return ""

    if metrics["saturation_user"]:
        badge = (
            f'<div class="badge badge-warning">Breaking Point: '
            f'{metrics["saturation_user"]} Users</div>'
        )
    else:
        badge = '<div class="badge badge-success">Stable (No Saturation)</div>'

    head = _build_html_head()
    err_color = "#ef4444" if metrics["error_rate"] > 0 else "#22c55e"

    rows_html = ""
    for u, avg, p95, err in zip(
        metrics["users_analysis"]["levels"],
        metrics["users_analysis"]["avg_rt"],
        metrics["users_analysis"]["p95_rt"],
        metrics["users_analysis"]["error_rate"],
    ):
        e_col = "#ef4444" if err > 0 else "#22c55e"
        rows_html += (
            f"<tr><td><strong>{u} users</strong></td>"
            f"<td>{avg:.1f} ms</td><td>{p95:.1f} ms</td>"
            f'<td style="color: {e_col};">{err:.2f}%</td></tr>\n'
        )

    html_body = f"""<!DOCTYPE html>
<html lang="en">
{head}
<body>
  <div class="container">
    <header>
      <div>
        <h1>Example API Load Test Report</h1>
        <p style="color: var(--muted); font-size: 0.85rem; margin-top: 5px;">
          Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")} &bull;
          Source: {os.path.basename(metrics["file_path"])}
        </p>
      </div>
      <div>{badge}</div>
    </header>

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-title">Total Requests</div>
        <div class="kpi-value">{metrics["total_requests"]:,}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-title">Mean Throughput</div>
        <div class="kpi-value" style="color: var(--accent);">{metrics["tps"]:.1f}
          <span style="font-size: 0.9rem;">req/s</span></div>
      </div>
      <div class="kpi-card">
        <div class="kpi-title">Mean Latency</div>
        <div class="kpi-value" style="color: var(--gold);">{metrics["avg_rt"]:.0f}
          <span style="font-size: 0.9rem;">ms</span></div>
      </div>
      <div class="kpi-card">
        <div class="kpi-title">Percentile 95</div>
        <div class="kpi-value">{metrics["p95"]:.0f}
          <span style="font-size: 0.9rem;">ms</span></div>
      </div>
      <div class="kpi-card">
        <div class="kpi-title">Error Rate</div>
        <div class="kpi-value" style="color: {err_color};">{metrics["error_rate"]:.2f}%</div>
      </div>
    </div>

    <div class="chart-container">
      <div class="chart-title">1. Latency Scaling Curve vs. Concurrent Users</div>
      <canvas id="chartUsers" height="85"></canvas>
    </div>

    <div class="chart-container">
      <div class="chart-title">2. Throughput & Active Users Timeline</div>
      <canvas id="chartTimeline" height="85"></canvas>
    </div>

    <div class="chart-container">
      <div class="chart-title">Metrics Breakdown by Concurrency</div>
      <table>
        <thead>
          <tr>
            <th>Concurrent Users</th><th>Mean Latency</th><th>Percentile 95</th><th>Error Rate</th>
          </tr>
        </thead>
        <tbody>
          {rows_html}
        </tbody>
      </table>
    </div>
  </div>

  <script>
    Chart.defaults.color = '#94a3b8';
    Chart.defaults.borderColor = 'rgba(255, 255, 255, 0.08)';

    new Chart(document.getElementById('chartUsers').getContext('2d'), {{
      type: 'line',
      data: {{
        labels: {json.dumps(metrics["users_analysis"]["levels"])},
        datasets: [
          {{
            label: 'Percentile 95 (ms)',
            data: {json.dumps(metrics["users_analysis"]["p95_rt"])},
            borderColor: '#f59e0b',
            backgroundColor: 'rgba(245, 158, 11, 0.1)',
            fill: true,
            tension: 0.3
          }},
          {{
            label: 'Mean Latency (ms)',
            data: {json.dumps(metrics["users_analysis"]["avg_rt"])},
            borderColor: '#38bdf8',
            backgroundColor: 'rgba(56, 189, 248, 0.1)',
            fill: true,
            tension: 0.3
          }}
        ]
      }},
      options: {{ responsive: true, interaction: {{ mode: 'index', intersect: false }} }}
    }});

    new Chart(document.getElementById('chartTimeline').getContext('2d'), {{
      type: 'line',
      data: {{
        labels: {json.dumps(metrics["timeline"]["seconds"])},
        datasets: [
          {{
            label: 'Throughput (req/s)',
            data: {json.dumps(metrics["timeline"]["rps"])},
            borderColor: '#38bdf8',
            yAxisID: 'y',
            tension: 0.2
          }},
          {{
            label: 'Active Users',
            data: {json.dumps(metrics["timeline"]["users"])},
            borderColor: '#a855f7',
            borderDash: [5, 5],
            yAxisID: 'y1',
            tension: 0.1
          }}
        ]
      }},
      options: {{
        responsive: true,
        scales: {{
          y: {{ type: 'linear', position: 'left' }},
          y1: {{ type: 'linear', position: 'right', grid: {{ drawOnChartArea: false }} }}
        }}
      }}
    }});
  </script>
</body>
</html>
"""
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(html_body)

    return output_file


def upload_to_benchmark_hub(  # pylint: disable=too-many-locals,too-many-statements
    metrics: dict[str, Any],
    html_path: str,
    bmf_path: str,
) -> bool:
    """Upload benchmark execution results to the centralized Benchmark Hub.

    Args:
        metrics: Parsed KPI metrics dictionary.
        html_path: File path to the generated HTML report.
        bmf_path: File path to the generated Bencher Metric JSON.

    Returns:
        bool: True if upload succeeded, False otherwise.
    """
    hub_url = os.getenv("BENCHMARK_HUB_URL", "http://localhost:3000").rstrip("/")
    auto_push = os.getenv("BENCHMARK_HUB_AUTO_PUSH", "true").lower() in ("1", "true", "yes")

    if not auto_push:
        print("[INFO] Benchmark Hub auto-push is disabled (BENCHMARK_HUB_AUTO_PUSH=false).")
        return False

    project = os.getenv("BENCHMARK_PROJECT", "hello-world-api")
    branch, commit = get_git_info()
    version = os.getenv("BENCHMARK_VERSION", branch)

    u_analysis = metrics.get("users_analysis", {})
    u_levels = u_analysis.get("levels", [])
    u_avg_rt = u_analysis.get("avg_rt", [])
    single_user = u_avg_rt[0] if u_avg_rt else float(metrics.get("p50", 0.0))
    max_concurrency = u_levels[-1] if u_levels else 1
    users_bd_json = json.dumps({
        "levels": u_levels,
        "avg_rt": [round(x, 1) for x in u_avg_rt],
    })

    fields: dict[str, str] = {
        "project": project,
        "version": version,
        "branch": branch,
        "commit": commit,
        "latency_avg": str(round(float(metrics.get("avg_rt", 0.0)), 2)),
        "latency_p50": str(round(float(metrics.get("p50", 0.0)), 2)),
        "latency_p95": str(round(float(metrics.get("p95", 0.0)), 2)),
        "latency_single_user": str(round(float(single_user), 2)),
        "max_concurrency": str(int(max_concurrency)),
        "users_breakdown": users_bd_json,
        "throughput_rps": str(round(float(metrics.get("tps", 0.0)), 2)),
        "error_rate": str(round(float(metrics.get("error_rate", 0.0)), 2)),
    }

    files: dict[str, tuple[str, bytes, str]] = {}
    if os.path.isfile(html_path):
        try:
            with open(html_path, "rb") as hf:
                files["report"] = (os.path.basename(html_path), hf.read(), "text/html")
        except OSError:
            pass

    if os.path.isfile(bmf_path):
        try:
            with open(bmf_path, "rb") as bf:
                files["bmf"] = (os.path.basename(bmf_path), bf.read(), "application/json")
        except OSError:
            pass

    boundary = uuid.uuid4().hex
    body = bytearray()
    for name, value in fields.items():
        body.extend(f"--{boundary}\r\n".encode("utf-8"))
        body.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        body.extend(f"{value}\r\n".encode("utf-8"))
    for name, (filename, content, mime) in files.items():
        body.extend(f"--{boundary}\r\n".encode("utf-8"))
        disposition = f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
        body.extend(disposition.encode("utf-8"))
        body.extend(f"Content-Type: {mime}\r\n\r\n".encode("utf-8"))
        body.extend(content)
        body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode("utf-8"))

    upload_endpoint = f"{hub_url}/api/benchmarks/upload"
    req = urllib.request.Request(
        upload_endpoint,
        data=bytes(body),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=5) as resp:  # nosec B310
            resp_data = json.loads(resp.read().decode("utf-8"))
            run_info = resp_data.get("run", {})
            diff = run_info.get("latency_diff_pct")
            diff_str = f" ({diff:+.2f}% vs previous)" if diff is not None else ""
            print(f"[+] Successfully published benchmark to Benchmark Hub: {hub_url}")
            p95_val = run_info.get("latency_p95")
            print(f"    Project: {project} | Version: {version} | p95: {p95_val} ms{diff_str}")
            print(f"    View Dashboard: {hub_url}")
            return True
    except (urllib.error.URLError, TimeoutError, OSError) as err:
        print(f"[INFO] Benchmark Hub not reachable at {hub_url} ({err}). Skipping upload.")
        return False


def main() -> None:
    """Main execution function for generating reports from KPI file."""
    kpi_file = sys.argv[1] if len(sys.argv) > 1 else find_latest_kpi_file()
    if not kpi_file or not os.path.exists(kpi_file):
        print("Error: No kpi.jtl file found to generate report.", file=sys.stderr)
        sys.exit(1)

    print(f"Parsing KPI data from: {kpi_file}")
    metrics = parse_kpi_file(kpi_file)
    if not metrics:
        print("Error: Failed to extract metrics from KPI file.", file=sys.stderr)
        sys.exit(1)

    html_path = os.path.join(SCRIPT_DIR, "reporte_rendimiento.html")
    md_path = os.path.join(SCRIPT_DIR, "reporte_rendimiento.md")

    generate_html_report(metrics, html_path)
    generate_markdown_report(metrics, md_path)

    bmf_path = os.path.join(ARTIFACTS_DIR, "bencher_metric.json")
    try:
        bmf_payload = {
            "api_hello": {
                "latency": {
                    "value": round(float(metrics.get("avg_rt", 0.0)), 2),
                    "lower_value": round(float(metrics.get("p50", 0.0)), 2),
                    "upper_value": round(float(metrics.get("p95", 0.0)), 2),
                },
                "throughput": {
                    "value": round(float(metrics.get("tps", 0.0)), 2),
                },
            }
        }
        os.makedirs(os.path.dirname(bmf_path), exist_ok=True)
        with open(bmf_path, "w", encoding="utf-8") as bmf_f:
            json.dump(bmf_payload, bmf_f, indent=2)
        print(f"[OK] Bencher Metric Format (BMF) JSON: {bmf_path}")
    except OSError as err:
        print(f"[WARN] Failed to write Bencher BMF JSON: {err}")

    print(f"[OK] Interactive HTML Report: {html_path}")
    print(f"[OK] Markdown Summary Report: {md_path}")
    if metrics["saturation_user"]:
        sat = metrics["saturation_user"]
        print(f"[ALERT] Breaking point identified at {sat} concurrent users!")
    else:
        print("[INFO] Server remained stable throughout the test.")

    # Upload execution metrics and HTML dashboard to Benchmark Hub
    upload_to_benchmark_hub(metrics, html_path, bmf_path)


if __name__ == "__main__":
    main()
