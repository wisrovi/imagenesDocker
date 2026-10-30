"""Benchmark Hub - Centralized Continuous Performance & Load Test Registry.

FastAPI application providing multi-project benchmark telemetry collection,
company-wide performance overview, version regression tracking, stable version tagging,
and interactive Taurus report visualization.
"""

from datetime import datetime, timezone
import json
import os
import shutil
from typing import Any
import xml.etree.ElementTree as ET
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

DATA_DIR = os.getenv("DATA_DIR", "/app/data")
PROJECTS_DIR = os.path.join(DATA_DIR, "projects")
REPORTS_DIR = os.path.join(DATA_DIR, "reports")

os.makedirs(PROJECTS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

app = FastAPI(
    title="Benchmark Hub",
    description="Multi-project Continuous Benchmarking & Latency Regression Tracker",
    version="1.1.0",
)


class ProjectCreatePayload(BaseModel):
    """Payload for registering a project manually."""

    project: str


class SetStablePayload(BaseModel):
    """Payload for defining the official stable release version of a project."""

    version: str


def get_project_file(project: str) -> str:
    """Return the filesystem path for a given project's JSON store.

    Args:
        project: Target project identifier.

    Returns:
        str: Absolute file path.
    """
    safe_name = "".join(c for c in project if c.isalnum() or c in ("-", "_")).lower()
    return os.path.join(PROJECTS_DIR, f"{safe_name}.json")


def load_project_data(project: str) -> dict[str, Any]:
    """Load project metadata and runs, supporting backward-compatible list format.

    Args:
        project: Project slug.

    Returns:
        dict[str, Any]: Dictionary containing 'project', 'stable_version', and 'runs'.
    """
    path = get_project_file(project)
    if not os.path.isfile(path):
        return {"project": project, "stable_version": None, "runs": []}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                # Auto-migrate list structure to dict with metadata
                return {
                    "project": project,
                    "stable_version": None,
                    "runs": sorted(data, key=lambda r: r.get("timestamp", "")),
                }
            if isinstance(data, dict):
                data["runs"] = sorted(
                    data.get("runs", []), key=lambda r: r.get("timestamp", "")
                )
                return data
    except (json.JSONDecodeError, OSError):
        return {"project": project, "stable_version": None, "runs": []}
    return {"project": project, "stable_version": None, "runs": []}


def save_project_data(project: str, data: dict[str, Any]) -> None:
    """Persist project data and run records to disk.

    Args:
        project: Project slug.
        data: Dict containing project metadata and run history.
    """
    path = get_project_file(project)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_project_runs(project: str) -> list[dict[str, Any]]:
    """Load and return all stored benchmark runs for a project.

    Args:
        project: Project slug.

    Returns:
        list[dict[str, Any]]: Historical runs sorted chronologically.
    """
    return load_project_data(project).get("runs", [])


def list_all_projects() -> list[str]:
    """Retrieve all available project identifiers from the store.

    Returns:
        list[str]: Sorted list of unique project names.
    """
    projects: list[str] = []
    if os.path.isdir(PROJECTS_DIR):
        for entry in os.listdir(PROJECTS_DIR):
            if entry.endswith(".json"):
                projects.append(entry[:-5])
    return sorted(projects)


def parse_bmf_json(raw_bytes: bytes) -> dict[str, float]:
    """Extract metrics from a Bencher Metric Format (BMF) JSON payload.

    Args:
        raw_bytes: Raw JSON byte buffer.

    Returns:
        dict[str, float]: Extracted metric values.
    """
    extracted = {
        "latency_avg": 0.0,
        "latency_p50": 0.0,
        "latency_p95": 0.0,
        "throughput_rps": 0.0,
    }
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
        for _, metrics in data.items():
            if isinstance(metrics, dict):
                lat = metrics.get("latency", {})
                if isinstance(lat, dict):
                    extracted["latency_avg"] = float(lat.get("value", 0.0))
                    extracted["latency_p50"] = float(lat.get("lower_value", 0.0))
                    extracted["latency_p95"] = float(lat.get("upper_value", 0.0))
                tps = metrics.get("throughput", {})
                if isinstance(tps, dict):
                    extracted["throughput_rps"] = float(tps.get("value", 0.0))
                break
    except (json.JSONDecodeError, ValueError):
        pass
    return extracted


def parse_junit_xml(raw_bytes: bytes) -> dict[str, float]:
    """Extract test counts and errors from a standard JUnit XML report.

    Args:
        raw_bytes: Raw XML byte buffer.

    Returns:
        dict[str, float]: Extracted summary statistics.
    """
    extracted = {"error_rate": 0.0}
    try:
        root = ET.fromstring(raw_bytes.decode("utf-8"))
        errors = len(root.findall(".//error")) + len(root.findall(".//failure"))
        testcases = len(root.findall(".//testcase"))
        if testcases > 0:
            extracted["error_rate"] = round((errors / testcases) * 100.0, 2)
    except (ET.ParseError, ValueError):
        pass
    return extracted


@app.get("/api/projects", response_model=list[str])
async def get_projects() -> list[str]:
    """Return all projects with recorded benchmarks."""
    return list_all_projects()


@app.post("/api/projects", status_code=status.HTTP_201_CREATED)
async def create_project(payload: ProjectCreatePayload) -> dict[str, str]:
    """Manually register a project identifier in the store."""
    raw_name = payload.project.strip()
    safe_name = "".join(c for c in raw_name if c.isalnum() or c in ("-", "_")).lower()
    if not safe_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Project name must contain valid alphanumeric characters.",
        )
    proj_file = get_project_file(safe_name)
    if not os.path.exists(proj_file):
        save_project_data(safe_name, {"project": safe_name, "stable_version": None, "runs": []})
    return {"status": "success", "project": safe_name}


@app.delete("/api/projects/{project}")
async def delete_project(project: str) -> dict[str, str]:
    """Remove a project and its associated benchmark history and reports."""
    safe_name = "".join(c for c in project if c.isalnum() or c in ("-", "_")).lower()
    proj_file = get_project_file(safe_name)
    if os.path.isfile(proj_file):
        os.remove(proj_file)
    reports_proj_dir = os.path.join(REPORTS_DIR, safe_name)
    if os.path.isdir(reports_proj_dir):
        shutil.rmtree(reports_proj_dir, ignore_errors=True)
    return {"status": "success", "message": f"Project '{safe_name}' deleted."}


@app.post("/api/projects/{project}/stable")
async def set_stable_version(project: str, payload: SetStablePayload) -> dict[str, Any]:
    """Tag a specific version as the official stable release for a project."""
    safe_name = "".join(c for c in project if c.isalnum() or c in ("-", "_")).lower()
    proj_data = load_project_data(safe_name)
    proj_data["stable_version"] = payload.version.strip()
    save_project_data(safe_name, proj_data)
    return {
        "status": "success",
        "project": safe_name,
        "stable_version": payload.version.strip(),
    }


@app.get("/api/benchmarks/{project}")
async def get_benchmarks(project: str) -> dict[str, Any]:
    """Return all runs and metadata for a specific project with regression computations."""
    data = load_project_data(project)
    return data


@app.get("/api/overview")
async def get_company_overview() -> dict[str, Any]:  # pylint: disable=too-many-locals
    """Aggregate company-wide telemetry across all projects for executive dashboard."""
    projects = list_all_projects()
    project_summaries: list[dict[str, Any]] = []
    all_latest_latencies: list[float] = []
    all_single_user_latencies: list[float] = []
    all_latest_rps: list[float] = []
    all_latest_errors: list[float] = []
    concurrency_curves: list[dict[str, Any]] = []

    bottleneck_service: str | None = None
    min_safe_users = 999999

    for p in projects:
        p_data = load_project_data(p)
        runs = p_data.get("runs", [])
        stable_ver = p_data.get("stable_version")
        latest = runs[-1] if runs else None

        if latest:
            lat_p95 = float(latest.get("latency_p95", 0.0))
            lat_avg = float(latest.get("latency_avg", 0.0))
            single_user = float(latest.get("latency_single_user") or latest.get("latency_p50") or lat_avg)
            max_users = int(latest.get("max_concurrency") or 1)
            err_rate = float(latest.get("error_rate", 0.0))
            rps = float(latest.get("throughput_rps", 0.0))
            ver = str(latest.get("version", "unknown"))

            all_latest_latencies.append(lat_avg)
            all_single_user_latencies.append(single_user)
            all_latest_rps.append(rps)
            all_latest_errors.append(err_rate)

            # Executive UX satisfaction
            if err_rate == 0.0 and lat_avg < 1000:
                health = "Healthy"
                ux_status = "Excelente (<1s)"
            elif err_rate <= 3.0 and lat_avg < 2500:
                health = "Warning"
                ux_status = "Aceptable (1-2.5s)"
            else:
                health = "Critical"
                ux_status = "Degradado (>2.5s)"

            proj_safe_users = max_users
            proj_breaking_users = None
            users_bd = latest.get("users_breakdown")
            if users_bd and isinstance(users_bd, dict) and "levels" in users_bd and "avg_rt" in users_bd:
                concurrency_curves.append({
                    "project": p,
                    "levels": users_bd["levels"],
                    "avg_rt": users_bd["avg_rt"],
                })
                levels = users_bd.get("levels", [])
                rts = users_bd.get("avg_rt", [])
                for lvl, rt in zip(levels, rts):
                    if rt <= 1000:
                        proj_safe_users = lvl
                    elif rt > 2500 and proj_breaking_users is None:
                        proj_breaking_users = lvl

            if proj_safe_users < min_safe_users:
                min_safe_users = proj_safe_users
                bottleneck_service = p

            project_summaries.append({
                "project": p,
                "latest_version": ver,
                "stable_version": stable_ver,
                "latency_single_user": round(single_user, 1),
                "latency_avg": round(lat_avg, 1),
                "latency_p95": round(lat_p95, 1),
                "max_concurrency": max_users,
                "safe_users": proj_safe_users,
                "breaking_users": proj_breaking_users,
                "error_rate": round(err_rate, 2),
                "throughput_rps": round(rps, 1),
                "health": health,
                "ux_status": ux_status,
                "total_runs": len(runs),
                "last_tested": latest.get("timestamp"),
            })
        else:
            project_summaries.append({
                "project": p,
                "latest_version": "--",
                "stable_version": stable_ver,
                "latency_single_user": 0.0,
                "latency_avg": 0.0,
                "latency_p95": 0.0,
                "max_concurrency": 0,
                "safe_users": 0,
                "breaking_users": None,
                "error_rate": 0.0,
                "throughput_rps": 0.0,
                "health": "No Data",
                "ux_status": "Sin Datos",
                "total_runs": 0,
                "last_tested": None,
            })

    active_count = len([s for s in project_summaries if s["total_runs"] > 0])
    avg_corp_latency = round(sum(all_latest_latencies) / len(all_latest_latencies), 1) if all_latest_latencies else 0.0
    avg_single_user = round(sum(all_single_user_latencies) / len(all_single_user_latencies), 1) if all_single_user_latencies else 0.0
    total_corp_rps = round(sum(all_latest_rps), 1) if all_latest_rps else 0.0
    avg_corp_errors = round(sum(all_latest_errors) / len(all_latest_errors), 2) if all_latest_errors else 0.0
    company_safe_capacity = min_safe_users if min_safe_users != 999999 else 0

    return {
        "corporate_kpis": {
            "total_projects": len(projects),
            "active_projects": active_count,
            "corporate_avg_latency": avg_corp_latency,
            "corporate_single_user_latency": avg_single_user,
            "corporate_total_throughput": total_corp_rps,
            "corporate_avg_error_rate": avg_corp_errors,
            "company_safe_capacity": company_safe_capacity,
            "bottleneck_service": bottleneck_service or "Ninguno",
        },
        "projects": project_summaries,
        "concurrency_curves": concurrency_curves,
    }


@app.post("/api/benchmarks/upload")
async def upload_benchmark(  # pylint: disable=too-many-locals
    project: str = Form(...),
    version: str = Form("latest"),
    branch: str = Form("master"),
    commit: str = Form(""),
    latency_avg: float | None = Form(None),
    latency_p50: float | None = Form(None),
    latency_p95: float | None = Form(None),
    latency_p99: float | None = Form(None),
    latency_single_user: float | None = Form(None),
    max_concurrency: int | None = Form(None),
    users_breakdown: str | None = Form(None),
    throughput_rps: float | None = Form(None),
    error_rate: float | None = Form(None),
    bmf: UploadFile | None = File(None),
    report: UploadFile | None = File(None),
    xml: UploadFile | None = File(None),
) -> dict[str, Any]:
    """Receive and record a benchmark run from Taurus or any HTTP client."""
    now_iso = datetime.now(timezone.utc).isoformat()
    safe_ver = "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in version)
    run_id = f"{int(datetime.now(timezone.utc).timestamp())}_{safe_ver}"

    # Auto-extract metrics from BMF JSON if provided
    bmf_metrics: dict[str, float] = {}
    if bmf is not None:
        content = await bmf.read()
        if content:
            bmf_metrics = parse_bmf_json(content)

    # Auto-extract from JUnit XML if provided
    xml_metrics: dict[str, float] = {}
    if xml is not None:
        content_xml = await xml.read()
        if content_xml:
            xml_metrics = parse_junit_xml(content_xml)

    # Final resolved metrics (form overrides extracted)
    f_lat_avg = latency_avg if latency_avg is not None else bmf_metrics.get("latency_avg", 0.0)
    f_lat_p50 = latency_p50 if latency_p50 is not None else bmf_metrics.get("latency_p50", 0.0)
    f_lat_p95 = latency_p95 if latency_p95 is not None else bmf_metrics.get("latency_p95", 0.0)
    f_lat_p99 = latency_p99 if latency_p99 is not None else 0.0
    f_single = latency_single_user if latency_single_user is not None else f_lat_p50
    f_max_users = max_concurrency if max_concurrency is not None else 1
    f_rps = throughput_rps if throughput_rps is not None else bmf_metrics.get("throughput_rps", 0.0)
    f_err = error_rate if error_rate is not None else xml_metrics.get("error_rate", 0.0)

    parsed_users_bd = None
    if users_breakdown:
        try:
            parsed_users_bd = json.loads(users_breakdown)
        except json.JSONDecodeError:
            pass

    # Persist HTML report if attached
    has_report = False
    if report is not None:
        report_bytes = await report.read()
        if report_bytes:
            proj_report_dir = os.path.join(REPORTS_DIR, project)
            report_path = os.path.join(proj_report_dir, f"{run_id}.html")
            os.makedirs(os.path.dirname(report_path), exist_ok=True)
            with open(report_path, "wb") as rf:
                rf.write(report_bytes)
            has_report = True

    # Calculate regression relative to previous run
    proj_data = load_project_data(project)
    previous_runs = proj_data.get("runs", [])
    lat_diff_pct: float | None = None
    rps_diff_pct: float | None = None
    if previous_runs:
        prev = previous_runs[-1]
        prev_lat = float(prev.get("latency_p95") or prev.get("latency_avg") or 0.0)
        curr_lat = f_lat_p95 or f_lat_avg
        if prev_lat > 0:
            lat_diff_pct = round(((curr_lat - prev_lat) / prev_lat) * 100.0, 2)
        prev_rps = float(prev.get("throughput_rps") or 0.0)
        if prev_rps > 0 and f_rps > 0:
            rps_diff_pct = round(((f_rps - prev_rps) / prev_rps) * 100.0, 2)

    new_run = {
        "run_id": run_id,
        "project": project,
        "version": version,
        "branch": branch,
        "commit": commit,
        "timestamp": now_iso,
        "latency_avg": round(f_lat_avg, 2),
        "latency_p50": round(f_lat_p50, 2),
        "latency_p95": round(f_lat_p95, 2),
        "latency_p99": round(f_lat_p99, 2),
        "latency_single_user": round(f_single, 2),
        "max_concurrency": f_max_users,
        "users_breakdown": parsed_users_bd,
        "throughput_rps": round(f_rps, 2),
        "error_rate": round(f_err, 2),
        "has_report": has_report,
        "latency_diff_pct": lat_diff_pct,
        "throughput_diff_pct": rps_diff_pct,
    }

    previous_runs.append(new_run)
    proj_data["runs"] = previous_runs
    save_project_data(project, proj_data)

    return {
        "status": "success",
        "message": f"Benchmark recorded for '{project}' version '{version}'",
        "run": new_run,
    }


@app.api_route("/reports/{project}/{run_id}", methods=["GET", "HEAD"], response_class=HTMLResponse)
async def view_report(project: str, run_id: str) -> HTMLResponse:
    """Serve the stored interactive HTML report for a specific run."""
    report_path = os.path.join(REPORTS_DIR, project, f"{run_id}.html")
    if not os.path.isfile(report_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Interactive report not found for this execution.",
        )
    with open(report_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
async def dashboard_ui() -> HTMLResponse:
    """Serve the single-page responsive web dashboard with tabs."""
    html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>eCaptureDtech - Continuous Benchmark Hub</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <style>
    body { background-color: #0b0f19; color: #f1f5f9; font-family: ui-sans-serif, system-ui, sans-serif; }
    .card { background-color: #111827; border: 1px solid #1f2937; border-radius: 0.75rem; }
    .tab-active { border-bottom: 2px solid #38bdf8; color: #38bdf8; font-weight: 600; }
    .tab-inactive { color: #94a3b8; }
    .tab-inactive:hover { color: #f1f5f9; }
  </style>
</head>
<body class="min-h-screen flex flex-col">
  <!-- Header -->
  <header class="border-b border-gray-800 bg-gray-900/60 backdrop-blur sticky top-0 z-50">
    <div class="max-w-7xl mx-auto px-4 py-3 flex flex-col sm:flex-row items-center justify-between gap-4">
      <div class="flex items-center space-x-3">
        <span class="text-2xl">⚡</span>
        <div>
          <h1 class="text-xl font-bold text-white tracking-wide">Benchmark Hub</h1>
          <p class="text-xs text-gray-400">eCaptureDtech Continuous Performance & Regression Registry</p>
        </div>
      </div>

      <!-- Navigation Tabs -->
      <nav class="flex space-x-2 bg-gray-800/80 p-1 rounded-xl border border-gray-700/60 text-sm">
        <button id="tabBtnOverview" onclick="switchView('overview')" class="px-4 py-2 rounded-lg transition flex items-center gap-2 bg-gray-900 text-cyan-400 font-semibold shadow">
          <span>🏢</span> <span>Company Overview</span>
        </button>
        <button id="tabBtnProject" onclick="switchView('project')" class="px-4 py-2 rounded-lg transition flex items-center gap-2 text-gray-400 hover:text-white">
          <span>🔬</span> <span>Project Deep Dive</span>
        </button>
      </nav>

      <!-- Project Quick Selector & Actions (Visible on Project View) -->
      <div id="projectHeaderControls" class="hidden flex items-center space-x-2 w-full sm:w-auto">
        <label for="projectSelector" class="text-xs text-gray-400 font-medium uppercase">Project:</label>
        <select id="projectSelector" onchange="switchProject(this.value)" class="bg-gray-800 border border-gray-700 text-white text-sm rounded-lg px-3 py-1.5 focus:ring-blue-500 focus:border-blue-500 outline-none flex-1 sm:w-52">
          <option value="">Loading...</option>
        </select>
        <button onclick="promptNewProject()" title="Add New Project" class="bg-blue-600 hover:bg-blue-500 text-white font-medium px-3 py-1.5 rounded-lg text-xs flex items-center gap-1 transition shadow">
          <span>+</span> <span>New</span>
        </button>
        <button onclick="deleteCurrentProject()" title="Delete Selected Project" class="bg-gray-800 hover:bg-red-950/60 hover:text-red-400 text-gray-400 px-2.5 py-1.5 rounded-lg text-xs border border-gray-700 transition">
          🗑️
        </button>
        <button onclick="refreshData()" title="Refresh" class="bg-gray-800 hover:bg-gray-700 text-gray-300 px-2.5 py-1.5 rounded-lg text-xs border border-gray-700">↻</button>
      </div>

      <!-- Overview Refresh Button (Visible on Overview View) -->
      <div id="overviewHeaderControls" class="flex items-center space-x-2">
        <button onclick="promptNewProject()" title="Register New Project" class="bg-blue-600 hover:bg-blue-500 text-white font-medium px-3 py-1.5 rounded-lg text-xs flex items-center gap-1 transition shadow">
          <span>+</span> <span>Register Project</span>
        </button>
        <button onclick="loadCompanyOverview()" title="Refresh Overview" class="bg-gray-800 hover:bg-gray-700 text-gray-300 px-3 py-1.5 rounded-lg text-xs border border-gray-700 transition">
          ↻ Refresh
        </button>
      </div>
    </div>
  </header>

  <!-- ===================================================================== -->
  <!-- VIEW 1: COMPANY OVERVIEW DASHBOARD -->
  <!-- ===================================================================== -->
  <main id="viewOverview" class="max-w-7xl mx-auto px-4 py-8 flex-1 w-full space-y-6">
    <!-- Corporate Summary KPI Cards -->
    <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
      <div class="card p-5">
        <p class="text-xs font-semibold text-gray-400 uppercase tracking-wider">Total Microservicios</p>
        <h3 id="corpTotalProjects" class="text-3xl font-bold text-white mt-1">--</h3>
        <p id="corpActiveProjects" class="text-xs text-gray-500 mt-1">Servicios registrados</p>
      </div>
      <div class="card p-5 border-emerald-900/60 bg-gradient-to-b from-emerald-950/20 to-gray-900">
        <p class="text-xs font-semibold text-emerald-400 uppercase tracking-wider">Capacidad Segura (CEO)</p>
        <h3 id="corpSafeCapacity" class="text-3xl font-bold text-emerald-400 mt-1">--</h3>
        <p class="text-xs text-gray-400 mt-1">Usuarios simultáneos con UX &lt;1s</p>
      </div>
      <div class="card p-5">
        <p class="text-xs font-semibold text-gray-400 uppercase tracking-wider">Velocidad Base (1 Usuario)</p>
        <h3 id="corpSingleUserLat" class="text-3xl font-bold text-cyan-400 mt-1">--</h3>
        <p class="text-xs text-gray-500 mt-1">Sin contención de tráfico</p>
      </div>
      <div class="card p-5">
        <p class="text-xs font-semibold text-gray-400 uppercase tracking-wider">Latencia Media Bajo Carga</p>
        <h3 id="corpAvgLat" class="text-3xl font-bold text-white mt-1">--</h3>
        <p class="text-xs text-gray-500 mt-1">En pruebas de estrés masivas</p>
      </div>
      <div class="card p-5">
        <p class="text-xs font-semibold text-gray-400 uppercase tracking-wider">Fiabilidad / Error Rate</p>
        <h3 id="corpAvgError" class="text-3xl font-bold text-amber-400 mt-1">--</h3>
        <p class="text-xs text-gray-500 mt-1">Tasa global de fallos</p>
      </div>
    </div>

    <!-- Company-wide Charts -->
    <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
      <div class="card p-6 flex flex-col justify-between">
        <div class="flex flex-col sm:flex-row sm:items-center justify-between mb-4 gap-2">
          <div>
            <div class="flex items-center gap-2">
              <h3 class="text-lg font-bold text-white">🚦 Capacidad Máxima y Experiencia de Usuario</h3>
              <span class="text-xs font-mono bg-emerald-950/70 text-emerald-400 px-2 py-0.5 rounded border border-emerald-800">SLA CEO</span>
            </div>
            <p class="text-xs text-gray-400">¿Cuántos usuarios simultáneos aguanta la empresa antes de degradarse?</p>
          </div>
          <!-- Legend / UX Zones pills -->
          <div class="flex flex-wrap items-center gap-1.5 text-[11px] font-medium">
            <span class="px-2 py-0.5 rounded bg-emerald-950/70 text-emerald-400 border border-emerald-800/80">🟢 &lt;1s Excelente</span>
            <span class="px-2 py-0.5 rounded bg-amber-950/70 text-amber-400 border border-amber-800/80">🟡 1-2.5s Aceptable</span>
            <span class="px-2 py-0.5 rounded bg-red-950/70 text-red-400 border border-red-800/80">🔴 &gt;2.5s Crítico</span>
          </div>
        </div>
        
        <!-- Executive Bottleneck Callout -->
        <div id="corpExecutiveInsight" class="mb-3 p-3 rounded-lg bg-gray-900/90 border border-gray-800 flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-xs">
          <div class="flex items-center gap-2">
            <span class="text-base">💡</span>
            <span id="corpCapacityInsightText" class="text-gray-300">Analizando límites de concurrencia y experiencia de cliente...</span>
          </div>
          <div class="flex items-center gap-2">
            <span class="text-gray-400">Cuello de botella:</span>
            <span id="corpCapacityBottleBadge" class="font-mono text-cyan-400 font-semibold bg-gray-800 px-2 py-0.5 rounded border border-gray-700">--</span>
          </div>
        </div>

        <div class="h-72 relative">
          <canvas id="corpConcurrencyChart"></canvas>
        </div>
      </div>

      <div class="card p-6 flex flex-col justify-between">
        <div class="flex flex-col sm:flex-row sm:items-center justify-between mb-4 gap-2">
          <div>
            <div class="flex items-center gap-2">
              <h3 class="text-lg font-bold text-white">⚡ Velocidad Base vs. Hora Punta</h3>
              <span class="text-xs font-mono bg-indigo-950/60 text-indigo-400 px-2.5 py-0.5 rounded border border-indigo-800">Impacto Carga</span>
            </div>
            <p class="text-xs text-gray-400">Respuesta con 1 solo cliente (óptimo) vs. respuesta bajo estrés masivo</p>
          </div>
          <span class="text-xs font-mono bg-gray-800 text-gray-300 px-2.5 py-1 rounded border border-gray-700">Tiempo de Espera</span>
        </div>
        <div class="h-72">
          <canvas id="corpBaselineChart"></canvas>
        </div>
      </div>
    </div>

    <!-- Master Services Table -->
    <div class="card overflow-hidden">
      <div class="p-5 border-b border-gray-800 flex items-center justify-between">
        <div>
          <h3 class="text-lg font-bold text-white">🏢 Enterprise Services & Official Releases</h3>
          <p class="text-xs text-gray-400">Status, baseline latency, load behavior, and designated stable versions</p>
        </div>
        <span id="corpTableCount" class="text-xs font-mono bg-gray-800 text-gray-300 px-3 py-1 rounded-full border border-gray-700">0 services</span>
      </div>

      <div class="overflow-x-auto">
        <table class="w-full text-left text-sm">
          <thead class="bg-gray-900/60 text-xs uppercase text-gray-400 border-b border-gray-800">
            <tr>
              <th class="py-3.5 px-4 font-semibold">Service / Project</th>
              <th class="py-3.5 px-4 font-semibold">Latest Tested</th>
              <th class="py-3.5 px-4 font-semibold">Official Stable</th>
              <th class="py-3.5 px-4 font-semibold">1-User Base</th>
              <th class="py-3.5 px-4 font-semibold">Load Avg</th>
              <th class="py-3.5 px-4 font-semibold">p95 Latency</th>
              <th class="py-3.5 px-4 font-semibold">Tested Users</th>
              <th class="py-3.5 px-4 font-semibold">Límite Seguro (CEO)</th>
              <th class="py-3.5 px-4 font-semibold">Error Rate</th>
              <th class="py-3.5 px-4 font-semibold">Status</th>
              <th class="py-3.5 px-4 font-semibold text-right">Action</th>
            </tr>
          </thead>
          <tbody id="corpTableBody" class="divide-y divide-gray-800/60">
            <tr>
              <td colspan="11" class="py-8 text-center text-gray-500">Loading company overview...</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </main>

  <!-- ===================================================================== -->
  <!-- VIEW 2: PROJECT DEEP DIVE (VERSION HISTORY & REGRESSION ANALYSIS) -->
  <!-- ===================================================================== -->
  <main id="viewProject" class="hidden max-w-7xl mx-auto px-4 py-8 flex-1 w-full space-y-6">
    <!-- Stat Cards -->
    <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
      <div class="card p-5">
        <p class="text-xs font-semibold text-gray-400 uppercase tracking-wider">Total Recorded Runs</p>
        <h3 id="statTotalRuns" class="text-2xl font-bold text-white mt-1">--</h3>
        <p id="statProjectName" class="text-xs text-gray-500 mt-1">No project selected</p>
      </div>
      <div class="card p-5">
        <p class="text-xs font-semibold text-gray-400 uppercase tracking-wider">Latest Latency (p95)</p>
        <h3 id="statLatP95" class="text-2xl font-bold text-cyan-400 mt-1">--</h3>
        <p id="statLatDelta" class="text-xs text-gray-500 mt-1">vs previous version</p>
      </div>
      <div class="card p-5">
        <p class="text-xs font-semibold text-gray-400 uppercase tracking-wider">Latest Throughput (RPS)</p>
        <h3 id="statRps" class="text-2xl font-bold text-emerald-400 mt-1">--</h3>
        <p id="statRpsDelta" class="text-xs text-gray-500 mt-1">vs previous version</p>
      </div>
      <div class="card p-5">
        <p class="text-xs font-semibold text-gray-400 uppercase tracking-wider">Error Rate & Stable</p>
        <h3 id="statErrorRate" class="text-2xl font-bold text-amber-400 mt-1">--</h3>
        <p id="statStableBadge" class="text-xs text-yellow-400 mt-1">Stable: not set</p>
      </div>
    </div>

    <!-- Regression Alert Banner -->
    <div id="regressionAlert" class="hidden border-l-4 border-red-500 bg-red-950/40 p-4 rounded-r-lg">
      <div class="flex items-center space-x-3">
        <span class="text-red-400 text-xl font-bold">⚠️</span>
        <div>
          <h4 class="text-sm font-semibold text-red-200">Performance Regression Detected!</h4>
          <p id="regressionAlertMsg" class="text-xs text-red-300/80 mt-0.5">Latency in the latest run has increased compared to the previous version.</p>
        </div>
      </div>
    </div>

    <!-- Timeline Progression Chart -->
    <div class="card p-6">
      <div class="flex items-center justify-between mb-4">
        <div>
          <h3 class="text-lg font-bold text-white">Version Evolution Timeline</h3>
          <p class="text-xs text-gray-400">Tracking latency (p95 and mean) and throughput across consecutive releases</p>
        </div>
        <div class="flex items-center gap-2">
          <span class="inline-block w-3 h-3 rounded-full bg-cyan-400"></span>
          <span class="text-xs text-gray-400">Latency p95</span>
          <span class="inline-block w-3 h-3 rounded-full bg-emerald-400 ml-2"></span>
          <span class="text-xs text-gray-400">RPS</span>
        </div>
      </div>
      <div class="h-80">
        <canvas id="timelineChart"></canvas>
      </div>
    </div>

    <!-- Runs Table -->
    <div class="card overflow-hidden">
      <div class="p-5 border-b border-gray-800 flex items-center justify-between">
        <div>
          <h3 class="text-lg font-bold text-white">Benchmark History & Execution Reports</h3>
          <p class="text-xs text-gray-400">Click on any run to inspect the interactive Taurus HTML report or mark stable release</p>
        </div>
        <span id="tableRunCount" class="text-xs font-mono bg-gray-800 text-gray-300 px-3 py-1 rounded-full border border-gray-700">0 runs</span>
      </div>

      <div class="overflow-x-auto">
        <table class="w-full text-left text-sm">
          <thead class="bg-gray-900/60 text-xs uppercase text-gray-400 border-b border-gray-800">
            <tr>
              <th class="py-3 px-4 font-semibold">Version / Tag</th>
              <th class="py-3 px-4 font-semibold">Branch</th>
              <th class="py-3 px-4 font-semibold">Execution Date</th>
              <th class="py-3 px-4 font-semibold">Single User</th>
              <th class="py-3 px-4 font-semibold">p95 Latency</th>
              <th class="py-3 px-4 font-semibold">Mean Latency</th>
              <th class="py-3 px-4 font-semibold">Throughput</th>
              <th class="py-3 px-4 font-semibold">Regression Delta</th>
              <th class="py-3 px-4 font-semibold">Errors</th>
              <th class="py-3 px-4 font-semibold text-right">Actions</th>
            </tr>
          </thead>
          <tbody id="runsTableBody" class="divide-y divide-gray-800/60">
            <tr>
              <td colspan="10" class="py-8 text-center text-gray-500">Loading benchmark runs...</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </main>

  <script>
    let currentView = 'overview';
    let currentProject = '';
    let projectMetadata = {};
    let timelineChart = null;
    let corpConcurrencyChart = null;
    let corpBaselineChart = null;

    // View Switching
    function switchView(view) {
      currentView = view;
      const vOverview = document.getElementById('viewOverview');
      const vProject = document.getElementById('viewProject');
      const btnOverview = document.getElementById('tabBtnOverview');
      const btnProject = document.getElementById('tabBtnProject');
      const pControls = document.getElementById('projectHeaderControls');
      const oControls = document.getElementById('overviewHeaderControls');

      if (view === 'overview') {
        vOverview.classList.remove('hidden');
        vProject.classList.add('hidden');
        btnOverview.className = 'px-4 py-2 rounded-lg transition flex items-center gap-2 bg-gray-900 text-cyan-400 font-semibold shadow';
        btnProject.className = 'px-4 py-2 rounded-lg transition flex items-center gap-2 text-gray-400 hover:text-white';
        pControls.classList.add('hidden');
        oControls.classList.remove('hidden');
        loadCompanyOverview();
      } else {
        vOverview.classList.add('hidden');
        vProject.classList.remove('hidden');
        btnOverview.className = 'px-4 py-2 rounded-lg transition flex items-center gap-2 text-gray-400 hover:text-white';
        btnProject.className = 'px-4 py-2 rounded-lg transition flex items-center gap-2 bg-gray-900 text-cyan-400 font-semibold shadow';
        pControls.classList.remove('hidden');
        oControls.classList.add('hidden');
        loadProjects(currentProject);
      }
    }

    function drillDownProject(projectName) {
      currentProject = projectName;
      switchView('project');
      const selector = document.getElementById('projectSelector');
      if (selector) selector.value = projectName;
      fetchProjectData(projectName);
    }

    // =========================================================================
    // COMPANY OVERVIEW LOGIC
    // =========================================================================
    async function loadCompanyOverview() {
      try {
        const res = await fetch('/api/overview');
        const data = await res.json();
        renderCompanyKPIs(data.corporate_kpis);
        renderCompanyTable(data.projects);
        renderCompanyCharts(data);
      } catch (err) {
        console.error('Failed to load company overview:', err);
      }
    }

    function renderCompanyKPIs(kpis) {
      document.getElementById('corpTotalProjects').textContent = kpis.total_projects;
      document.getElementById('corpActiveProjects').textContent = `${kpis.active_projects} activos con datos`;
      const safeCapEl = document.getElementById('corpSafeCapacity');
      if (safeCapEl) {
        safeCapEl.textContent = kpis.company_safe_capacity > 0 ? `${kpis.company_safe_capacity} usuarios` : 'Sin Límite';
      }
      document.getElementById('corpSingleUserLat').textContent = `${kpis.corporate_single_user_latency} ms`;
      document.getElementById('corpAvgLat').textContent = `${kpis.corporate_avg_latency} ms`;
      document.getElementById('corpAvgError').textContent = `${kpis.corporate_avg_error_rate}%`;
    }

    function renderCompanyTable(projects) {
      const tbody = document.getElementById('corpTableBody');
      const countEl = document.getElementById('corpTableCount');
      tbody.innerHTML = '';
      countEl.textContent = `${projects.length} microservicios`;

      if (projects.length === 0) {
        tbody.innerHTML = '<tr><td colspan="11" class="py-8 text-center text-gray-500">No hay servicios registrados. Haz clic en "+ Registrar Proyecto" para comenzar.</td></tr>';
        return;
      }

      projects.forEach(p => {
        const tr = document.createElement('tr');
        tr.className = 'hover:bg-gray-850/40 transition';

        let healthBadge = '';
        if (p.health === 'Healthy') {
          healthBadge = '<span class="inline-flex items-center px-2 py-0.5 rounded text-xs font-medium bg-emerald-950/80 text-emerald-400 border border-emerald-800">🟢 Saludable</span>';
        } else if (p.health === 'Warning') {
          healthBadge = '<span class="inline-flex items-center px-2 py-0.5 rounded text-xs font-medium bg-amber-950/80 text-amber-400 border border-amber-800">🟡 Atención</span>';
        } else if (p.health === 'Critical') {
          healthBadge = '<span class="inline-flex items-center px-2 py-0.5 rounded text-xs font-medium bg-red-950/80 text-red-400 border border-red-800">🔴 Crítico</span>';
        } else {
          healthBadge = '<span class="inline-flex items-center px-2 py-0.5 rounded text-xs font-medium bg-gray-800 text-gray-400">⚪ Sin Datos</span>';
        }

        const stableBadge = p.stable_version
          ? `<span class="inline-flex items-center px-2 py-0.5 rounded text-xs font-mono font-semibold bg-yellow-950/80 text-yellow-300 border border-yellow-700">⭐ ${p.stable_version}</span>`
          : '<span class="text-xs text-gray-500 italic">No fijada</span>';

        let safeCapBadge = '<span class="text-xs text-gray-500 italic">No evaluado</span>';
        if (p.safe_users > 0) {
          safeCapBadge = `<span class="inline-flex items-center px-2 py-0.5 rounded text-xs font-semibold bg-emerald-950/70 text-emerald-400 border border-emerald-800">🟢 Hasta ${p.safe_users} users (&lt;1s)</span>`;
          if (p.breaking_users) {
            safeCapBadge += ` <span class="inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-semibold bg-red-950/70 text-red-400 border border-red-800 ml-1">🔴 Límite ${p.breaking_users}</span>`;
          }
        }

        tr.innerHTML = `
          <td class="py-3.5 px-4 font-medium text-white flex items-center gap-2">
            <span>📦</span> <button onclick="drillDownProject('${p.project}')" class="text-cyan-400 hover:underline font-semibold">${p.project}</button>
          </td>
          <td class="py-3.5 px-4 font-mono text-gray-300">${p.latest_version}</td>
          <td class="py-3.5 px-4">${stableBadge}</td>
          <td class="py-3.5 px-4 font-mono text-emerald-400 font-semibold">${p.latency_single_user} ms</td>
          <td class="py-3.5 px-4 font-mono text-gray-300">${p.latency_avg} ms</td>
          <td class="py-3.5 px-4 font-mono text-cyan-400 font-bold">${p.latency_p95} ms</td>
          <td class="py-3.5 px-4 font-mono text-gray-400">${p.max_concurrency} users</td>
          <td class="py-3.5 px-4">${safeCapBadge}</td>
          <td class="py-3.5 px-4 font-mono ${p.error_rate > 0 ? 'text-red-400 font-bold' : 'text-gray-400'}">${p.error_rate}%</td>
          <td class="py-3.5 px-4">${healthBadge}</td>
          <td class="py-3.5 px-4 text-right">
            <button onclick="drillDownProject('${p.project}')" class="text-xs bg-gray-800 hover:bg-gray-700 text-cyan-400 border border-gray-700 px-3 py-1.5 rounded-lg transition font-medium">
              Detalle →
            </button>
          </td>
        `;
        tbody.appendChild(tr);
      });
    }

    function renderCompanyCharts(data) {
      // Update executive insight banner
      const insightText = document.getElementById('corpCapacityInsightText');
      const bottleBadge = document.getElementById('corpCapacityBottleBadge');
      if (insightText && data.corporate_kpis) {
        const safeCap = data.corporate_kpis.company_safe_capacity;
        const bottle = data.corporate_kpis.bottleneck_service;
        if (safeCap > 0) {
          insightText.innerHTML = `La arquitectura corporativa garantiza respuesta instantánea (<strong class="text-emerald-400">&lt;1 segundo</strong>) hasta <strong class="text-white">${safeCap} usuarios simultáneos</strong> en todos sus microservicios.`;
        } else {
          insightText.textContent = 'Métricas agregadas recopiladas durante las sesiones de prueba.';
        }
        if (bottleBadge) {
          bottleBadge.textContent = bottle || 'Ninguno';
        }
      }

      // 1. Multi-project Concurrency Curves Chart with UX SLA Zones
      const ctxCurves = document.getElementById('corpConcurrencyChart').getContext('2d');
      if (corpConcurrencyChart) corpConcurrencyChart.destroy();

      const palette = ['#38bdf8', '#34d399', '#f59e0b', '#a855f7', '#ec4899', '#6366f1'];
      const datasets = [];

      data.concurrency_curves.forEach((c, idx) => {
        datasets.push({
          label: c.project,
          data: c.levels.map((lvl, i) => ({ x: lvl, y: c.avg_rt[i] })),
          borderColor: palette[idx % palette.length],
          backgroundColor: palette[idx % palette.length] + '22',
          tension: 0.3,
          borderWidth: 2.5,
          pointRadius: 4,
          pointHoverRadius: 6,
        });
      });

      // Chart.js Plugin for SLA Background Zones (Green/Yellow/Red bands)
      const uxZonesPlugin = {
        id: 'uxZones',
        beforeDraw(chart) {
          const { ctx, chartArea, scales } = chart;
          if (!chartArea || !scales.y) return;
          const { top, bottom, left, right } = chartArea;
          const y = scales.y;

          const y0 = y.getPixelForValue(0);
          const y1000 = y.getPixelForValue(1000);
          const y2500 = y.getPixelForValue(2500);

          ctx.save();

          // Green Zone: 0 - 1000 ms (Excellent UX)
          const gTop = Math.max(top, Math.min(bottom, y1000));
          const gBottom = Math.min(bottom, y0);
          if (gBottom > gTop) {
            ctx.fillStyle = 'rgba(16, 185, 129, 0.08)';
            ctx.fillRect(left, gTop, right - left, gBottom - gTop);
          }

          // Yellow Zone: 1000 - 2500 ms (Acceptable UX)
          const yTop = Math.max(top, Math.min(bottom, y2500));
          const yBottom = Math.min(bottom, y1000);
          if (yBottom > yTop) {
            ctx.fillStyle = 'rgba(245, 158, 11, 0.08)';
            ctx.fillRect(left, yTop, right - left, yBottom - yTop);
          }

          // Red Zone: > 2500 ms (Degraded / Critical)
          if (y2500 > top) {
            ctx.fillStyle = 'rgba(239, 68, 68, 0.08)';
            ctx.fillRect(left, top, right - left, Math.min(bottom, y2500) - top);
          }

          // SLA threshold divider lines
          ctx.setLineDash([4, 4]);
          ctx.lineWidth = 1;

          // 1000 ms line
          if (y1000 >= top && y1000 <= bottom) {
            ctx.strokeStyle = 'rgba(16, 185, 129, 0.5)';
            ctx.beginPath();
            ctx.moveTo(left, y1000);
            ctx.lineTo(right, y1000);
            ctx.stroke();
            ctx.fillStyle = '#10b981';
            ctx.font = '10px ui-sans-serif, system-ui';
            ctx.fillText('🟢 Límite Excelente (1s)', right - 130, y1000 - 4);
          }

          // 2500 ms line
          if (y2500 >= top && y2500 <= bottom) {
            ctx.strokeStyle = 'rgba(239, 68, 68, 0.5)';
            ctx.beginPath();
            ctx.moveTo(left, y2500);
            ctx.lineTo(right, y2500);
            ctx.stroke();
            ctx.fillStyle = '#ef4444';
            ctx.font = '10px ui-sans-serif, system-ui';
            ctx.fillText('🔴 Límite Tolerable (2.5s)', right - 135, y2500 - 4);
          }

          ctx.restore();
        }
      };

      corpConcurrencyChart = new Chart(ctxCurves, {
        type: 'line',
        data: { datasets: datasets },
        plugins: [uxZonesPlugin],
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { labels: { color: '#94a3b8' } },
            tooltip: {
              callbacks: {
                label: function(context) {
                  const ms = context.parsed.y;
                  let exp = '🟢 Excelente (<1s)';
                  if (ms > 2500) exp = '🔴 Crítico (>2.5s)';
                  else if (ms > 1000) exp = '🟡 Aceptable (1-2.5s)';
                  return ` ${context.dataset.label}: ${ms} ms (${exp})`;
                }
              }
            }
          },
          scales: {
            x: {
              type: 'linear',
              title: { display: true, text: 'Usuarios Simultáneos (Concurrencia)', color: '#94a3b8' },
              ticks: { color: '#94a3b8' },
              grid: { color: 'rgba(255, 255, 255, 0.05)' }
            },
            y: {
              title: { display: true, text: 'Tiempo de Respuesta (ms)', color: '#38bdf8' },
              ticks: { color: '#38bdf8' },
              grid: { color: 'rgba(255, 255, 255, 0.05)' }
            }
          }
        }
      });

      // 2. Baseline vs Peak Concurrency Latency Bar Chart
      const ctxBars = document.getElementById('corpBaselineChart').getContext('2d');
      if (corpBaselineChart) corpBaselineChart.destroy();

      const validProjs = data.projects.filter(p => p.total_runs > 0);
      corpBaselineChart = new Chart(ctxBars, {
        type: 'bar',
        data: {
          labels: validProjs.map(p => p.project),
          datasets: [
            {
              label: 'Velocidad Óptima (1 Usuario)',
              data: validProjs.map(p => p.latency_single_user),
              backgroundColor: '#10b981',
              borderRadius: 4,
            },
            {
              label: 'p95 Bajo Carga Máxima',
              data: validProjs.map(p => p.latency_p95),
              backgroundColor: '#38bdf8',
              borderRadius: 4,
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { labels: { color: '#94a3b8' } },
            tooltip: {
              callbacks: {
                label: function(context) {
                  return ` ${context.dataset.label}: ${context.parsed.y} ms`;
                }
              }
            }
          },
          scales: {
            x: { ticks: { color: '#94a3b8' }, grid: { display: false } },
            y: {
              title: { display: true, text: 'Tiempo de Respuesta (ms)', color: '#94a3b8' },
              ticks: { color: '#94a3b8' },
              grid: { color: 'rgba(255, 255, 255, 0.05)' }
            }
          }
        }
      });
    }

    // =========================================================================
    // PROJECT DEEP DIVE LOGIC
    // =========================================================================
    async function loadProjects(selectProject = null) {
      try {
        const res = await fetch('/api/projects');
        const projects = await res.json();
        const selector = document.getElementById('projectSelector');
        selector.innerHTML = '';

        if (projects.length === 0) {
          selector.innerHTML = '<option value="">(No projects - click + New)</option>';
          renderStats([]);
          renderTable([], '');
          if (timelineChart) timelineChart.destroy();
          return;
        }

        projects.forEach(p => {
          const opt = document.createElement('option');
          opt.value = p;
          opt.textContent = p;
          selector.appendChild(opt);
        });

        const target = (selectProject && projects.includes(selectProject))
          ? selectProject
          : (currentProject && projects.includes(currentProject))
            ? currentProject
            : projects[0];

        selector.value = target;
        currentProject = target;
        fetchProjectData(target);
      } catch (err) {
        console.error('Failed to load projects:', err);
      }
    }

    function switchProject(project) {
      if (!project) return;
      currentProject = project;
      fetchProjectData(project);
    }

    function refreshData() {
      if (currentProject) fetchProjectData(currentProject);
      else loadProjects();
    }

    async function fetchProjectData(project) {
      document.getElementById('statProjectName').textContent = project;
      try {
        const res = await fetch(`/api/benchmarks/${encodeURIComponent(project)}`);
        const data = await res.json();
        projectMetadata = data;
        const runs = data.runs || [];
        renderStats(runs, data.stable_version);
        renderTable(runs, project, data.stable_version);
        renderChart(runs);
      } catch (err) {
        console.error('Failed to fetch benchmark runs:', err);
      }
    }

    function renderStats(runs, stableVersion) {
      document.getElementById('statTotalRuns').textContent = runs.length;
      document.getElementById('tableRunCount').textContent = `${runs.length} runs recorded`;
      const alertBox = document.getElementById('regressionAlert');
      const stableBadge = document.getElementById('statStableBadge');

      if (stableVersion) {
        stableBadge.innerHTML = `⭐ Stable Version: <span class="font-bold text-yellow-300 font-mono">${stableVersion}</span>`;
      } else {
        stableBadge.textContent = 'Stable: not defined';
      }

      if (runs.length === 0) {
        document.getElementById('statLatP95').textContent = '--';
        document.getElementById('statLatDelta').textContent = 'No data';
        document.getElementById('statRps').textContent = '--';
        document.getElementById('statRpsDelta').textContent = 'No data';
        document.getElementById('statErrorRate').textContent = '--';
        alertBox.classList.add('hidden');
        return;
      }

      const latest = runs[runs.length - 1];
      document.getElementById('statLatP95').textContent = `${latest.latency_p95} ms`;
      document.getElementById('statRps').textContent = `${latest.throughput_rps} req/s`;
      document.getElementById('statErrorRate').textContent = `${latest.error_rate}%`;

      // Delta Latency
      const deltaEl = document.getElementById('statLatDelta');
      if (latest.latency_diff_pct !== null && latest.latency_diff_pct !== undefined) {
        if (latest.latency_diff_pct > 0) {
          deltaEl.innerHTML = `<span class="text-red-400 font-semibold">+${latest.latency_diff_pct}%</span> vs previous`;
        } else {
          deltaEl.innerHTML = `<span class="text-emerald-400 font-semibold">${latest.latency_diff_pct}%</span> vs previous`;
        }
      } else {
        deltaEl.textContent = 'Baseline run';
      }

      // Delta Throughput
      const rpsDeltaEl = document.getElementById('statRpsDelta');
      if (latest.throughput_diff_pct !== null && latest.throughput_diff_pct !== undefined) {
        if (latest.throughput_diff_pct >= 0) {
          rpsDeltaEl.innerHTML = `<span class="text-emerald-400 font-semibold">+${latest.throughput_diff_pct}%</span> vs previous`;
        } else {
          rpsDeltaEl.innerHTML = `<span class="text-red-400 font-semibold">${latest.throughput_diff_pct}%</span> vs previous`;
        }
      } else {
        rpsDeltaEl.textContent = 'Baseline run';
      }

      // Check regression alert
      if (latest.latency_diff_pct && latest.latency_diff_pct > 15.0) {
        alertBox.classList.remove('hidden');
        document.getElementById('regressionAlertMsg').textContent =
          `Latency p95 in version '${latest.version}' increased by ${latest.latency_diff_pct}% relative to the previous benchmark!`;
      } else {
        alertBox.classList.add('hidden');
      }
    }

    function renderTable(runs, project, stableVersion) {
      const tbody = document.getElementById('runsTableBody');
      tbody.innerHTML = '';

      if (runs.length === 0) {
        tbody.innerHTML = '<tr><td colspan="10" class="py-8 text-center text-gray-500">No benchmark records found for this project.</td></tr>';
        return;
      }

      const revRuns = [...runs].reverse();
      revRuns.forEach(r => {
        const tr = document.createElement('tr');
        tr.className = 'hover:bg-gray-850/40 transition';

        let badge = '<span class="text-gray-500 font-mono text-xs">Baseline</span>';
        if (r.latency_diff_pct !== null && r.latency_diff_pct !== undefined) {
          if (r.latency_diff_pct > 0) {
            badge = `<span class="inline-flex items-center px-2 py-0.5 rounded text-xs font-semibold bg-red-950/80 text-red-400 border border-red-800">▲ +${r.latency_diff_pct}%</span>`;
          } else {
            badge = `<span class="inline-flex items-center px-2 py-0.5 rounded text-xs font-semibold bg-emerald-950/80 text-emerald-400 border border-emerald-800">▼ ${r.latency_diff_pct}%</span>`;
          }
        }

        const isCurrentStable = stableVersion === r.version;
        const stableButton = isCurrentStable
          ? '<span class="inline-flex items-center px-2 py-1 rounded text-xs font-bold bg-yellow-950 text-yellow-300 border border-yellow-700">⭐ Stable Release</span>'
          : `<button onclick="markAsStable('${r.version}')" class="text-xs bg-gray-800 hover:bg-yellow-950/60 hover:text-yellow-300 text-gray-400 border border-gray-700 px-2 py-1 rounded transition" title="Mark this version as official stable release">Set Stable</button>`;

        const reportBtn = r.has_report
          ? `<a href="/reports/${encodeURIComponent(project)}/${encodeURIComponent(r.run_id)}" target="_blank" class="inline-flex items-center gap-1 text-xs bg-blue-600/80 hover:bg-blue-600 text-white px-2.5 py-1 rounded transition shadow"><span>📄</span> <span>Taurus Report</span></a>`
          : '<span class="text-gray-500 text-xs">No report</span>';

        const dateStr = new Date(r.timestamp).toLocaleString();
        const singleUserLat = r.latency_single_user ? `${r.latency_single_user} ms` : `${r.latency_p50} ms`;

        tr.innerHTML = `
          <td class="py-3 px-4 font-medium text-white flex items-center gap-2">
            <span class="font-mono text-cyan-300 font-bold">${r.version}</span>
            ${isCurrentStable ? '<span title="Official Stable">⭐</span>' : ''}
          </td>
          <td class="py-3 px-4 text-gray-400 font-mono text-xs">${r.branch}</td>
          <td class="py-3 px-4 text-gray-400 text-xs">${dateStr}</td>
          <td class="py-3 px-4 font-mono text-emerald-400 font-semibold">${singleUserLat}</td>
          <td class="py-3 px-4 font-mono text-cyan-400 font-bold">${r.latency_p95} ms</td>
          <td class="py-3 px-4 font-mono text-gray-300">${r.latency_avg} ms</td>
          <td class="py-3 px-4 font-mono text-emerald-400">${r.throughput_rps} req/s</td>
          <td class="py-3 px-4">${badge}</td>
          <td class="py-3 px-4 font-mono ${r.error_rate > 0 ? 'text-red-400 font-bold' : 'text-gray-400'}">${r.error_rate}%</td>
          <td class="py-3 px-4 text-right flex items-center justify-end gap-2">
            ${stableButton}
            ${reportBtn}
          </td>
        `;
        tbody.appendChild(tr);
      });
    }

    function renderChart(runs) {
      const ctx = document.getElementById('timelineChart').getContext('2d');
      if (timelineChart) timelineChart.destroy();

      const labels = runs.map(r => r.version);
      const latP95Data = runs.map(r => r.latency_p95);
      const latAvgData = runs.map(r => r.latency_avg);
      const rpsData = runs.map(r => r.throughput_rps);

      timelineChart = new Chart(ctx, {
        type: 'line',
        data: {
          labels: labels,
          datasets: [
            {
              label: 'Latency p95 (ms)',
              data: latP95Data,
              borderColor: '#38bdf8',
              backgroundColor: 'rgba(56, 189, 248, 0.1)',
              yAxisID: 'yLat',
              tension: 0.25,
              fill: true,
            },
            {
              label: 'Avg Latency (ms)',
              data: latAvgData,
              borderColor: '#818cf8',
              borderDash: [5, 5],
              yAxisID: 'yLat',
              tension: 0.25,
            },
            {
              label: 'Throughput (RPS)',
              data: rpsData,
              borderColor: '#34d399',
              yAxisID: 'yRps',
              tension: 0.25,
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { labels: { color: '#94a3b8' } }
          },
          scales: {
            x: {
              ticks: { color: '#94a3b8' },
              grid: { color: 'rgba(255, 255, 255, 0.05)' }
            },
            yLat: {
              type: 'linear',
              position: 'left',
              title: { display: true, text: 'Latency (ms)', color: '#38bdf8' },
              ticks: { color: '#38bdf8' },
              grid: { color: 'rgba(255, 255, 255, 0.05)' }
            },
            yRps: {
              type: 'linear',
              position: 'right',
              title: { display: true, text: 'Throughput (req/s)', color: '#34d399' },
              ticks: { color: '#34d399' },
              grid: { drawOnChartArea: false }
            }
          }
        }
      });
    }

    async function markAsStable(version) {
      if (!currentProject || !version) return;
      try {
        const res = await fetch(`/api/projects/${encodeURIComponent(currentProject)}/stable`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ version: version })
        });
        if (res.ok) {
          await fetchProjectData(currentProject);
        } else {
          alert('Failed to set stable version.');
        }
      } catch (err) {
        alert('Network error: ' + err);
      }
    }

    async function promptNewProject() {
      const name = prompt("Enter new project identifier (e.g. video-tracking, matching-faces):");
      if (!name || !name.trim()) return;
      try {
        const res = await fetch("/api/projects", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ project: name.trim() })
        });
        if (res.ok) {
          const data = await res.json();
          if (currentView === 'overview') {
            await loadCompanyOverview();
          } else {
            await loadProjects(data.project);
          }
        } else {
          const err = await res.json();
          alert("Error: " + (err.detail || "Could not register project"));
        }
      } catch (err) {
        alert("Network error: " + err);
      }
    }

    async function deleteCurrentProject() {
      if (!currentProject) {
        alert("No project selected to delete.");
        return;
      }
      const confirmed = confirm(`Are you sure you want to delete project '${currentProject}' and all its benchmark records?`);
      if (!confirmed) return;
      try {
        const res = await fetch(`/api/projects/${encodeURIComponent(currentProject)}`, {
          method: "DELETE"
        });
        if (res.ok) {
          currentProject = null;
          await loadProjects();
        } else {
          alert("Failed to delete project.");
        }
      } catch (err) {
        alert("Network error: " + err);
      }
    }

    // Initial boot on Company Overview
    loadCompanyOverview();
  </script>
</body>
</html>
"""
    return HTMLResponse(content=html)
