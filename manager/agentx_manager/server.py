"""Manager web server: REST + SSE logs + static GUI.

Security model: this process drives the Docker socket (root-equivalent), so
- it binds 127.0.0.1 by default; non-loopback requires AGENTX_MANAGER_BIND,
- every /api request needs the bearer token (AGENTX_MANAGER_TOKEN env, or
  auto-generated on first start into <root>/.manager-token, mode 0600),
- it must never be published through the gateway/tunnel; the shipped nginx
  template has no route to it.

Long operations (up can wait out a first boot) run as background jobs; the
GUI polls /api/clusters and /api/jobs/{id}.
"""

from __future__ import annotations

import json
import os
import secrets
import threading
import time
import urllib.request
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from collections.abc import Callable

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, health, lifecycle, registry, scaffold
from .compose import SubprocessRunner
from .overlays import compose_argv
from .spec import VALID_KINDS, VALID_TUNNELS

TOKEN_FILE = ".manager-token"  # noqa: S105 — filename, not a credential
UI_DIST = Path(__file__).parent.parent / "ui" / "dist"  # the built page


def _load_or_create_token(root: Path) -> str:
    env_token = os.environ.get("AGENTX_MANAGER_TOKEN")
    if env_token:
        return env_token
    path = root / TOKEN_FILE
    token = path.read_text().strip() if path.is_file() else ""
    if not token:  # no file yet, or a blank one: an empty token would let everybody in
        token = secrets.token_urlsafe(32)
        path.touch()
        path.chmod(0o600)  # before the token is in it
        path.write_text(token + "\n")
    return token


def _page_file(build: Path, path: str) -> Path:
    """The file of the built page at this path, else the page itself. No token is asked for
    here, so nothing outside the build is served, whatever a path or a link says."""
    try:
        file = (build / path).resolve()
        if file.is_relative_to(build) and file.is_file():
            return file
    except (OSError, ValueError):  # a name that no file can have
        pass
    return build / "index.html"


def _cluster_url(env: dict[str, str]) -> str:
    """Best-effort reachable URL: public gateway host if set, else local direct port."""
    host = env.get("AGENTX_PUBLIC_HOST", "").strip()
    if host:
        return f"https://{host}"
    return f"http://localhost:{env.get('API_PORT', '12319').strip() or '12319'}"


def read_repo_version(root: Path) -> str | None:
    """`api.version` from the checkout's versions.yaml, or None (bundle roots).

    Tiny line-parser on purpose — the manager has no yaml dependency and this
    file's shape is owned by the same repo (top-level `api:` block, first
    `version:` line inside it).
    """
    path = root / "versions.yaml"
    if not path.is_file():
        return None
    in_api = False
    try:
        text = path.read_text()
    except OSError:
        return None
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if not line[0].isspace():
            in_api = line.strip() == "api:"
            continue
        if in_api and line.strip().startswith("version:"):
            value = line.strip().removeprefix("version:").strip().strip("\"'")
            return value or None
    return None


def _fetch_api_version(port: int, timeout: float = 0.8) -> str:
    """Version of a running cluster API via its auth-exempt /api/version.

    Loopback-only by construction (the manager runs on the cluster's host).
    Any failure — down, still booting, non-JSON — reads as "" (unknown).
    """
    try:
        with urllib.request.urlopen(  # noqa: S310 — fixed http://127.0.0.1 URL
            f"http://127.0.0.1:{port}/api/version", timeout=timeout
        ) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:  # noqa: BLE001 — best-effort probe; absence is a valid answer
        return ""
    version = data.get("version", "") if isinstance(data, dict) else ""
    return version if isinstance(version, str) else ""


def _cluster_ports(env: dict[str, str]) -> dict[str, int]:
    def _port(key: str, default: str) -> int:
        try:
            return int(env.get(key, default).strip() or default)
        except ValueError:
            return int(default)

    return {
        "api": _port("API_PORT", "12319"),
        "postgres": _port("POSTGRES_PORT", "5432"),
        "redis": _port("REDIS_PORT", "6379"),
    }


@dataclass
class Job:
    id: str
    cluster: str
    action: str
    status: str = "running"  # running | done | failed
    detail: str = ""


@dataclass
class Jobs:
    lock: threading.Lock = field(default_factory=threading.Lock)
    by_id: dict[str, Job] = field(default_factory=dict)
    active: dict[str, str] = field(default_factory=dict)  # cluster → job id

    def start(self, cluster: str, action: str, work: Callable[[], lifecycle.LifecycleResult]) -> Job:
        with self.lock:
            active_id = self.active.get(cluster)
            if active_id and self.by_id[active_id].status == "running":
                raise HTTPException(409, f"{cluster} already has a running job ({self.by_id[active_id].action})")
            job = Job(id=uuid.uuid4().hex[:12], cluster=cluster, action=action)
            self.by_id[job.id] = job
            self.active[cluster] = job.id

        def runner() -> None:
            try:
                result = work()
                job.status = "done" if result.ok else "failed"
                job.detail = result.detail
            except Exception as exc:  # noqa: BLE001 — job boundary; surfaced to the client
                job.status = "failed"
                job.detail = str(exc)

        threading.Thread(target=runner, daemon=True, name=f"job-{job.id}").start()
        return job


def create_app(root: Path) -> FastAPI:
    root = root.resolve()
    token = _load_or_create_token(root)
    runner = SubprocessRunner()
    jobs = Jobs()
    net_rates = health.NetRateTracker()  # rates need successive samples → per-process state

    # Without FastAPI's own pages: they ask for no token and load scripts from elsewhere.
    app = FastAPI(title="AgentX Manager", version=__version__, openapi_url=None)

    def require_token(request: Request) -> None:
        supplied = request.headers.get("X-Manager-Token", "")
        auth = request.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            supplied = supplied or auth.removeprefix("Bearer ")
        if not secrets.compare_digest(supplied.encode("latin-1"), token.encode()):
            raise HTTPException(401, "manager token required")

    guarded = Depends(require_token)

    def get_cluster(name: str) -> registry.Cluster:
        try:
            return registry.get(root, name)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    # Running-API version probe cache: cluster → (monotonic ts, version).
    # Successes only — a just-booted API should surface within one poll, not
    # after a stale-failure TTL.
    api_version_cache: dict[str, tuple[float, str]] = {}
    api_version_ttl = 60.0

    def cluster_api_version(name: str, api_port: int, phase: str) -> str:
        if phase == "down":
            return ""
        now = time.monotonic()
        cached = api_version_cache.get(name)
        if cached and now - cached[0] < api_version_ttl:
            return cached[1]
        version = _fetch_api_version(api_port)
        if version:
            api_version_cache[name] = (now, version)
        return version

    @app.get("/api/meta", dependencies=[guarded])
    def meta() -> dict[str, Any]:
        return {
            "version": __version__,
            "root": str(root),
            "mode": registry.detect_mode(root),
            "repo_version": read_repo_version(root),
        }

    @app.get("/api/clusters", dependencies=[guarded])
    def clusters() -> list[dict[str, Any]]:
        out = []
        for cluster in registry.discover(root):
            cluster_status = health.status(cluster, runner)
            env = cluster.env
            ports = _cluster_ports(env)
            out.append({
                "name": cluster.name,
                "spec": cluster.spec.to_dict(),
                "phase": cluster_status.phase,
                "services": [asdict(s) for s in cluster_status.services],
                "dir": str(cluster.cluster_dir),
                "url": _cluster_url(env),
                "ports": ports,
                "api_version": cluster_api_version(
                    cluster.name, ports["api"], cluster_status.phase
                ),
            })
        return out

    @app.get("/api/clusters/{name}/usage", dependencies=[guarded])
    def usage(name: str) -> dict[str, Any]:
        return asdict(health.usage(get_cluster(name), runner, rates=net_rates))

    @app.get("/api/clusters/{name}/connection", dependencies=[guarded])
    def connection(name: str, response: Response) -> dict[str, Any]:
        """Everything the GUI needs to build a client connection link.

        Deliberately includes the env-stored gateway token: every caller holds
        the manager bearer token, which already implies Docker-socket control
        of this host, so .env readback grants nothing new. The token stays out
        of the clusters listing and out of logs; no-store keeps it out of any
        HTTP cache.
        """
        cluster = get_cluster(name)
        env = cluster.env
        response.headers["Cache-Control"] = "no-store"
        auth_raw = env.get("AGENTX_AUTH_ENABLED", "true").strip().lower()
        return {
            "name": cluster.name,
            "url": _cluster_url(env),
            "public_host": env.get("AGENTX_PUBLIC_HOST", "").strip(),
            "api_port": _cluster_ports(env)["api"],
            "gateway_enabled": cluster.spec.gateway,
            "tunnel": cluster.spec.tunnel,
            "gateway_token": env.get("AGENTX_GATEWAY_TOKEN", "").strip(),
            "cors_origins": [
                origin.strip()
                for origin in env.get("CORS_ALLOWED_ORIGINS", "").split(",")
                if origin.strip()
            ],
            "auth_enabled": auth_raw not in ("false", "0", "no", "off"),
        }

    @app.post("/api/clusters", dependencies=[guarded])
    def create(payload: dict[str, Any]) -> dict[str, Any]:
        name = str(payload.get("name", "")).strip()
        if not name or not name.replace("-", "").replace("_", "").isalnum():
            raise HTTPException(422, "name must be alphanumeric (dashes/underscores ok)")
        kind = payload.get("kind", "source")
        tunnel = payload.get("tunnel", "none")
        if kind not in VALID_KINDS or tunnel not in VALID_TUNNELS:
            raise HTTPException(422, f"kind ∈ {VALID_KINDS}, tunnel ∈ {VALID_TUNNELS}")
        try:
            result = scaffold.new_cluster(
                root, name, kind=kind,
                gateway=bool(payload.get("gateway")), tunnel=tunnel,
                gpu=bool(payload.get("gpu")),
            )
        except (FileExistsError, FileNotFoundError) as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"dir": str(result.cluster_dir), "generated": result.generated, "notes": result.notes}

    @app.post("/api/clusters/{name}/gateway", dependencies=[guarded])
    def enable_gateway(name: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        tunnel = (payload or {}).get("tunnel", "none")
        if tunnel not in VALID_TUNNELS:
            raise HTTPException(422, f"tunnel ∈ {VALID_TUNNELS}")
        result = scaffold.enable_gateway(get_cluster(name), tunnel=tunnel)
        return {"generated": result.generated, "notes": result.notes}

    @app.post("/api/clusters/{name}/{action}", dependencies=[guarded])
    def act(name: str, action: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        cluster = get_cluster(name)
        payload = payload or {}
        if action in ("up", "down", "restart", "rebuild", "adopt"):
            func = getattr(lifecycle, action)
            job = jobs.start(name, action, lambda: func(cluster, runner))
        elif action == "destroy":
            if payload.get("confirm") != name:
                raise HTTPException(422, f"destroy requires confirm={name!r}")
            keep = bool(payload.get("keep_data"))
            job = jobs.start(name, action,
                             lambda: lifecycle.destroy(cluster, runner, remove_data=not keep))
        else:
            raise HTTPException(404, f"unknown action {action!r}")
        return {"job": job.id}

    @app.get("/api/jobs/{job_id}", dependencies=[guarded])
    def job_status(job_id: str) -> dict[str, Any]:
        job = jobs.by_id.get(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        return {"id": job.id, "cluster": job.cluster, "action": job.action,
                "status": job.status, "detail": job.detail}

    @app.get("/api/clusters/{name}/logs", dependencies=[guarded])
    def logs(name: str, service: str = "", tail: int = 200) -> StreamingResponse:
        cluster = get_cluster(name)
        argv = compose_argv(
            cluster.spec, cluster.root, cluster.env_file,
            ["logs", "-f", "--tail", str(tail)] + ([service] if service else []),
        )
        proc = runner.stream(argv, cwd=cluster.root)

        def stream():
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    yield f"data: {json.dumps(line.rstrip())}\n\n"
            finally:
                proc.terminate()

        return StreamingResponse(stream(), media_type="text/event-stream")

    ui_dist = UI_DIST.resolve()
    if ui_dist.is_dir():
        app.mount("/assets", StaticFiles(directory=ui_dist / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str) -> FileResponse:
            return FileResponse(_page_file(ui_dist, path))

    return app


def serve(root: Path, host: str = "127.0.0.1", port: int = 12320) -> None:
    import uvicorn

    if host not in ("127.0.0.1", "::1", "localhost") and not os.environ.get("AGENTX_MANAGER_BIND"):
        raise SystemExit(
            "refusing non-loopback bind without explicit AGENTX_MANAGER_BIND — "
            "the manager drives the Docker socket; expose it deliberately or not at all"
        )
    token_path = root / TOKEN_FILE
    print(f"AgentX Manager {__version__} — root {root}")
    if not os.environ.get("AGENTX_MANAGER_TOKEN"):
        _load_or_create_token(root)
        print(f"token: {token_path} (send as Authorization: Bearer …)")
    print(f"GUI: http://{host}:{port}/")
    uvicorn.run(create_app(root), host=host, port=port, log_level="warning")
