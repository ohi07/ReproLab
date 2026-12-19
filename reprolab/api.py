import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .demo import DEMO, sample
from .reports import compare, figure, table
from .store import Store

Label = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=80, pattern=r"^[^\x00-\x1f]+$"
    ),
]
Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
Unit = Annotated[float, Field(ge=0, le=1)]
Epoch = Annotated[int, Field(gt=0, le=1000000)]
Writer = Annotated[str, Header(alias="X-Run-Writer")]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Plan(Model):
    project: Label
    name: Label
    seed: int = Field(ge=0, le=4294967295)
    epochs: Epoch


class Start(Model):
    fingerprint: Digest
    config: dict
    environment: dict
    resume: bool = False
    recover: bool = False
    checkpoint: str | None = None


class GPU(Model):
    name: str
    utilization: float = Field(ge=0, le=100)
    memory_mb: int = Field(ge=0)
    total_mb: int = Field(gt=0)


class Point(Model):
    epoch: Epoch
    accuracy: Unit | None = None
    f1: Unit | None = None
    loss: float | None = None
    gpu: list[GPU] = Field(default_factory=list)


def now():
    return datetime.now(UTC).isoformat()


def check(cond, msg, status=409):
    if not cond:
        raise HTTPException(status, msg)


def encode(obj):
    try:
        return json.dumps(obj, sort_keys=True, allow_nan=False)
    except ValueError:
        raise HTTPException(422, "Expected finite values")


def create_app():
    app = FastAPI(title="ReproLab", version="0.1.0")
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
    )
    db = Store()

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin and origin != "http://" + request.headers.get("host", ""):
            return Response(status_code=403)
        return await call_next(request)

    def find(q, rid, lock=False, writer=None):
        r = db.run(q, rid, lock)
        check(r, "Run not found", 404)
        if writer is not None:
            check(
                r["status"] == "running" and writer == r["writer"], "Inactive session"
            )
        return r

    def read(project=None, rid=None):
        if project == DEMO or (rid and rid.startswith("demo-")):
            return [r for r in sample() if not rid or r["id"] == rid]
        with db.tx() as q:
            if rid:
                runs = [find(q, rid)]
            else:
                runs = [
                    dict(r)
                    for r in q(
                        "SELECT * FROM runs WHERE project=? ORDER BY seed,name", project
                    )
                ]
            for r in runs:
                r.pop("writer")
                r["config"] = json.loads(r["config"] or "{}")
                r["sessions"] = json.loads(r["sessions"]) if rid else []
                r["history"] = [
                    json.loads(p["payload"])
                    for p in q(
                        "SELECT payload FROM metrics WHERE run_id=? ORDER BY epoch",
                        r["id"],
                    )
                ]
                r["last"] = r["history"][-1] if r["history"] else {}
                r["checkpoints"] = [
                    dict(p)
                    for p in q(
                        "SELECT * FROM checkpoints WHERE run_id=? ORDER BY epoch DESC",
                        r["id"],
                    )
                ]
            return runs

    @app.get("/api/dashboard")
    def dashboard(project: str | None = None):
        with db.tx() as q:
            projects = [
                r["project"]
                for r in q(
                    "SELECT project,MAX(updated) FROM runs GROUP BY project ORDER BY MAX(updated) DESC"
                )
            ]
        projects.append(DEMO)
        selected = project or projects[0]
        runs = read(selected)
        return dict(
            projects=projects,
            project=selected,
            demo=selected == DEMO,
            runs=runs,
            summary=compare(runs),
        )

    @app.get("/api/runs/{rid}")
    def detail(rid: str):
        runs = read(rid=rid)
        check(runs, "Unknown run", 404)
        return runs[0]

    @app.post("/api/runs", status_code=201)
    def plan(plan: Plan):
        check(plan.project != DEMO, "Choose a project name outside the demo", 422)
        rid = uuid4().hex
        try:
            with db.tx(True) as q:
                q(
                    "INSERT INTO budgets VALUES(?,?,?) ON CONFLICT DO NOTHING",
                    plan.project,
                    plan.name,
                    plan.epochs,
                )
                budget = q(
                    "SELECT epochs FROM budgets WHERE project=? AND name=?",
                    plan.project,
                    plan.name,
                ).fetchone()
                check(
                    budget["epochs"] == plan.epochs,
                    "Use the same epoch budget for every seed of this experiment",
                )
                q(
                    "INSERT INTO runs(id,project,name,seed,epochs,status,sessions,updated) VALUES(?,?,?,?,?,'pending','[]',?)",
                    rid,
                    plan.project,
                    plan.name,
                    plan.seed,
                    plan.epochs,
                    now(),
                )
        except db.integrity:
            raise HTTPException(
                409, "This project already has that experiment and seed"
            )
        return {"id": rid}

    @app.post("/api/runs/{rid}/start")
    def start(rid: str, s: Start):
        with db.tx(True) as q:
            r = find(q, rid, True)
            check(
                (r["status"] == "pending" and not s.resume)
                or (
                    s.resume
                    and (
                        r["status"] in ("paused", "failed")
                        or (s.recover and r["status"] == "running")
                    )
                ),
                "Check run status and resume settings",
            )
            cfg = encode(s.config)
            q(
                "INSERT INTO datasets VALUES(?,?) ON CONFLICT DO NOTHING",
                r["project"],
                s.fingerprint,
            )
            expected = q(
                "SELECT fingerprint FROM datasets WHERE project=?", r["project"]
            ).fetchone()
            check(
                expected["fingerprint"] == s.fingerprint,
                "Dataset changed. Use another project.",
            )
            q(
                "INSERT INTO variants VALUES(?,?,?) ON CONFLICT DO NOTHING",
                r["project"],
                r["name"],
                cfg,
            )
            expected = q(
                "SELECT config FROM variants WHERE project=? AND name=?",
                r["project"],
                r["name"],
            ).fetchone()
            check(
                expected["config"] == cfg,
                "Configuration changed. Use a separate experiment.",
            )
            last = q(
                "SELECT id,epoch FROM checkpoints WHERE run_id=? ORDER BY epoch DESC LIMIT 1",
                rid,
            ).fetchone()
            check(
                (last["id"] if last else None) == s.checkpoint,
                "Restore the latest checkpoint first",
            )
            epoch = last["epoch"] if last else 0
            discarded = q(
                "DELETE FROM metrics WHERE run_id=? AND epoch>?", rid, epoch
            ).rowcount
            sessions = json.loads(r["sessions"])
            sessions.append(
                dict(
                    started=now(),
                    environment=s.environment,
                    restored_epoch=epoch,
                    discarded=discarded,
                )
            )
            writer = uuid4().hex
            q(
                "UPDATE runs SET status='running',fingerprint=?,config=?,sessions=?,writer=?,updated=? WHERE id=?",
                s.fingerprint,
                cfg,
                encode(sessions),
                writer,
                now(),
                rid,
            )
        return dict(writer=writer, epoch=epoch)

    @app.post("/api/runs/{rid}/metrics")
    def log(rid: str, p: Point, writer: Writer):
        check(
            any(v is not None for v in (p.loss, p.accuracy, p.f1)), "Log a metric", 422
        )
        with db.tx(True) as q:
            r = find(q, rid, True, writer)
            last = (
                q("SELECT MAX(epoch) AS e FROM metrics WHERE run_id=?", rid).fetchone()[
                    "e"
                ]
                or 0
            )
            check(last < p.epoch <= r["epochs"], "Epoch must advance within budget")
            q("INSERT INTO metrics VALUES(?,?,?)", rid, p.epoch, encode(p.model_dump()))
            q("UPDATE runs SET updated=? WHERE id=?", now(), rid)
        return {"epoch": p.epoch}

    @app.post("/api/runs/{rid}/finish")
    def finish(
        rid: str, status: Literal["paused", "failed", "completed"], writer: Writer
    ):
        with db.tx(True) as q:
            r = find(q, rid, True, writer)
            if status == "completed":
                check(
                    q(
                        "SELECT 1 FROM metrics WHERE run_id=? AND epoch=?",
                        rid,
                        r["epochs"],
                    ).fetchone(),
                    "Log the final epoch first",
                )
            q(
                "UPDATE runs SET status=?,updated=?,writer=NULL WHERE id=?",
                status,
                now(),
                rid,
            )
        return {"status": status}

    @app.put("/api/runs/{rid}/checkpoints/{epoch}")
    async def upload(
        rid: str, epoch: Epoch, request: Request, writer: Writer, sha256: Digest
    ):
        with db.tx() as q:
            find(q, rid, writer=writer)
        cid = uuid4().hex
        path = db.root / cid
        digest = hashlib.sha256()
        try:
            with path.open("xb") as f:
                async for chunk in request.stream():
                    f.write(chunk)
                    digest.update(chunk)
            size = path.stat().st_size
            check(
                size and digest.hexdigest() == sha256,
                "Empty checkpoint or checksum mismatch",
                422,
            )
            with db.tx(True) as q:
                find(q, rid, True, writer)
                check(
                    q(
                        "SELECT MAX(epoch) AS e FROM metrics WHERE run_id=?", rid
                    ).fetchone()["e"]
                    == epoch,
                    "Only the last logged epoch can be saved",
                )
                check(
                    not q(
                        "SELECT id FROM checkpoints WHERE run_id=? AND epoch=?",
                        rid,
                        epoch,
                    ).fetchone(),
                    "Already saved",
                )
                q(
                    "INSERT INTO checkpoints VALUES(?,?,?,?,?,?)",
                    cid,
                    rid,
                    epoch,
                    sha256,
                    size,
                    now(),
                )
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return dict(id=cid, sha256=sha256, bytes=size, epoch=epoch)

    @app.get("/api/checkpoints/{cid}")
    def download(cid: str):
        with db.tx() as q:
            row = q("SELECT * FROM checkpoints WHERE id=?", cid).fetchone()
            check(row and (db.root / cid).is_file(), "Checkpoint unavailable", 404)
            return FileResponse(
                db.root / cid,
                filename=f"{row['run_id']}-{row['epoch']}.pt",
                headers={"X-SHA256": row["sha256"]},
            )

    @app.get("/api/export/{fmt}")
    def export(
        fmt: Literal["tex", "csv", "pdf", "svg", "png"],
        project: str,
        metric: Literal["accuracy", "f1", "loss"] = "accuracy",
        seed: int | None = None,
    ):
        runs = read(project)
        if fmt in ("tex", "csv"):
            data = compare(runs)
            check(data, "No completed runs", 422)
            payload = table(data, fmt, project == DEMO)
        else:
            try:
                payload = figure(
                    [r for r in runs if seed is None or r["seed"] == seed],
                    metric,
                    fmt,
                    project == DEMO,
                )
            except ValueError as e:
                raise HTTPException(422, str(e))
        return Response(
            payload,
            media_type="application/octet-stream",
            headers={
                "Content-Disposition": f'attachment; filename="reprolab-{"demo-" if project == DEMO else ""}{metric if fmt not in ("tex", "csv") else "ablation"}.{fmt}"'
            },
        )

    web = Path(os.getenv("REPROLAB_WEB", "web/dist"))
    if web.is_dir():
        app.mount("/", StaticFiles(directory=web, html=True))
    return app
