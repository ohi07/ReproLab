"""Training-side SDK. No server or PyTorch dependency required for plain metrics."""

import hashlib
import platform
import random
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from importlib.metadata import distributions
from pathlib import Path

import httpx


def fingerprint(dataset):
    """SHA-256 over length-delimited relative paths and file digests."""
    root = Path(dataset)
    if not root.exists():
        raise FileNotFoundError(root)
    files = (
        sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix())
        if root.is_dir()
        else [root]
    )
    h = hashlib.sha256()
    count = 0
    for p in files:
        if p.is_symlink():
            raise ValueError("Provide a dataset without symlinks")
        if p.is_dir():
            continue
        if not p.is_file():
            raise ValueError("Expected regular files")
        key = (
            (p.relative_to(root) if root.is_dir() else Path(p.name)).as_posix().encode()
        )
        h.update(len(key).to_bytes(8, "big"))
        h.update(key)
        with p.open("rb") as f:
            h.update(hashlib.file_digest(f, "sha256").digest())
        count += 1
    if not count:
        raise ValueError("Empty dataset")
    return h.hexdigest()


def command(*args):
    try:
        return subprocess.check_output(
            args, text=True, stderr=subprocess.DEVNULL, timeout=4
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def gpu_sample():
    data = command(
        "nvidia-smi",
        "--query-gpu=name,utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    )
    result = []
    for line in (data or "").splitlines():
        try:
            name, util, used, total = line.rsplit(",", 3)
            result.append(
                dict(
                    name=name,
                    utilization=float(util),
                    memory_mb=int(used),
                    total_mb=int(total),
                )
            )
        except ValueError:
            continue
    return result


def environment():
    status = command("git", "status", "--porcelain")
    meta = dict(
        python=platform.python_version(),
        os=platform.platform(),
        machine=platform.machine(),
        packages={d.name: d.version for d in distributions() if d.name},
        commit=command("git", "rev-parse", "HEAD"),
        dirty=None if status is None else bool(status),
        gpu=gpu_sample(),
    )
    if "torch" in sys.modules:
        import torch

        meta.update(
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            deterministic=torch.are_deterministic_algorithms_enabled(),
        )
    return meta


def seed_all(seed):
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Tracker:
    def __init__(self, url="http://127.0.0.1:8000"):
        self.http = httpx.Client(
            base_url=url.rstrip("/") + "/api/", timeout=180, trust_env=False
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.http.close()

    def request(self, method, path, **kwargs):
        r = self.http.request(method, path, **kwargs)
        if r.is_error:
            raise RuntimeError(f"{r.status_code} {r.text}")
        return r.json()

    def plan(self, project, name, seed, epochs):
        return self.request(
            "POST",
            "runs",
            json=dict(project=project, name=name, seed=seed, epochs=epochs),
        )["id"]

    def info(self, rid):
        return self.request("GET", f"runs/{rid}")

    @contextmanager
    def train(self, rid, dataset, config, *, resume=False, recover=False):
        info = self.info(rid)
        fp = fingerprint(dataset)
        if info["fingerprint"] and (
            info["fingerprint"] != fp or info["config"] != config
        ):
            raise ValueError("Dataset or configuration mismatch")
        seed_all(info["seed"])
        ck = next(iter(info["checkpoints"]), None) if resume else None
        state = self._load(ck) if ck else None
        opened = self.request(
            "POST",
            f"runs/{rid}/start",
            json=dict(
                fingerprint=fp,
                config=config,
                environment=environment(),
                resume=resume,
                recover=recover,
                checkpoint=ck["id"] if ck else None,
            ),
        )
        run = Run(self, rid, opened, info, state)
        try:
            yield run
        except BaseException:
            if not run.closed:
                run.finish("failed")
            raise
        else:
            if not run.closed:
                run.finish("completed" if run.epoch == run.epochs else "paused")

    def _load(self, ck):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "resume.pt"
            with (
                self.http.stream("GET", "checkpoints/" + ck["id"]) as response,
                path.open("wb") as f,
            ):
                response.raise_for_status()
                for chunk in response.iter_bytes():
                    f.write(chunk)
            if digest(path) != ck["sha256"]:
                raise ValueError("Checkpoint checksum mismatch")
            return torch.load(path, map_location="cpu", weights_only=True)


class Run:
    def __init__(self, tracker, rid, opened, info, state):
        self.tracker = tracker
        self.path = f"runs/{rid}/"
        self.headers = {"X-Run-Writer": opened["writer"]}
        self.epochs = info["epochs"]
        self.epoch = opened["epoch"]
        self.seed = info["seed"]
        self.state = state
        self.closed = False

    def log(self, epoch, *, loss=None, accuracy=None, f1=None):
        if self.state is not None:
            raise ValueError("Call restore before continuing")
        self.tracker.request(
            "POST",
            self.path + "metrics",
            headers=self.headers,
            json=dict(
                epoch=epoch, loss=loss, accuracy=accuracy, f1=f1, gpu=gpu_sample()
            ),
        )
        self.epoch = epoch

    def finish(self, status):
        self.tracker.request(
            "POST",
            self.path + "finish",
            headers=self.headers,
            params={"status": status},
        )
        self.closed = True

    def save(self, model, optimizer, **extra):
        import numpy as np
        import torch

        if self.state is not None:
            raise ValueError("Call restore before saving")
        kind, keys, pos, has_gauss, cached = np.random.get_state()
        state = dict(
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            python=random.getstate(),
            numpy=(kind, keys.tolist(), pos, has_gauss, cached),
            torch=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            extra=extra,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.pt"
            torch.save(state, path)
            with path.open("rb") as f:
                return self.tracker.request(
                    "PUT",
                    self.path + f"checkpoints/{self.epoch}",
                    headers=self.headers,
                    params={"sha256": digest(path)},
                    content=f,
                )

    def restore(self, model, optimizer):
        import numpy as np
        import torch

        s = self.state
        if s is None:
            return {}
        model.load_state_dict(s["model"])
        optimizer.load_state_dict(s["optimizer"])
        random.setstate(s["python"])
        kind, keys, *rest = s["numpy"]
        np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), *rest))
        torch.set_rng_state(s["torch"])
        if s["cuda"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(s["cuda"])
        self.state = None
        return s["extra"]
