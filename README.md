# ReproLab

Local experiment tracking for PyTorch research. Plan a seed sweep, follow training, recover a checkpoint and export a paper table from the same run history.

**Python 3.11+ · FastAPI · PostgreSQL or SQLite · React · Plotly · Docker · MIT**

## Start the dashboard

From PowerShell or a terminal with Docker Compose installed, run

```sh
git clone https://github.com/ohi07/ReproLab.git
cd ReproLab
docker compose up --build -d --wait
```

Open [the dashboard](http://127.0.0.1:8000) or [API reference](http://127.0.0.1:8000/docs). The first view is a read-only **synthetic** Hyper-Kvasir snapshot. Its running example is frozen. Real projects appear separately when you plan a run. The dashboard refreshes every five seconds.

PostgreSQL stores runs and metrics. A second named volume stores checkpoint bytes. Stop with `docker compose down` and retain both volumes. Back up both together while training is stopped. The Compose credentials are local development defaults. Only the app port is published, on loopback. This is a single-user service without login or TLS. Keep it on a trusted workstation.

### Without Docker

Use Python 3.11+ and Node 22.12+ from the repository root. The server uses SQLite unless you set `DATABASE_URL` to a PostgreSQL connection string.

```sh
python -m pip install -e ".[server]"
npm --prefix web ci
npm --prefix web run build
python -m uvicorn reprolab.api:create_app --factory --host 127.0.0.1 --port 8000
```

Run training in a second terminal. The default storage directory is `.reprolab/`. Set `REPROLAB_HOME` to move it. Keep this directory outside the dataset.

## Try an interruption and recovery

Install the SDK on the training machine. For an existing environment with PyTorch 2.6+ and NumPy, use `python -m pip install -e .` to keep your installed framework. In a fresh environment use

```sh
python -m pip install -e ".[training]"
python examples/train.py --pause 5
```

Copy the printed run ID, replace `RUN_ID` below, and resume. The [CPU example](examples/train.py) generates a small binary classification dataset and saves every epoch.

```sh
python examples/train.py --id RUN_ID
```

Epoch 6 continues the same run. Inspect the twelve checkpoints in **Checkpoints**, or open a run to compare the two recorded environments. For more seeds, run `python examples/train.py --seed 123` and repeat with another unused seed.

## Plan a study

[examples/plan.py](examples/plan.py) creates 12 pending runs, with 30 epochs and seeds 42, 123 and 2026 for each of Baseline, A1 – MAE, A2 – InfoNCE and A3 – Joint. Edit those choices before running it once. The script reserves IDs. Training runs in your own process. **New run** in the dashboard also returns an ID.

Use one project per dataset and evaluation protocol. Keep pretraining losses in their own projects. For the downstream ablation, use the same labeled split, metric definitions and evaluation policy for all variants. For retail recognition, create a separate project and include the product mapping and split assignments in the fingerprinted input.

### Instrument an existing loop

The functions that build the model, train and evaluate below belong to your application. Accuracy and F1 are fractions in [0, 1]. Log a finite loss alone for pretraining. Define the F1 averaging rule in the config.

```python
from reprolab import Tracker

config = {"lr": 0.0003, "f1_average": "macro", "split": "v1"}
with Tracker() as lab:
    with lab.train(run_id, dataset_dir, config, resume=False) as run:
        model, optimizer = build_model(config)
        extra = run.restore(model, optimizer)
        for epoch in range(run.epoch + 1, run.epochs + 1):
            loss = train_epoch(model, optimizer)
            accuracy, f1 = evaluate(model)
            run.log(epoch, loss=float(loss), accuracy=float(accuracy), f1=float(f1))
            if epoch % 5 == 0 or epoch == run.epochs:
                run.save(model, optimizer)
```

- **Identity.** A project fixes the dataset fingerprint on first start. Each named experiment has one epoch budget and one JSON config across seeds. A project, experiment and seed form a unique run. For a changed protocol use a new project.
- **Fingerprint.** The SDK hashes sorted relative paths and full SHA-256 file digests at each start. Dataset contents stay on the client. For a large dataset, pass a versioned manifest file containing relative paths, split assignments and per-file hashes. Regenerate it when files change. Only the supplied file is checked in manifest mode.
- **Execution.** Entering the training context seeds Python, NumPy and PyTorch. Build the model inside the context. Each session records package versions, OS, Python, Git commit and working tree status when available, plus CUDA and cuDNN metadata. Do not put credentials or patient identifiers in config or artifacts.
- **GPU samples.** The client reads NVIDIA device utilization and memory via `nvidia-smi` at each log call. These are device-wide snapshots. Hosts without that command can still log metrics.
- **Recovery.** An early normal exit pauses a run. Exceptions mark it failed. Use `resume=True` to continue. After a killed process, verify the original trainer has stopped before passing both `resume=True, recover=True`. This invalidates its writer token. Recovery discards metrics after the latest checkpoint and records the discarded count. With no checkpoint it restarts from epoch zero.
- **State.** The SDK verifies SHA-256 on upload and before loading with `weights_only=True`. It restores model, optimizer and Python, NumPy global, PyTorch CPU and CUDA random states. Save additional state with `run.save(model, optimizer, scheduler=scheduler.state_dict())` and apply `extra["scheduler"]` after restore. Handle dedicated generators, samplers, AMP scalers and worker state similarly. Seeding alone cannot guarantee identical results across hardware or nondeterministic kernels. Use only trusted checkpoints.

## Report results

**Comparison** uses the final epoch of completed runs. Each metric shows the arithmetic mean, sample standard deviation and contributing seed count. A single seed has no standard deviation. A missing final value stays missing. For a variant named exactly `Baseline`, the paired table compares each other variant on shared seeds per metric. Accuracy and F1 differences display in percentage points. The CSV stores fractions and the matching seed IDs.

**Export** provides CSV, a LaTeX tabular fragment, vector PDF and SVG figures, and 400 dpi PNG. Plots use the selected seed and metric and may include partial curves. Tables include all completed seeds regardless of the chart filter. Synthetic exports are labeled. Upload the table and figures to a LaTeXuno project and include the table with `\input{reprolab-ablation.tex}`. To trace a method back to ResearchVault, store its paper identifier or DOI in the run config. These are manual handoffs.

## Tests

Use an isolated database for tests. To run the full suite with PyTorch installed, in PowerShell run

```powershell
python -m pip install -e ".[server,training]"
$env:TEST_TORCH = "1"
python -m unittest discover -s tests -v
```

The recovery test compares model weights after an interrupted training run with an uninterrupted run, including rollback of an uncheckpointed epoch. The database defaults to temporary SQLite storage for tests. Set `DATABASE_URL` to exercise PostgreSQL.

## License

[MIT](LICENSE) · Abdur Rahman Ohi
