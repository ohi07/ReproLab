import React, { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import Plotly from "plotly.js-basic-dist-min";
import {
  Layers,
  LayoutDashboard,
  FlaskConical,
  Database,
  BookOpen,
  ChevronDown,
  ChevronRight,
  Activity,
  Download,
  Plus,
  Search,
  X,
  Folder,
  Target,
  ArrowUpRight,
  Menu,
  Terminal,
  Boxes,
  GitCompare,
  FileDown,
  Copy,
  Check,
  ChartSpline,
  Cpu,
} from "lucide-react";
import "@fontsource-variable/inter";
import "./style.css";

const colors = [
  "#77869c",
  "#5473ee",
  "#e8912b",
  "#079983",
  "#a359c3",
  "#da5372",
];
const names = { accuracy: "Accuracy", f1: "F1 score", loss: "Loss" };
const pages = [
  ["Overview", LayoutDashboard],
  ["Experiments", FlaskConical],
  ["Comparison", GitCompare],
  ["Checkpoints", Database],
  ["GPU activity", Cpu],
  ["Integration", Terminal],
];
const pct = (x) => (x == null ? "—" : (x * 100).toFixed(2) + "%");
const val = (x, m) => (x == null ? "—" : m === "loss" ? x.toFixed(4) : pct(x));
const unique = (a) => [...new Set(a)];
const url = (path, params) =>
  "/api/" + path + "?" + new URLSearchParams(params);
const label = (n) => n.replace(" (demo)", "");
function Button({ icon: Icon, children, ...rest }) {
  return (
    <button {...rest}>
      {Icon && <Icon size={16} />} {children}
    </button>
  );
}
function Select({ value, onChange, options, title }) {
  return (
    <label className="select">
      <select
        aria-label={title}
        value={value}
        onChange={(e) => onChange(e.target.value)}
      >
        {options.map(([v, t]) => (
          <option key={v} value={v}>
            {t}
          </option>
        ))}
      </select>
      <ChevronDown size={14} />
    </label>
  );
}
function Empty({ children }) {
  return <div className="empty">{children}</div>;
}
function Status({ status }) {
  return (
    <span className={"badge " + status}>
      <i />
      {status}
    </span>
  );
}
function Dot({ color }) {
  return <i className="dot" style={{ background: color }} />;
}
function CopyId({ id }) {
  const [ok, set] = useState(false);
  return (
    <Button
      title="Copy run ID"
      className="copy"
      onClick={async () => {
        await navigator.clipboard.writeText(id);
        set(true);
        setTimeout(() => set(false), 1600);
      }}
      icon={ok ? Check : Copy}
    >
      {id}
    </Button>
  );
}
function Chart({ runs, metric, color, seed }) {
  const ref = useRef(null);
  const traces = runs
    .filter((r) => r.history.some((p) => p[metric] != null))
    .map((r) => ({
      name:
        r.name.replaceAll("<", "&lt;") + (seed === "" ? " · " + r.seed : ""),
      x: r.history.map((p) => p.epoch),
      y: r.history.map((p) => p[metric]),
      mode: r.history.length > 1 ? "lines" : "markers",
      line: { color: color(r.name), width: 2.35 },
      type: "scatter",
      hovertemplate:
        "%{y:" +
        (metric === "loss" ? ".4f" : ".2%") +
        "}<extra>%{fullData.name}</extra>",
    }));
  const data = JSON.stringify(traces);
  useEffect(() => {
    if (!traces.length) return;
    const el = ref.current;
    Plotly.react(
      el,
      traces,
      {
        margin: { l: 48, r: 18, t: 12, b: 48 },
        font: {
          family: "Inter Variable, sans-serif",
          color: "#68768b",
          size: 11,
        },
        hovermode: "x unified",
        showlegend: false,
        xaxis: {
          title: { text: "Epoch", font: { size: 11 }, standoff: 9 },
          showgrid: false,
          zeroline: false,
          rangemode: "tozero",
          nticks: 8,
          fixedrange: true,
        },
        yaxis: {
          gridcolor: "#e6ebef",
          griddash: "dot",
          zeroline: false,
          tickformat: metric === "loss" ? ".3~f" : ".0%",
          nticks: 6,
          fixedrange: true,
          ticksuffix: "  ",
          automargin: true,
        },
      },
      { displayModeBar: false, responsive: true },
    );
    const observer = new ResizeObserver(() => Plotly.Plots.resize(el));
    observer.observe(el);
    return () => {
      observer.disconnect();
      Plotly.purge(el);
    };
  }, [data, metric]);
  return traces.length ? (
    <>
      <div className="plot" ref={ref} />
      <div className="legend">
        {unique(runs.map((r) => r.name)).map((n) => (
          <span key={n}>
            <Dot color={color(n)} />
            {n}
          </span>
        ))}
      </div>
    </>
  ) : (
    <Empty>No {names[metric].toLowerCase()} logged for this selection.</Empty>
  );
}
function Stats({ runs }) {
  const done = runs.filter((r) => r.status === "completed");
  const best = (m) =>
    done
      .filter((r) => r.last[m] != null)
      .sort((a, b) => b.last[m] - a.last[m])[0];
  const active = runs.filter((r) => r.status === "running").length;
  const cards = [
    [
      Layers,
      "Total runs",
      runs.length,
      unique(runs.map((r) => r.name)).length + " experiments",
    ],
    [Activity, "Running", active, done.length + " completed"],
    [
      Target,
      "Best accuracy",
      pct(best("accuracy")?.last.accuracy),
      best("accuracy")?.name,
    ],
    [ChartSpline, "Best F1 score", pct(best("f1")?.last.f1), best("f1")?.name],
  ];
  return (
    <div className="stats">
      {cards.map(([I, n, v, d], i) => (
        <article className={"stat s" + i} key={n}>
          <div>
            <span>{n}</span>
            <strong>{v}</strong>
            <small>{d || "No final value"}</small>
          </div>
          <b>
            <I size={19} />
          </b>
        </article>
      ))}
    </div>
  );
}
function Summary({ summary, color, go, metric }) {
  const rows = summary
    .filter((r) => r[metric].n)
    .sort(
      (a, b) =>
        (b[metric].mean - a[metric].mean) * (metric === "loss" ? -1 : 1),
    );
  const max =
    metric === "loss"
      ? Math.max(...rows.map((r) => Math.abs(r[metric].mean)), 0.00001)
      : 1;
  return (
    <article className="summary">
      <header>
        <h2>Seed comparison</h2>
        <Button
          title="Full comparison"
          icon={ArrowUpRight}
          className="icon"
          onClick={() => go(2)}
        />
      </header>
      <p>Mean {names[metric].toLowerCase()} · completed runs</p>
      <div className="bars">
        {rows.slice(0, 5).map((r) => (
          <div key={r.name}>
            <div className="row">
              <strong>{r.name}</strong>
              <small>n = {r[metric].n}</small>
              <b>{val(r[metric].mean, metric)}</b>
            </div>
            <div className="track">
              <div
                style={{
                  background: color(r.name),
                  width: (100 * Math.abs(r[metric].mean)) / max + "%",
                }}
              />
            </div>
          </div>
        ))}
        {!rows.length && <Empty>No completed runs with this metric.</Empty>}
      </div>
      <Button className="link" onClick={() => go(2)}>
        View ablation table <ChevronRight size={15} />
      </Button>
    </article>
  );
}
function Experiments({ runs, open, color, compact, go }) {
  const [search, query] = useState(""),
    [status, filter] = useState(""),
    [seed, setSeed] = useState("");
  const filtered = runs.filter(
    (r) =>
      (!status || r.status === status) &&
      (!seed || String(r.seed) === seed) &&
      [r.name, r.id].some((s) =>
        s.toLowerCase().includes(search.toLowerCase()),
      ),
  );
  return (
    <article className="experiments">
      <header>
        <h2>
          Experiment runs <em>{filtered.length}</em>
        </h2>
        <div className="actions">
          <label className="search">
            <Search size={15} />
            <input
              aria-label="Search runs"
              placeholder="Search runs"
              value={search}
              onChange={(e) => query(e.target.value)}
            />
          </label>
          <Select
            title="Status"
            value={status}
            onChange={filter}
            options={[
              ["", "All statuses"],
              ...unique(runs.map((r) => r.status)).map((s) => [
                s,
                s[0].toUpperCase() + s.slice(1),
              ]),
            ]}
          />
          <Select
            title="Filter seed"
            value={seed}
            onChange={setSeed}
            options={[
              ["", "All seeds"],
              ...unique(runs.map((r) => r.seed)).map((s) => [s, s]),
            ]}
          />
        </div>
      </header>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              {[
                "Experiment",
                "Seed",
                "Status",
                "Progress",
                "Accuracy",
                "F1 score",
                "Loss",
                "",
              ].map((n) => (
                <th key={n}>{n}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {filtered.slice(0, compact ? 5 : undefined).map((r) => (
              <tr
                role="button"
                tabIndex={0}
                key={r.id}
                onKeyDown={(e) => e.key === "Enter" && open(r)}
                onClick={() => open(r)}
              >
                <td>
                  <Dot color={color(r.name)} />
                  <strong>{r.name}</strong>
                </td>
                <td>{r.seed}</td>
                <td>
                  <Status status={r.status} />
                </td>
                <td>
                  <div className="progress">
                    <div className="track">
                      <div
                        style={{
                          width: (100 * (r.last.epoch || 0)) / r.epochs + "%",
                        }}
                      />
                    </div>
                    {r.last.epoch || 0}/{r.epochs}
                  </div>
                </td>
                {Object.keys(names).map((m) => (
                  <td key={m}>{val(r.last[m], m)}</td>
                ))}
                <td>
                  <ChevronRight size={16} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {!filtered.length && <Empty>No matching runs.</Empty>}
      {compact && filtered.length > 5 && (
        <Button className="link" onClick={() => go(1)}>
          View all runs <ChevronRight size={15} />
        </Button>
      )}
    </article>
  );
}
function Comparison({ summary, color }) {
  const paired = summary.filter((r) => r.paired?.accuracy);

  return (
    <article>
      <header>
        <h2>Ablation table</h2>
      </header>
      <p>
        Final epoch mean ± sample standard deviation (n). Only completed runs
        contribute. Missing values are excluded per metric.
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              {["Experiment", "Completed seeds", "Accuracy", "F1", "Loss"].map(
                (n) => (
                  <th key={n}>{n}</th>
                ),
              )}
            </tr>
          </thead>
          <tbody>
            {summary.map((row) => (
              <tr key={row.name}>
                <td>
                  <Dot color={color(row.name)} />
                  {row.name}
                </td>
                <td>{row.seeds.join(", ")}</td>
                {Object.keys(names).map((m) => {
                  const s = row[m];
                  return (
                    <td key={m}>
                      {s.n
                        ? s.mean.toFixed(4) +
                          (s.sd == null ? "" : " ± " + s.sd.toFixed(4)) +
                          " (" +
                          s.n +
                          ")"
                        : "—"}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {!summary.length && <Empty>Finish a run to populate the table.</Empty>}
      {paired.length > 0 && (
        <>
          <header>
            <h2>Paired differences from Baseline</h2>
          </header>
          <p>
            Mean of experiment minus Baseline on matching seeds. Hover over a
            value to see the seeds. Accuracy and F1 are in percentage points.
          </p>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  {["Experiment", "Δ Accuracy", "Δ F1", "Δ Loss"].map((h) => (
                    <th key={h}>{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {paired.map((r) => (
                  <tr key={r.name}>
                    <td>{r.name}</td>
                    {Object.keys(names).map((m) => {
                      const { delta, seeds } = r.paired[m];
                      return (
                        <td key={m} title={seeds.join(", ")}>
                          {delta == null
                            ? "—"
                            : (delta > 0 ? "+" : "") +
                              (m === "loss"
                                ? delta.toFixed(4)
                                : (100 * delta).toFixed(2) + " pp") +
                              " (n = " +
                              seeds.length +
                              ")"}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </article>
  );
}
function Files({ runs }) {
  const files = runs.flatMap((r) =>
    r.checkpoints.map((c) => ({ ...c, name: r.name, seed: r.seed })),
  );
  return (
    <article>
      <header>
        <h2>Model checkpoints</h2>
      </header>
      {!files.length ? (
        <Empty>
          No saved checkpoints. Use run.save(model, optimizer) after logging an
          epoch.
        </Empty>
      ) : (
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {["Experiment", "Seed", "Epoch", "Size", "SHA-256", ""].map(
                  (n) => (
                    <th key={n}>{n}</th>
                  ),
                )}
              </tr>
            </thead>
            <tbody>
              {files.map((c) => (
                <tr key={c.id}>
                  <td>{c.name}</td>
                  <td>{c.seed}</td>
                  <td>{c.epoch}</td>
                  <td>{(c.bytes / 1048576).toFixed(2)} MB</td>
                  <td>
                    <code title={c.sha256}>{c.sha256.slice(0, 14)}…</code>
                  </td>
                  <td>
                    <a download href={"/api/checkpoints/" + c.id}>
                      <Download size={16} /> Download
                    </a>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </article>
  );
}
function GPU({ runs }) {
  const data = runs.flatMap((r) =>
    r.history
      .slice()
      .reverse()
      .flatMap((p) =>
        p.gpu.map((g, i) => ({
          ...g,
          epoch: p.epoch,
          run: r.name,
          seed: r.seed,
          index: i,
        })),
      ),
  );
  return (
    <article>
      <header>
        <h2>NVIDIA utilization</h2>
      </header>
      <p>
        Device-wide samples recorded by the training host at each logged epoch.
      </p>
      {!data.length ? (
        <Empty>No GPU samples recorded for this project.</Empty>
      ) : (
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {["Experiment", "Seed", "Epoch", "Device", "GPU", "Memory"].map(
                  (n) => (
                    <th key={n}>{n}</th>
                  ),
                )}
              </tr>
            </thead>
            <tbody>
              {data.map((g, i) => (
                <tr key={i}>
                  <td>{g.run}</td>
                  <td>{g.seed}</td>
                  <td>{g.epoch}</td>
                  <td>
                    {g.index} · {g.name}
                  </td>
                  <td>{g.utilization}%</td>
                  <td>
                    {g.memory_mb} / {g.total_mb} MiB
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </article>
  );
}
function Integration() {
  return (
    <article className="guide">
      <h2>Track a PyTorch experiment</h2>
      <p>
        Install the local client in your training environment. Run the example
        from the repository root with the server running.
      </p>
      <pre>
        python -m pip install -e ".[training]"{"\n"}python examples/train.py
        --pause 5{"\n"}python examples/train.py --id RUN_ID
      </pre>
      <p>
        For your own training loop, create a run and copy its ID. Pass a dataset
        directory or a content manifest. Construct the model inside the training
        context.
      </p>
      <pre>
        {
          "from reprolab import Tracker\n\nwith Tracker() as lab:\n    with lab.train(run_id, dataset, config) as run:\n        model, optimizer = build_model()\n        run.restore(model, optimizer)\n        for epoch in range(run.epoch + 1, run.epochs + 1):\n            loss, accuracy, f1 = train_and_evaluate()\n            run.log(epoch, loss=loss, accuracy=accuracy, f1=f1)\n            run.save(model, optimizer)"
        }
      </pre>
      <p>
        Use resume=True for paused or failed runs. Recovery rolls metrics back
        to the last checkpoint, or epoch zero if none exists.
      </p>
      <a href="/docs" target="_blank" rel="noreferrer">
        <BookOpen size={16} /> API reference
      </a>
    </article>
  );
}
function Modal({ close, title, children }) {
  const ref = useRef();
  useEffect(() => {
    ref.current.showModal();
  }, []);
  return (
    <dialog
      ref={ref}
      onCancel={close}
      onClick={(e) => {
        if (e.target === ref.current) close();
      }}
    >
      <section>
        <header>
          <h2>{title}</h2>
          <Button className="icon" title="Close" icon={X} onClick={close} />
        </header>
        {children}
      </section>
    </dialog>
  );
}
function Create({ project, created }) {
  const [error, set] = useState(""),
    [busy, wait] = useState(false);
  async function submit(e) {
    e.preventDefault();
    const params = Object.fromEntries(new FormData(e.target));
    wait(true);
    try {
      const r = await fetch("/api/runs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(params),
      });
      const body = await r.json();
      if (!r.ok)
        throw Error(
          typeof body.detail === "string"
            ? body.detail
            : "Check the name, seed and epoch limit.",
        );
      created(params.project.trim(), body.id);
    } catch (err) {
      set(err.message);
    } finally {
      wait(false);
    }
  }
  return (
    <form onSubmit={submit}>
      <p>Create a pending run, then use its ID in your training script.</p>
      <label>
        Project
        <input required name="project" maxLength={80} defaultValue={project} />
      </label>
      <label>
        Experiment
        <input required name="name" placeholder="Baseline" maxLength={80} />
      </label>
      <div className="row">
        <label>
          Seed
          <input
            name="seed"
            type="number"
            min="0"
            max="4294967295"
            required
            defaultValue={42}
          />
        </label>
        <label>
          Epochs
          <input
            required
            name="epochs"
            type="number"
            min="1"
            max="1000000"
            defaultValue={30}
          />
        </label>
      </div>
      {error && <p className="error">{error}</p>}
      <Button disabled={busy} className="primary" icon={Plus}>
        Create run
      </Button>
    </form>
  );
}
function Detail({ id }) {
  const [run, update] = useState(null);
  useEffect(() => {
    let valid = true;
    fetch("/api/runs/" + id)
      .then((r) => r.json())
      .then((r) => valid && update(r))
      .catch(() => valid && update({ error: true }));
    return () => {
      valid = false;
    };
  }, [id]);
  if (!run || !run.last)
    return <Empty>{run ? "Unable to read run" : "Loading…"}</Empty>;
  return (
    <div className="detail">
      <h3>
        {run.name} · Seed {run.seed}
      </h3>
      <Status status={run.status} /> &nbsp; Epoch {run.last.epoch || 0} of{" "}
      {run.epochs}
      {run.updated ? (
        <>
          <h4>Run ID</h4>
          <CopyId id={id} />
          <p>Updated {new Date(run.updated).toLocaleString()}</p>
        </>
      ) : (
        <p>Synthetic snapshot for demonstration only.</p>
      )}
      {run.status === "pending" && (
        <p>
          Pass this ID to lab.train() in your Python script. See Integration for
          an example.
        </p>
      )}
      {run.fingerprint && (
        <>
          <h4>Dataset SHA-256</h4>
          <code>{run.fingerprint}</code>
        </>
      )}
      <h4>Configuration</h4>
      <pre>{JSON.stringify(run.config, null, 2)}</pre>
      {run.sessions.map((s, i) => (
        <details key={i}>
          <summary>
            Environment · session {i + 1} · from epoch {s.restored_epoch}
          </summary>
          <pre>{JSON.stringify(s, null, 2)}</pre>
        </details>
      ))}
      {run.checkpoints.length > 0 && <Files runs={[run]} />}
      {run.history.length > 0 && (
        <details>
          <summary>Epoch history</summary>
          <pre>{JSON.stringify(run.history, null, 2)}</pre>
        </details>
      )}
    </div>
  );
}
function App() {
  const [page, nav] = useState(0),
    [data, set] = useState(null),
    [project, switchTo] = useState(""),
    [metric, choose] = useState("accuracy"),
    [seed, select] = useState(null),
    [modal, show] = useState(null),
    [online, status] = useState(true),
    [menu, toggle] = useState(false),
    [rev, refresh] = useState(0);
  useEffect(() => {
    let valid = true,
      timer;
    async function load() {
      try {
        const res = await fetch(url("dashboard", project ? { project } : {}));
        if (!res.ok) throw Error();
        const body = await res.json();
        if (valid) {
          set(body);
          status(true);
          if (!project) switchTo(body.project);
        }
      } catch {
        if (valid) status(false);
      }
      if (valid) timer = setTimeout(load, 5000);
    }
    load();
    return () => {
      valid = false;
      clearTimeout(timer);
    };
  }, [project, rev]);
  if (!data)
    return (
      <Empty>
        {online ? "Opening ReproLab…" : "Cannot reach the server. Retrying…"}
      </Empty>
    );
  function go(i) {
    nav(i);
    toggle(false);
    window.scrollTo(0, 0);
  }
  function change(p) {
    switchTo(p);
    select(null);
    go(0);
  }
  const { runs, summary, demo } = data;
  const seeds = unique(runs.map((r) => r.seed)),
    selected = seed ?? String(seeds[0] ?? "");
  const experiments = unique(runs.map((r) => r.name));
  const color = (n) => colors[experiments.indexOf(n) % colors.length];
  const subset = runs.filter((r) => !selected || String(r.seed) === selected);
  const options = seeds.map((s) => [s, "Seed " + s]);
  const available = subset.some((r) =>
    r.history.some((p) => p[metric] != null),
  );
  const close = () => show(null);
  const exp = (fmt, table = false) =>
    url("export/" + fmt, {
      project: data.project,
      ...(table ? {} : { metric, ...(selected ? { seed: selected } : {}) }),
    });
  return (
    <>
      {menu && <div className="overlay" onClick={() => toggle(false)} />}
      <aside className={menu ? "visible" : ""}>
        <div className="brand">
          <span>
            <Layers size={25} strokeWidth={2.4} />
          </span>
          ReproLab
        </div>
        <small>Workspace</small>
        {pages.map(([n, I], i) => (
          <React.Fragment key={n}>
            {i === 5 && <small>Resources</small>}
            <Button
              icon={I}
              className={page === i ? "active" : ""}
              onClick={() => go(i)}
            >
              {n}
            </Button>
          </React.Fragment>
        ))}
        <div className="bottom">
          <a href="/docs" target="_blank" rel="noreferrer">
            <BookOpen size={16} /> API reference <ArrowUpRight size={15} />
          </a>
          <div className="version">
            <Boxes size={18} /> ReproLab <span>v0.1.0</span>
          </div>
        </div>
      </aside>
      <main>
        <div className="top">
          <Button
            className="icon mobile"
            icon={Menu}
            title="Menu"
            onClick={() => toggle(true)}
          />
          <Folder size={17} />
          <span className="crumb">Projects</span>
          <ChevronRight className="crumb" size={14} />
          <Select
            title="Project"
            value={data.project}
            options={data.projects.map((p) => [p, label(p)])}
            onChange={change}
          />
          {demo && <span className="demo">Synthetic demo</span>}
          <span className={"connection " + (!online ? "offline" : "")}>
            <i />
            {online ? "Connected" : "Reconnecting"}
          </span>
        </div>
        <div className="wrap">
          <div className="heading">
            <h1>{pages[page][0]}</h1>
            <div className="actions">
              <Button icon={Download} onClick={() => show("export")}>
                Export
              </Button>
              <Button
                icon={Plus}
                className="primary"
                onClick={() => show("create")}
              >
                New run
              </Button>
            </div>
          </div>
          {page === 0 && <Stats runs={runs} />}
          {(page === 0 || page === 2) && (
            <div className="charts">
              <article className="chart">
                <header>
                  <h2>Training curves</h2>
                  <div className="actions">
                    <Select
                      value={metric}
                      onChange={choose}
                      title="Metric"
                      options={Object.entries(names)}
                    />
                    <Select
                      title="Chart seed"
                      value={selected}
                      onChange={select}
                      options={[...options, ["", "All seeds"]]}
                    />
                  </div>
                </header>
                <Chart
                  runs={subset}
                  color={color}
                  metric={metric}
                  seed={selected}
                />
              </article>
              <Summary
                summary={summary}
                color={color}
                go={(i) => {
                  go(i);
                  setTimeout(
                    () =>
                      window.scrollTo({
                        top: document.body.scrollHeight,
                        behavior: "smooth",
                      }),
                    30,
                  );
                }}
                metric={metric}
              />
            </div>
          )}
          {(page === 0 || page === 1) && (
            <Experiments
              key={data.project + page}
              runs={runs}
              compact={page === 0}
              go={go}
              open={(r) => show(r.id)}
              color={color}
            />
          )}
          {page === 2 && <Comparison color={color} summary={summary} />}
          {page === 3 && <Files runs={runs} />}
          {page === 4 && <GPU runs={runs} />}
          {page === 5 && <Integration />}
        </div>
      </main>
      {modal && (
        <Modal
          close={close}
          title={
            modal === "create"
              ? "New run"
              : modal === "export"
                ? "Export results"
                : "Run details"
          }
        >
          {modal === "create" ? (
            <Create
              project={demo ? "Hyper-Kvasir" : data.project}
              created={(p, id) => {
                change(p);
                refresh((x) => x + 1);
                show(id);
              }}
            />
          ) : modal === "export" ? (
            <div className="exports">
              <p>
                {data.project}
                {demo ? " · Synthetic values only" : ""}
              </p>
              <h4>Ablation table · all completed seeds</h4>
              {summary.length ? (
                <div className="row">
                  {["tex", "csv"].map((f) => (
                    <a key={f} download href={exp(f, true)}>
                      <FileDown size={16} />
                      {f === "tex" ? "LaTeX" : "CSV"}
                    </a>
                  ))}
                </div>
              ) : (
                <p>No completed runs.</p>
              )}
              <h4>Training curves</h4>
              <div className="row">
                <Select
                  title="Figure metric"
                  options={Object.entries(names)}
                  value={metric}
                  onChange={choose}
                />
                <Select
                  title="Figure seed"
                  options={[...options, ["", "All seeds"]]}
                  value={selected}
                  onChange={select}
                />
              </div>
              {available ? (
                <div className="row">
                  {["pdf", "svg", "png"].map((f) => (
                    <a key={f} download href={exp(f)}>
                      <Download size={15} />
                      {f.toUpperCase()}
                    </a>
                  ))}
                </div>
              ) : (
                <p>No measurements for this selection.</p>
              )}
            </div>
          ) : (
            <Detail id={modal} />
          )}
        </Modal>
      )}
    </>
  );
}
createRoot(document.getElementById("root")).render(<App />);
