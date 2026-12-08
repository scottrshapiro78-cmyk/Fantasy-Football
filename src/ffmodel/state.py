"""Shared run state, so a new session reuses saved work instead of redoing it (Scott, Dec 6 2026).

Files (in the project folder, which every thread and scheduled run can read without cloning the repo):
  /mnt/project-files/ff-model/STATE.md          read-first index. Hand-written header + an AUTO block this module rewrites.
  /mnt/project-files/ff-model/run_log.csv       one row per finished run (builds, source pulls, pastes filed, studies).
  /mnt/project-files/ff-model/inputs/uploads_index.csv  which upload became which saved file.
If the project folder is not mounted, the log goes to data/tracking/run_log.csv and STATE.md is not rewritten.

Reuse rule: a run whose inputs fingerprint matches the last successful run of the same task, and whose outputs still
exist, is skipped (weekly_refresh.py does this; --force overrides).
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import os
import re
import subprocess
from pathlib import Path
from zoneinfo import ZoneInfo

from .config import DATA, ROOT

PF = Path(os.environ.get("FF_PROJECT_DIR", "/mnt/project-files/ff-model"))
UPLOADS = PF.parent / "uploads" / "hearth"
ET = ZoneInfo("America/New_York")
COLS = ["time_et", "task", "week", "league", "status", "outputs", "fingerprint", "branch", "commit", "note"]
UCOLS = ["upload", "uploaded_et", "bytes", "first_line", "filed_as", "note"]
BEGIN, END = "<!-- AUTO:BEGIN (scripts/state.py render rewrites this block; edit above it) -->", "<!-- AUTO:END -->"
SOURCES = {  # label -> filename prefixes in inputs/expert
    "FantasyPros": ("fantasypros_",), "Yahoo": ("yahoo_",), "Footballguys": ("fbg_",), "RotoBaller": ("rotoballer_",),
}


def mounted() -> bool:
    return PF.is_dir()


def log_path() -> Path:
    return PF / "run_log.csv" if mounted() else DATA / "tracking" / "run_log.csv"


def now_et() -> dt.datetime:
    return dt.datetime.now(ET)


def _git(*args) -> str:
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip()


def code_version() -> str:
    """Hash of the code that builds outputs (src + scripts + config), so a code change forces a rebuild."""
    h = hashlib.sha1()
    for d in ("src", "scripts", "config"):
        for p in sorted((ROOT / d).rglob("*")):
            if p.is_file() and p.suffix in (".py", ".yaml", ".yml"):
                h.update(p.read_bytes())
    return h.hexdigest()[:10]


def fingerprint(parts: dict) -> str:
    """Short hash of named input parts (strings, numbers, file paths or polars/pandas frames)."""
    h = hashlib.sha1()
    for k in sorted(parts):
        v = parts[k]
        h.update(k.encode())
        if isinstance(v, Path):
            h.update(v.read_bytes() if v.exists() else b"<missing>")
        elif hasattr(v, "hash_rows"):  # polars
            h.update(str(int(v.sort(v.columns).hash_rows().sum())).encode() if v.height else b"<empty>")
        elif hasattr(v, "to_csv"):  # pandas
            h.update(v.to_csv(index=False).encode())
        else:
            h.update(repr(v).encode())
    return h.hexdigest()[:12]


def read_log() -> list[dict]:
    p = log_path()
    if not p.exists():
        return []
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def log(task: str, week=None, league: str = "", status: str = "ok", outputs=(), fingerprint: str = "",
        note: str = "", render_state: bool = True) -> dict:
    """Append one finished run to run_log.csv and refresh STATE.md. Never raises (logging must not break a build)."""
    uncopied = not_in_project_folder(outputs)
    if uncopied:  # Dec 7: the wk13 weather build was logged but never copied, so its numbers were lost
        note = f"{note} | NOT COPIED to project folder yet: {', '.join(uncopied)}".strip(" |")
    row = {"time_et": now_et().strftime("%Y-%m-%d %H:%M"), "task": task, "week": "" if week is None else str(week),
           "league": league, "status": status, "outputs": ";".join(str(Path(o).name) for o in outputs),
           "fingerprint": fingerprint, "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
           "commit": _git("rev-parse", "--short", "HEAD"), "note": note.replace("\n", " ")[:300]}
    try:
        p = log_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        new = not p.exists()
        with p.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            if new:
                w.writeheader()
            w.writerow(row)
        if render_state:
            render()
    except Exception as e:  # noqa: BLE001
        print(f"state log failed (run still counts): {e}")
    return row


def not_in_project_folder(outputs=()) -> list[str]:
    """Names of outputs built outside the project folder whose project-folder copy is missing or older than the build."""
    if not mounted() or os.environ.get("FF_COPY_PENDING"):
        return []
    out = []
    for o in outputs:
        o = Path(o)
        if not o.exists() or o.parent.resolve() == PF.resolve():
            continue
        c = PF / o.name
        if not c.exists() or c.stat().st_mtime < o.stat().st_mtime - 1:
            out.append(o.name)
    return out


def last(task: str, week=None, league: str | None = None, ok_only: bool = True) -> dict | None:
    for r in reversed(read_log()):
        if r["task"] != task or (ok_only and r["status"] != "ok"):
            continue
        if week is not None and r["week"] != str(week):
            continue
        if league is not None and r["league"] != league:
            continue
        return r
    return None


def fresh(task: str, fp: str, week=None) -> dict | None:
    """The last ok run of `task` with the same inputs fingerprint whose outputs are still on disk, else None."""
    r = last(task, week)
    if not r or r["fingerprint"] != fp:
        return None
    outs = [o for o in r["outputs"].split(";") if o]
    dirs = [PF, DATA / "output", DATA / "tracking"]
    if all(any((d / o).exists() for d in dirs) for o in outs):
        return r
    return None


# ---------------------------------------------------------------- uploads index
def uploads_index_path() -> Path:
    return PF / "inputs" / "uploads_index.csv"


def read_uploads_index() -> dict[str, dict]:
    p = uploads_index_path()
    if not p.exists():
        return {}
    with p.open(newline="") as f:
        return {r["upload"]: r for r in csv.DictReader(f)}


def _first_line(p: Path) -> str:
    try:
        b = p.open("rb").read(200)
    except OSError:
        return ""
    if b[:2] == b"PK":
        return "(xlsx/zip)"
    return b.split(b"\n")[0].decode("utf-8", "replace")[:70]


def file_upload(upload: str, filed_as: str, note: str = "") -> None:
    """Record that upload <id> (or a prefix of it) was saved as <filed_as> (or 'ignored: reason')."""
    idx = read_uploads_index()
    match = [u for u in UPLOADS.iterdir() if u.name.startswith(upload)] if UPLOADS.exists() else []
    if len(match) != 1:
        raise SystemExit(f"upload {upload!r}: {len(match)} matches in {UPLOADS}")
    u = match[0]
    idx[u.name] = {"upload": u.name, "uploaded_et": dt.datetime.fromtimestamp(u.stat().st_mtime, ET).strftime("%Y-%m-%d %H:%M"),
                   "bytes": u.stat().st_size, "first_line": _first_line(u), "filed_as": filed_as, "note": note}
    _write_uploads_index(idx)


def _write_uploads_index(idx: dict) -> None:
    p = uploads_index_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=UCOLS)
        w.writeheader()
        for r in sorted(idx.values(), key=lambda r: r["uploaded_et"]):
            w.writerow({k: r.get(k, "") for k in UCOLS})


def unfiled_uploads() -> list[Path]:
    if not UPLOADS.exists():
        return []
    idx = read_uploads_index()
    return sorted((u for u in UPLOADS.iterdir() if u.is_file() and u.name not in idx), key=lambda u: u.stat().st_mtime)


# ---------------------------------------------------------------- STATE.md
def _wk(name: str) -> int | None:
    m = re.search(r"wk(\d+)", name)
    return int(m.group(1)) if m else None


def _date(p: Path) -> str:
    return dt.datetime.fromtimestamp(p.stat().st_mtime, ET).strftime("%b %d %H:%M")


def sources_table(max_weeks: int = 3) -> list[str]:
    d = PF / "inputs" / "expert"
    files = [f for f in d.glob("*") if f.is_file()] if d.exists() else []
    weeks = sorted({w for f in files if (w := _wk(f.name))}, reverse=True)[:max_weeks]
    out = ["| NFL wk | " + " | ".join(SOURCES) + " |", "|---|" + "---|" * len(SOURCES)]
    for w in weeks:
        cells = []
        for pre in SOURCES.values():
            fs = sorted((f for f in files if f.name.startswith(pre) and _wk(f.name) == w), key=lambda f: f.stat().st_mtime)
            if not fs:
                cells.append("none")
                continue
            kinds = sorted({re.sub(r"^(fantasypros|yahoo|fbg|rotoballer)_|_?2026wk\d+.*$", "", f.name) or "all" for f in fs})
            cells.append(f"{len(fs)} file(s), newest {_date(fs[-1])} ({', '.join(kinds)[:60]})")
        out.append(f"| {w} | " + " | ".join(cells) + " |")
    return out


def _weekly_flags(p: Path) -> str:
    """What the weekly file has in it: FantasyPros consensus blended (FP) and weather in Wk Proj (wx)."""
    try:
        from openpyxl import load_workbook
        wb = load_workbook(p, read_only=True)
        ws = wb["Overall"]
        head = [c for c in next(ws.iter_rows(max_row=1, values_only=True)) if c]
        fp_filled = False
        if "Consensus" in head:
            i = head.index("Consensus")
            vals = [r[i] for r in ws.iter_rows(min_row=2, max_row=40, values_only=True)]
            fp_filled = sum(v is not None for v in vals) > 10
        wb.close()
        return f" ({'FP' if fp_filled else 'no FP'}, {'wx' if 'Weather Adj' in head else 'no wx'})"
    except Exception:  # noqa: BLE001
        return ""


def outputs_table(max_weeks: int = 3) -> list[str]:
    pats = {"weekly burbs": "weekly_2026_wk{w}_burbs.xlsx", "weekly cbs": "weekly_2026_wk{w}_cbs.xlsx",
            "ROS burbs": "ros_2026_wk{w}_burbs.xlsx", "ROS cbs": "ros_2026_wk{w}_cbs.xlsx",
            "playoff_sim burbs": "playoff_sim_burbs_2026_wk{w}.xlsx", "weather": "inputs/weather_2026_wk{w}.csv"}
    weeks = sorted({w for f in PF.glob("*_2026_wk*.xlsx") if (w := _wk(f.name))}, reverse=True)[:max_weeks]
    out = ["| NFL wk | " + " | ".join(pats) + " |", "|---|" + "---|" * len(pats)]
    for w in weeks:
        cells = []
        for name, pat in pats.items():
            p = PF / pat.format(w=w)
            cells.append((_date(p) + (_weekly_flags(p) if name.startswith("weekly") else "")) if p.exists() else "-")
        out.append(f"| {w} | " + " | ".join(cells) + " |")
    acc = sorted(PF.glob("accuracy_2026_*.xlsx"))
    if acc:
        out.append(f"\nAccuracy scorecards: {', '.join(f'{a.name} ({_date(a)})' for a in acc)}")
    return out


def render() -> Path | None:
    """Rewrite the AUTO block of STATE.md from the files on disk and the run log."""
    if not mounted():
        return None
    p = PF / "STATE.md"
    head = p.read_text().split(BEGIN)[0].rstrip() + "\n\n" if p.exists() else "# STATE\n\n"
    rows = read_log()
    unf = unfiled_uploads()
    lines = [BEGIN, f"_Auto section refreshed {now_et():%a %b %d %H:%M} ET._", "",
             "### Expert sources saved in inputs/expert (file week = NFL week; Scott's league label can differ)", *sources_table(), "",
             "### Model outputs in this folder (time saved, ET; weekly: FP = FantasyPros consensus blended, wx = weather in Wk Proj)", *outputs_table(), "",
             "### Uploads not yet filed (open these; then `scripts/state.py file-upload <id> <saved file>`)"]
    lines += [f"- {u.name[:8]} ({_date(u)}): {_first_line(u)}" for u in unf] or ["- none"]
    runs = [r for r in rows if r["task"] != "expert_file"][-12:]  # saved expert files are in the Sources table
    lines += ["", "### Last runs (newest first; saved expert files are in the Sources table; full log run_log.csv)",
              "| ET | task | wk | league | status | outputs / note |", "|---|---|---|---|---|---|"]
    for r in reversed(runs):
        note = "" if r["note"].startswith("seeded Dec 6") else r["note"]
        what = (r["outputs"] + (" - " if r["outputs"] and note else "") + note)[:120]
        lines.append(f"| {r['time_et']} | {r['task']} | {r['week']} | {r['league']} | {r['status']} | {what} |")
    lines.append(END)
    p.write_text(head + "\n".join(lines) + "\n")
    return p


def brief(week: int | None = None) -> list[str]:
    """Short state lines for preflight: what is already built and filed, so nothing is redone."""
    out = []
    for task in ("weekly_refresh", "build_weekly", "inactives_check", "playoff_sim", "expert_scorecard"):
        r = last(task, week) if task != "weekly_refresh" else last(task)
        if r:
            out.append(f"{task}: last ok {r['time_et']} ET (wk {r['week'] or '-'}{', ' + r['league'] if r['league'] else ''})"
                       f"{' - ' + r['note'][:90] if r['note'] else ''}")
    unf = unfiled_uploads()
    out.append(f"unfiled uploads: {len(unf)}" + (": " + ", ".join(u.name[:8] for u in unf[:6]) if unf else ""))
    return out


def sync_docs() -> list[str]:
    """Copy the repo's master docs to the project folder (repo is the source of truth; one direction only)."""
    if not mounted():
        return []
    done = []
    for name in ("decision_workflow.md", "rules.md", "answers.md", "technique_backlog.md"):
        src, dst = ROOT / "docs" / name, PF / name
        if not src.exists() or (dst.exists() and dst.read_bytes() == src.read_bytes()):
            continue
        committed = _git("log", "-1", "--format=%ct", "--", f"docs/{name}")
        if dst.exists() and committed and dst.stat().st_mtime > int(committed):
            print(f"sync-docs: {name} in the project folder was edited after the repo copy; NOT overwritten. "
                  f"Merge its new lines into docs/{name}, commit, then rerun.")
            continue
        dst.write_bytes(src.read_bytes())
        done.append(name)
    return done
