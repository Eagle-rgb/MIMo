"""FastAPI routes for MIMo Lab.

Server-rendered HTML with HTMX for the live parts. No bundler: node is not installed on the
cluster and adding a build step to a research tool is a maintenance cost with no payoff.
"""

import json
import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Query, Request
from fastapi.responses import (FileResponse, HTMLResponse, JSONResponse, PlainTextResponse,
                               RedirectResponse, Response)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import db, evals, indexer, plots, queries, rename as renamer, tb
from .config import AGES, SETTINGS

HERE = Path(__file__).parent


@asynccontextmanager
async def lifespan(_app):
    SETTINGS.ensure_dirs()
    db.connect()
    evals.start_worker()
    yield


app = FastAPI(title="MIMo Lab", docs_url=None, redoc_url=None, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
templates = Jinja2Templates(directory=HERE / "templates")


# ---------------------------------------------------------------------------------------------
# Template helpers
# ---------------------------------------------------------------------------------------------

def human_steps(value):
    if value is None:
        return "--"
    value = int(value)
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M".replace(".00M", "M")
    if value >= 1_000:
        return f"{value // 1000}k"
    return str(value)


def human_age(seconds):
    if not seconds:
        return "--"
    delta = time.time() - seconds
    for limit, unit, div in ((60, "s", 1), (3600, "m", 60), (86400, "h", 3600)):
        if delta < limit:
            return f"{int(delta / div)}{unit} ago"
    return f"{int(delta / 86400)}d ago"


def progress(run):
    if not run.get("num_train") or run.get("last_step") is None:
        return None
    return max(0.0, min(1.0, run["last_step"] / float(run["num_train"])))


templates.env.globals.update(human_steps=human_steps, human_age=human_age,
                             progress=progress, AGES=AGES, settings=SETTINGS,
                             DATE_PRESETS=queries.DATE_PRESETS)


# Remembering the Runs filters in a cookie rather than in the page: Analysis and Jobs have URLs
# of their own, so the tab link has to be built before the browser gets there. A cookie is sent
# with every request, so the link is correct on first paint, survives a reload or a new tab, and
# needs no JavaScript. Single-user local tool, so one global slot is enough.
FILTER_COOKIE = "mimolab_runs_query"


def runs_href(request: Request):
    """Where the Runs tab should point: the last filter query this browser used, or plain '/'."""
    saved = request.cookies.get(FILTER_COOKIE, "")
    return "/" + saved if saved.startswith("?") else "/"


def asset_version():
    """Cache key for the static bundle: the newest mtime of the files base.html pulls in.

    Without it a browser keeps the app.js it fetched before the server was restarted, and a fix
    that is on disk and passing its checks looks broken in the page. That has now happened twice
    -- a dead export link, and the legend reordering -- so the question is settled here instead of
    being diagnosed again.
    """
    newest = 0.0
    for name in ("app.js", "app.css"):
        try:
            newest = max(newest, (HERE / "static" / name).stat().st_mtime)
        except OSError:
            pass
    return str(int(newest))


def _register_runs_href():
    templates.env.globals["runs_href"] = runs_href
    templates.env.globals["asset_version"] = asset_version


def push_page_url(request: Request, response):
    """Tell htmx to put the *page* URL in the address bar, not this fragment's URL.

    hx-push-url="true" pushes the URL of the request htmx made, which here is
    /fragments/runs?<filters> -- a layout-less HTML fragment. The address bar then holds a URL
    that renders no navigation, so a reload (the Reindex button does one) drops the user on a bare
    table with no way back. The HX-Push-Url response header overrides that with the real page URL,
    which keeps reload, bookmarking and the back button all working.
    """
    query = str(request.url.query or "")
    response.headers["HX-Push-Url"] = ("/?" + query) if query else "/"
    return response


def remember_filters(request: Request, response):
    """Store the current filter query so the Runs tab returns to it.

    Called from both the page and the fragment: filters are usually changed by htmx, which only
    ever hits the fragment, so storing it on the page alone would remember a stale query. An empty
    query clears the cookie, which is what makes 'Reset filters' (a plain link to '/') work.
    """
    query = str(request.url.query or "")
    # 'run' belongs to the Analysis selection, not to the filters, and would bloat the cookie.
    keep = "&".join(p for p in query.split("&") if p and not p.startswith("run="))
    if keep:
        response.set_cookie(FILTER_COOKIE, "?" + keep, max_age=60 * 60 * 24 * 30,
                            samesite="lax", path="/")
    else:
        response.delete_cookie(FILTER_COOKIE, path="/")
    return response


_register_runs_href()


def params_of(request: Request):
    """Multi-valued query params, as the filter builder expects them."""
    out = {}
    for key in request.query_params.keys():
        values = request.query_params.getlist(key)
        out[key] = values if len(values) > 1 else values[0]
    return out


# ---------------------------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def page_runs(request: Request):
    params = params_of(request)
    rows, total = queries.search(params)
    # Grouped by default: 565 runs collapse to 69 experiments, and the seeds of one experiment are
    # rarely interesting apart from each other. 'view=runs' is the explicit opt-out.
    grouped = params.get("view") != "runs"
    response = templates.TemplateResponse(request, "runs.html", {
        "runs": rows, "total": total, "params": params, "grouped": grouped,
        "facets": queries.facets(params), "stats": queries.stats(),
        "age_pairs": queries.age_pairs(params),
        "date_preset_counts": queries.date_preset_counts(params),
        "latest_date": queries.latest_date(),
        "groups": queries.groups(params) if grouped else [],
        "nav": "runs",
    })
    return remember_filters(request, response)


def whole_page_instead(request: Request, page="/"):
    """Redirect a plain browser navigation away from a fragment endpoint.

    Fragments render without the topbar or navigation, so a browser that lands on one -- a stale
    bookmark, a history entry, a middle-click -- gets a page with no way out. htmx sets HX-Request
    on its own calls, so this only ever fires for real navigations.
    """
    if "HX-Request" in request.headers:
        return None
    query = str(request.url.query or "")
    return RedirectResponse((page + "?" + query) if query else page, status_code=302)


@app.get("/fragments/runs", response_class=HTMLResponse)
def fragment_runs(request: Request):
    redirect = whole_page_instead(request, "/")
    if redirect is not None:
        return redirect

    params = params_of(request)
    rows, total = queries.search(params)
    grouped = params.get("view") != "runs"
    template = "_groups_table.html" if grouped else "_runs_table.html"
    response = templates.TemplateResponse(request, template, {
        "runs": rows, "total": total, "params": params, "grouped": grouped,
        "groups": queries.groups(params) if grouped else [],
    })
    return push_page_url(request, remember_filters(request, response))


@app.get("/fragments/facets", response_class=HTMLResponse)
def fragment_facets(request: Request):
    redirect = whole_page_instead(request, "/")
    if redirect is not None:
        return redirect
    params = params_of(request)
    return templates.TemplateResponse(request, "_facets.html", {
"params": params, "facets": queries.facets(params)})


@app.get("/run/{run_id:path}", response_class=HTMLResponse)
def page_run(request: Request, run_id: str):
    run = queries.get_run(run_id)
    if run is None:
        raise HTTPException(404, f"no run indexed at '{run_id}'")
    return templates.TemplateResponse(request, "run.html", {
        "run": run, "siblings": queries.siblings(run),
        # 22.10.2026 The caption that warned how to read a tag used to be drawn into the figure.
        # The figure is the thesis figure now and carries no such furniture, so the warning is
        # page text -- it is guidance about the metric, not part of the plot.
        "tag_notes": plots.TAG_NOTES,
        "stats": queries.stats(), "nav": "runs",
        "sweep": evals.sweep_rows(run_id, run["checkpoint_list"][-1]) if run["checkpoint_list"] else [],
        "videos": evals.videos_of(run["path"]),
    })


@app.get("/experiment", response_class=HTMLResponse)
def page_experiment(request: Request, date: str = Query(None), posture: str = Query(...),
                    name: str = Query(...)):
    experiment = queries.experiment(date, posture, name)
    if experiment is None:
        raise HTTPException(404, f"no experiment '{name}' ({posture}, {date})")
    run_ids = [r["run_id"] for r in experiment["runs"]]
    return templates.TemplateResponse(request, "experiment.html", {
        "exp": experiment, "run_ids": run_ids, "stats": queries.stats(), "nav": "runs",
        "summary": queries.group_eval_summary(run_ids),
        "tags": queries.tags_for(run_ids),
        "jobs": [j for j in evals.recent(12) if j["kind"] in ("group", "dcee", "cee")],
        "dcee": evals.dcee_json(date, posture, name),
        "cee": evals.cee_json(date, posture, name),
        "group_eval": evals.group_json(date, posture, name),
    })


@app.get("/api/config/{run_id:path}", response_class=PlainTextResponse)
def api_config(run_id: str):
    """The run's data.yml exactly as it sits on disk."""
    run = db.one("SELECT path FROM runs WHERE run_id=?", (run_id,))
    if run is None:
        raise HTTPException(404, run_id)
    path = Path(run["path"]) / "data.yml"
    if not path.exists():
        raise HTTPException(404, f"no data.yml in {run['path']}")
    return PlainTextResponse(path.read_text(),
                             headers={"Content-Disposition":
                                      f'inline; filename="{Path(run_id).name}_data.yml"'})


@app.post("/api/evals/render")
def api_eval_render(run_id: str = Form(...), checkpoint: str = Form(...),
                    starting_position: str = Form(""), render_frames: int = Form(0),
                    fps: float = Form(0)):
    """Queue 'illustrations.py --test --render_video' on one checkpoint."""
    try:
        job = evals.submit_render(run_id, checkpoint,
                                  starting_position=starting_position or None,
                                  render_frames=bool(render_frames), fps=fps or None)
    except (KeyError, ValueError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(400, str(exc))
    return JSONResponse({"job": job, "queue": evals.status()})


@app.get("/api/video/{run_id:path}")
def api_video(run_id: str, name: str = Query(...), v: str = Query("")):
    """One rendered video out of a run directory.

    The name is resolved against that directory and must still be inside it afterwards: a run id
    reaches this from the URL, so '../' in either part would otherwise serve any file on the
    machine that happens to end in .mp4.

    'v' is the file's mtime, carried by the page so that re-rendering a checkpoint is a new URL;
    it is not read here. The name alone is stable across renders, and the bytes behind it are
    not, so the response additionally refuses to be reused without asking.
    """
    run = db.one("SELECT path FROM runs WHERE run_id=?", (run_id,))
    if run is None:
        raise HTTPException(404, run_id)
    directory = Path(run["path"]).resolve()
    path = (directory / name).resolve()
    if path.parent != directory or path.suffix != ".mp4" or not path.exists():
        raise HTTPException(404, name)
    # Served from the H.264 cache: what illustrations.py writes is MPEG-4 Part 2, which the
    # browser will not play. Falls back to the file itself when there is no ffmpeg.
    return FileResponse(evals.playable(path), media_type="video/mp4",
                        headers={"Content-Disposition": f'inline; filename="{path.name}"',
                                 "Cache-Control": "no-cache"})


@app.post("/api/evals/group")
def api_eval_group(posture: str = Form(...), name: str = Form(...), date: str = Form(""),
                   episodes: int = Form(40), checkpoint: str = Form("last"),
                   success_threshold: float = Form(0.75)):
    try:
        job = evals.submit_group(date or None, posture, name, episodes=episodes,
                                 checkpoint=checkpoint, success_threshold=success_threshold)
    except (KeyError, ValueError, RuntimeError) as exc:
        raise HTTPException(400, str(exc))
    return JSONResponse({"job": job, "queue": evals.status()})


@app.post("/api/evals/dcee")
def api_eval_dcee(posture: str = Form(...), name: str = Form(...), date: str = Form(""),
                  episodes: int = Form(40), checkpoint: str = Form("last"),
                  success_threshold: float = Form(0.75), ages: str = Form("1,3,6,9")):
    try:
        job = evals.submit_dcee(date or None, posture, name, episodes=episodes,
                                checkpoint=checkpoint, success_threshold=success_threshold,
                                ages=ages)
    except (KeyError, ValueError, RuntimeError) as exc:
        raise HTTPException(400, str(exc))
    return JSONResponse({"job": job, "queue": evals.status()})


@app.post("/api/evals/cee")
def api_eval_cee(posture: str = Form(...), name: str = Form(...), date: str = Form(""),
                 episodes: int = Form(40), checkpoint: str = Form("last"),
                 success_threshold: float = Form(0.75), ages: str = Form("1,3,6,9")):
    try:
        job = evals.submit_cee(date or None, posture, name, episodes=episodes,
                               checkpoint=checkpoint, success_threshold=success_threshold,
                               ages=ages)
    except (KeyError, ValueError, RuntimeError) as exc:
        raise HTTPException(400, str(exc))
    return JSONResponse({"job": job, "queue": evals.status()})


@app.get("/api/evals/{job_id}/log", response_class=PlainTextResponse)
def api_eval_log(job_id: str, lines: int = 200):
    return evals.tail_log(job_id, lines=lines) or "(no output yet)"


@app.get("/api/evals/{job_id}/json")
def api_eval_json(job_id: str, download: int = Query(0)):
    """The stored payload of an evaluation, exactly as eval_rollover.py wrote it.

    '?download=1' attaches it under a name that says which experiment it is: the file lives
    permanently in .mimolab/evals/ under its job id, which is unambiguous but unreadable, and a
    notebook wants 'leftarm_supine_26-09-06.json'. Plain, it is served inline, so a click opens
    the raw JSON in the browser instead of landing in the downloads folder. Same bytes either way
    -- this only decides the Content-Disposition.
    """
    job = evals.job(job_id)
    path = (job or {}).get("run_path")
    if not path or not str(path).endswith(".json") or not os.path.exists(path):
        raise HTTPException(404, "no stored payload for this evaluation")
    name = plots.slug((job.get("label") or job_id).split(" (")[0])
    filename = f"{name}_{time.strftime('%y-%m-%d')}.json"
    if download:
        return FileResponse(path, media_type="application/json", filename=filename)
    return FileResponse(path, media_type="application/json",
                        headers={"Content-Disposition": f'inline; filename="{filename}"'})


@app.get("/api/evals/jobs")
def api_eval_jobs():
    return JSONResponse({"jobs": evals.recent(12), "queue": evals.status()})


@app.get("/analysis", response_class=HTMLResponse)
def page_analysis(request: Request):
    params = params_of(request)
    selected = request.query_params.getlist("run")
    if not selected:
        rows, _ = queries.search(params, limit=60)
        selected = [r["run_id"] for r in rows]
    return templates.TemplateResponse(request, "analysis.html", {
"params": params, "selected": selected,
        "warning": plots.horizon_warning(selected), "stats": queries.stats(),
        "tags": queries.tags_for(selected), "nav": "analysis",
        "tag_notes": plots.TAG_NOTES,
        "series": queries.series_of(selected),
        # Only evaluations of runs this page is actually showing.
        "eval_files": evals.group_jsons(run_ids=selected),
        "runs": [queries.get_run(r) for r in selected[:200]],
    })


# ---------------------------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------------------------

def _chart(data, fmt, filename):
    """Return a rendered chart. A PDF is sent as a download, a PNG is shown inline."""
    if fmt == "pdf":
        return Response(content=data, media_type="application/pdf",
                        headers={"Cache-Control": "no-store",
                                 "Content-Disposition": f'attachment; filename="{filename}"'})
    return Response(content=data, media_type="image/png",
                    headers={"Cache-Control": "no-store"})


# 22.10.2026 Charts are always drawn in results/icdlplot.py's style, which is a style for paper:
# light, serif, on white. The app's dark theme stops at the figure, as it does in a document
# viewer -- a dark-mode figure is never what the thesis gets, and a preview that differs from the
# export is not a preview. The 'theme' query parameter is still accepted so older links work.
def _theme(_value=None):
    return "light"


def _export_name(stem, fmt, extra=None):
    parts = ["mimolab", plots.slug(stem)]
    if extra:
        parts.append(str(extra))
    parts.append(time.strftime("%Y-%m-%d"))
    return "_".join(parts) + "." + fmt


@app.get("/api/plot/curve.png")
@app.get("/api/plot/curve.pdf")
def plot_curve(request: Request,
               tag: str = Query("rollout/ep_rho_max_mean"),
               theme: str = Query("light"),
               aggregate: int = Query(0),
               smooth: int = Query(1),
               column: str = Query("double"),
               band: str = Query("minmax"),
               xlabel: str = Query(None),
               ylabel: str = Query(None),
               ymin: float = Query(None),
               ymax: float = Query(None),
               legend_title: str = Query(None),
               legend_loc: str = Query(None),
               figw: float = Query(None),
               figh: float = Query(None)):
    run_ids = request.query_params.getlist("run")
    if not run_ids:
        params = params_of(request)
        rows, _ = queries.search(params, limit=60)
        run_ids = [r["run_id"] for r in rows]

    # Legend text arrives as repeated 'glabel=<series key>=<text>'. The key is
    # 'date|posture|model_name', which is what plots._series_key builds.
    overrides = {}
    for item in request.query_params.getlist("glabel"):
        key, sep, text = item.partition("=")
        if sep and text.strip():
            overrides[key] = text.strip()

    # The legend order is a list of series keys, in the order the label editor shows them.
    order = [k for k in request.query_params.getlist("order") if k]

    # Explicit series colours arrive the same way as the labels: 'color=<series key>=<hex>'.
    # Validated against the picker's own list, never passed through to matplotlib as typed.
    colors = {}
    for item in request.query_params.getlist("color"):
        key, sep, value = item.partition("=")
        picked = plots.valid_color(value) if sep else None
        if picked:
            colors[key] = picked

    fmt = "pdf" if request.url.path.endswith(".pdf") else "png"
    # The PNG and the PDF are the same figure at the same size -- the preview is the page.
    with plots.render_as(fmt, column, size=plots.clamp_size(figw, figh)):
        data = plots.curve(run_ids, tag, theme=_theme(),
                           aggregate=bool(aggregate), smooth=max(1, min(51, smooth)),
                           label_overrides=overrides, band=band,
                           xlabel=xlabel, ylabel=ylabel,
                           ylim=(ymin, ymax) if ymin is not None and ymax is not None else None,
                           legend_title=legend_title, legend_loc=legend_loc, order=order,
                           color_overrides=colors)
    return _chart(data, fmt, _export_name(tag.split("/")[-1], fmt, f"{len(run_ids)}runs"))


@app.get("/api/plot/age_grid.png")
@app.get("/api/plot/age_grid.pdf")
def plot_age_grid(request: Request, theme: str = Query("light"),
                  column: str = Query("single")):
    params = params_of(request)
    run_ids = request.query_params.getlist("run")
    fmt = "pdf" if request.url.path.endswith(".pdf") else "png"
    with plots.render_as(fmt, column):
        data = plots.age_grid(queries.age_grid(params, run_ids=run_ids or None),
                              theme=_theme())
    return _chart(data, fmt, _export_name("embodiment_grid", fmt))


@app.get("/api/plot/eval_bars.png")
@app.get("/api/plot/eval_bars.pdf")
def plot_eval_bars(request: Request,
                   metric: str = Query("successful"),
                   threshold: float = Query(0.75),
                   xlabel: str = Query(""),
                   ylabel: str = Query(None),
                   annotate: int = Query(0),
                   column: str = Query("single"),
                   height: float = Query(3.0),
                   title: str = Query(None),
                   sort: str = Query("given"),
                   width: float = Query(None)):
    """Bars from stored --group payloads, drawn by results/plot_eval_success.py itself."""
    sources = []
    # Superseded payloads included: a chart URL that already names an older job must still draw
    # it, rather than silently losing that bar.
    known = {j["job_id"]: j for j in evals.group_jsons(include_superseded=True)}
    for item in request.query_params.getlist("src"):
        label, sep, job_id = item.partition("=")
        if not sep:
            label, job_id = "", item
        job = known.get(job_id)
        if job:
            sources.append((label.strip(), job["run_path"]))
    if not sources:
        raise HTTPException(400, "Select at least one evaluated experiment.")

    # Pinned bar colours, 'color=<bar label>=<hex>', validated against the picker's own list for
    # the same reason the curve's are: a hand-edited URL must not reach matplotlib as typed.
    colors = {}
    for item in request.query_params.getlist("color"):
        label, sep, value = item.partition("=")
        picked = plots.valid_color(value) if sep else None
        if picked:
            colors[label] = picked

    fmt = "pdf" if request.url.path.endswith(".pdf") else "png"
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, f"bars.{fmt}")
        try:
            data = plots.eval_bars(sources, out, metric=metric, threshold=threshold,
                                   xlabel=xlabel, ylabel=ylabel, annotate=bool(annotate),
                                   column=column, height=height, title=title, sort=sort,
                                   colors=colors, width=width,
                                   python=SETTINGS.python, cwd=SETTINGS.mimo_root)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(400, str(exc))
    return _chart(data, fmt, _export_name("eval_success", fmt, f"{len(sources)}groups"))


@app.get("/api/plot/cee.png")
@app.get("/api/plot/cee.pdf")
def plot_cee(request: Request, job: str = Query(...),
             metric: str = Query("successful"),
             threshold: float = Query(0.75),
             width: float = Query(None),
             height: float = Query(3.0),
             annotate: int = Query(0),
             xlabel: str = Query("Age [months]"),
             ylabel: str = Query(None),
             title: str = Query(None)):
    """The CEE as bars, one per coupled age, drawn by results/plot_eval_success.py itself.

    Bars rather than a grid because the CEE is one axis: MIMo aged as a whole. The labels are the
    ages, which is what makes the script reach for its age palette -- the same inks the other age
    figures use.
    """
    row = evals.job(job)
    path = (row or {}).get("run_path")
    if not row or row.get("kind") != "cee" or not path or not os.path.exists(path):
        raise HTTPException(404, "no cross-embodiment sweep stored for this job")

    fmt = "pdf" if request.url.path.endswith(".pdf") else "png"
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, f"cee.{fmt}")
        try:
            data = plots.eval_bars([], out, cells=[path], metric=metric, threshold=threshold,
                                   xlabel=xlabel, ylabel=ylabel, annotate=bool(annotate),
                                   width=width, height=height, title=title, sort="auto",
                                   python=SETTINGS.python, cwd=SETTINGS.mimo_root)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(400, str(exc))
    return _chart(data, fmt, _export_name("cee", fmt, plots.slug(row.get("label") or job)))


@app.get("/api/plot/dcee.png")
@app.get("/api/plot/dcee.pdf")
def plot_dcee(request: Request, job: str = Query(...),
              metric: str = Query("successful"),
              threshold: float = Query(0.75),
              width: float = Query(None),
              height: float = Query(None),
              title: str = Query(None),
              panel_title: str = Query(None),
              cbar: int = Query(1),
              cbar_fraction: float = Query(None),
              cbar_label: str = Query(None)):
    """The cross-embodiment grid, drawn by results/plot_dcee_grid.py itself.

    Every parameter here is a re-render of the stored payload: the evaluation is on disk, so
    restyling a figure costs one subprocess, never another pass over the models.
    """
    row = evals.job(job)
    path = (row or {}).get("run_path")
    if not row or row.get("kind") != "dcee" or not path or not os.path.exists(path):
        raise HTTPException(404, "no embodiment grid stored for this job")

    fmt = "pdf" if request.url.path.endswith(".pdf") else "png"
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, f"dcee.{fmt}")
        try:
            data = plots.dcee_grid([path], out, metric=metric, threshold=threshold,
                                   width=width, height=height, title=title,
                                   panel_titles=[panel_title] if panel_title is not None else None,
                                   colorbar=bool(cbar), cbar_fraction=cbar_fraction,
                                   cbar_label=cbar_label,
                                   python=SETTINGS.python, cwd=SETTINGS.mimo_root)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(400, str(exc))
    return _chart(data, fmt, _export_name("dcee", fmt, plots.slug(row.get("label") or job)))


@app.get("/api/plot/goal_response.png")
@app.get("/api/plot/goal_response.pdf")
def plot_goal_response(request: Request, run: str, checkpoint: str,
                       theme: str = Query("light"), column: str = Query("single")):
    rows = evals.sweep_rows(run, checkpoint)
    fmt = "pdf" if request.url.path.endswith(".pdf") else "png"
    with plots.render_as(fmt, column):
        data = plots.goal_response(rows, theme=_theme(),
                                   title=f"Goal response -- {checkpoint}")
    label = db.one("SELECT model_name FROM runs WHERE run_id=?", (run,))
    stem = f"goal_response_{(label['model_name'] if label else 'run')}"
    return _chart(data, fmt, _export_name(stem, fmt))


# ---------------------------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------------------------

@app.get("/api/rename/plan")
def api_rename_plan(posture: str = Query(...), name: str = Query(...), new_name: str = Query(...),
                    date: str = Query("")):
    """What a rename would touch, without touching it. The Rename panel's preview."""
    try:
        return JSONResponse(renamer.plan(date or None, posture, name, new_name))
    except (KeyError, ValueError) as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/rename")
def api_rename(posture: str = Form(...), name: str = Form(...), new_name: str = Form(...),
               date: str = Form("")):
    """Rename every seed of one experiment, and everything the index says about them.

    An experiment at a time, never a single seed: the name is what groups seeds, so renaming one
    would split it off into an experiment of its own. See mimolab/rename.py.
    """
    try:
        report = renamer.rename(date or None, posture, name, new_name)
    except (KeyError, ValueError, RuntimeError, OSError) as exc:
        raise HTTPException(400, str(exc))
    return JSONResponse(report)


@app.post("/api/reindex")
def api_reindex(force: int = Query(0)):
    return JSONResponse(indexer.reindex(force=bool(force)))


def _style_payload(errors=None):
    """Everything the Settings dialog shows: what the file contributes, and what wins."""
    base = plots.icdl_rc()
    effective = plots.paper_rc()
    return {
        "text": plots.rc_overrides_text(),
        "source": str(plots.ICDL_PATH),
        "base": {k: str(v) for k, v in sorted(base.items())},
        "effective": {k: str(v) for k, v in sorted(effective.items())},
        "blocked": sorted(plots.RC_BLOCKED),
        "offline": SETTINGS.offline,
        "errors": errors or [],
    }


@app.get("/api/style")
def api_style():
    return JSONResponse(_style_payload())


@app.post("/api/style")
def api_style_save(text: str = Form("")):
    if SETTINGS.offline:
        raise HTTPException(400, "offline mode: the style is read-only")
    errors = plots.save_rc_overrides(text)
    # Nothing is written when anything is wrong, so the dialog can show every complaint at once
    # rather than saving half a style.
    return JSONResponse(_style_payload(errors), status_code=200 if not errors else 422)


@app.post("/api/evals")
def api_eval(run_id: str = Form(...), checkpoint: str = Form(...),
             episodes: int = Form(50), goal: str = Form(""),
             policy_goal_sweep: str = Form(""), episode_steps: str = Form("")):
    try:
        job = evals.submit(
            run_id, checkpoint, episodes=episodes,
            goal=float(goal) if goal else None,
            policy_goal_sweep=policy_goal_sweep or None,
            episode_steps=int(episode_steps) if episode_steps else None)
    except (KeyError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(400, str(exc))
    return JSONResponse({"job": job, "queue": evals.status()})


@app.get("/api/evals/status")
def api_eval_status():
    return JSONResponse(evals.status())


@app.post("/api/tensorboard")
async def api_tensorboard(request: Request):
    form = await request.form()
    run_ids = form.getlist("run")
    if not run_ids:
        raise HTTPException(400, "Select at least one run.")
    try:
        return JSONResponse(tb.launch(run_ids))
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(400, str(exc))


@app.get("/api/tensorboard")
def api_tensorboard_status():
    tb.reap_if_idle()
    return JSONResponse(tb.status())


@app.post("/api/tensorboard/stop")
def api_tensorboard_stop():
    return JSONResponse(tb.stop())
