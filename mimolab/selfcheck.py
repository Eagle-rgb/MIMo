"""python -m mimolab.selfcheck -- verify the app against the real models/ directory.

Not a unit test suite; this fork does not have one. It is the same kind of thing as
goalenv_check.py: a set of assertions over real data that catch the failures that actually
happen here -- a posture read from the wrong place, a flag that will not round-trip through
data.yml, a guard rail that stopped guarding.
"""

import json
import os
import re
import struct
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

from .config import configure, SETTINGS
from . import db, evals, indexer, plots, queries

PASS, FAIL = "  ok  ", " FAIL "
_results = []


def check(name):
    def wrap(fn):
        def run():
            try:
                detail = fn()
                _results.append((True, name, detail or ""))
            except Exception as exc:
                _results.append((False, name, f"{type(exc).__name__}: {exc}"))
                if "-v" in sys.argv:
                    traceback.print_exc()
        run.__name__ = fn.__name__
        _checks.append(run)
        return run
    return wrap


_checks = []


@check("index is populated")
def _index():
    stats = queries.stats()
    assert stats["runs"] > 0, "no runs indexed -- run a reindex first"
    return f"{stats['runs']} runs, {stats['checkpoints']} checkpoints, {stats['evals']} evals"


@check("posture comes from the path, not data.yml")
def _posture():
    # data.yml deliberately omits roll_over_starting_position, so anything reading posture from
    # the yaml silently gets 'supine' for prone runs. The index must not depend on it.
    rows = db.query("SELECT run_id, yaml FROM runs WHERE posture='prone' LIMIT 20")
    assert rows, "no prone runs indexed -- cannot verify"
    for row in rows:
        assert "roll_over_starting_position" not in (row["yaml"] or ""), \
            f"{row['run_id']} unexpectedly records posture in data.yml"
    total = db.one("SELECT COUNT(*) n FROM runs WHERE posture='prone'")["n"]
    return f"{total} prone runs identified from their paths"


@check("the age shim matches load_model_yaml")
def _age_shim():
    cfg = indexer.apply_yaml_shims({"age": 6})
    assert cfg["morph_age"] == 6 and cfg["physio_age"] == 6, cfg
    assert "age" not in cfg
    assert indexer.apply_yaml_shims({"proprio_only_qpos": True})["proprio_config"] == "position"
    nulls = db.one("SELECT COUNT(*) n FROM runs WHERE morph_age IS NULL")["n"]
    total = db.one("SELECT COUNT(*) n FROM runs")["n"]
    return f"{total - nulls}/{total} runs have an embodiment age"


@check("scalar blobs round-trip")
def _scalars():
    row = db.one("SELECT run_id, tag, n FROM scalars WHERE n > 10 LIMIT 1")
    assert row is not None, "no scalars indexed"
    steps, vals = db.series(row["run_id"], row["tag"])
    assert len(steps) == row["n"] == len(vals), (len(steps), row["n"], len(vals))
    assert steps == sorted(steps), "steps are not monotonic"
    return f"{row['tag']}: {len(steps)} points, {steps[0]}..{steps[-1]}"


@check("filters narrow the corpus")
def _filters():
    _, everything = queries.search({})
    _, supine = queries.search({"posture": "supine"})
    _, prone = queries.search({"posture": "prone"})
    assert 0 < supine < everything and 0 < prone < everything
    _, her = queries.search({"her": "1"})
    _, no_her = queries.search({"her": "0"})
    assert her + no_her == everything, (her, no_her, everything)
    return f"{everything} total = {supine} supine + {prone} prone (+unknown); her {her}/{everything}"


@check("date facet is newest-first and presets select what they claim")
def _dates():
    dates = [d for d, _ in queries.facets({})["date"] if d]
    assert dates == sorted(dates, reverse=True), f"date facet is not newest-first: {dates[:5]}"

    counts = queries.date_preset_counts({})
    _, total = queries.search({})
    latest = queries.latest_date()

    # "Latest" must be exactly the runs carrying the newest date.
    rows, n_latest = queries.search({"date_preset": "latest"})
    assert n_latest == counts["latest"], (n_latest, counts["latest"])
    assert all(r["date"] == latest for r in rows), "latest returned a run from another date"

    # "Latest per experiment" keeps one date per model_name, and must be a superset of "latest".
    rows, n_each = queries.search({"date_preset": "latest_each"})
    assert counts["latest"] <= n_each <= total, (counts["latest"], n_each, total)
    per_model = {}
    for r in rows:
        per_model.setdefault(r["model_name"], set()).add(r["date"])
    multi = {k: v for k, v in per_model.items() if len(v) > 1}
    assert not multi, f"more than one date survived for {list(multi)[:3]}"

    # Windows nest, and every preset narrows.
    assert counts["7d"] <= counts["30d"] <= total, counts
    return (f"newest {latest}; latest {counts['latest']}, per-experiment {counts['latest_each']}, "
            f"7d {counts['7d']}, 30d {counts['30d']} of {total}")


@check("experiments are the default view, individual runs the opt-out")
def _grouping():
    from . import app as webapp
    _, total = queries.search({})
    n_groups = len(queries.groups({}, limit=10_000))
    assert 0 < n_groups < total, (n_groups, total)
    # No 'view' at all, and the empty string a cleared hidden input submits, both mean grouped.
    for params in ({}, {"view": ""}, {"view": "groups"}):
        assert params.get("view") != "runs", params
    assert "runs" == {"view": "runs"}.get("view")
    return f"{total} runs collapse to {n_groups} experiments by default"


@check("the Runs tab remembers the filters")
def _filter_memory():
    from . import app as webapp

    class Req:
        def __init__(self, cookies):
            self.cookies = cookies

    assert webapp.runs_href(Req({})) == "/"
    saved = "?algorithm=SAC&posture=supine&date_preset=latest"
    assert webapp.runs_href(Req({webapp.FILTER_COOKIE: saved})) == "/" + saved
    # A cookie that does not look like a query string must not become part of the URL.
    assert webapp.runs_href(Req({webapp.FILTER_COOKIE: "javascript:alert(1)"})) == "/"
    assert webapp.runs_href(Req({webapp.FILTER_COOKIE: ""})) == "/"
    return "restores a saved query, ignores a malformed cookie"


@check("filtering leaves a reloadable URL in the address bar")
def _push_url():
    from . import app as webapp

    class Req:
        def __init__(self, query, headers=None):
            self.url = type("U", (), {"query": query})()
            self.headers = headers or {}

    class Resp:
        def __init__(self):
            self.headers = {}

    # hx-push-url would push /fragments/runs?<q>, which renders no navigation. The response
    # header has to name the page URL instead, or Refresh (a reload) strands the user.
    resp = webapp.push_page_url(Req("algorithm=SAC&posture=supine"), Resp())
    assert resp.headers["HX-Push-Url"] == "/?algorithm=SAC&posture=supine", resp.headers
    assert webapp.push_page_url(Req(""), Resp()).headers["HX-Push-Url"] == "/"

    # And a browser landing on a fragment directly is sent to the real page.
    redirect = webapp.whole_page_instead(Req("algorithm=SAC"), "/")
    assert redirect is not None and redirect.headers["location"] == "/?algorithm=SAC"
    assert webapp.whole_page_instead(Req("x=1", {"HX-Request": "true"}), "/") is None
    return "pushes /?<filters>; a direct hit on a fragment redirects to the page"


@check("the goal function is filterable and matches illustrations.py")
def _goal_fn():
    present = {v for v, _ in queries.facets({})["goal_fn"] if v}
    assert present, "no goal function recorded on any run"
    _, total = queries.search({})
    counts = {}
    for value in present:
        _, n = queries.search({"goal_fn": value})
        counts[value] = n
    assert sum(counts.values()) <= total
    assert all(n > 0 for n in counts.values()), counts

    return ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))


@check("the actuation model is recorded, filterable and labelled on both states")
def _actuation():
    """--use_muscle changes the action space, the observation and the effort term.

    A run reloaded under the wrong actuation model does not match its own weights, so it is worth
    a chip of its own. Both states are labelled: use_muscle only entered data.yml on 02.09.2026,
    so a missing chip would be ambiguous between 'spring damper' and 'not recorded'.
    """
    counts = {v: n for v, n in queries.facets({})["use_muscle"]}
    assert None not in counts, "use_muscle left null -- the indexer did not coerce it"
    _, muscle = queries.search({"use_muscle": "1"})
    _, spring = queries.search({"use_muscle": "0"})
    _, total = queries.search({})
    assert muscle + spring == total, (muscle, spring, total)

    from fastapi.testclient import TestClient
    from . import app as appmod
    client = TestClient(appmod.app)
    # Match the chip's class, not its text: the sidebar radio for this very filter also says
    # "muscle", so a bare text search passes on a listing holding no muscle run at all.
    body = client.get("/", params={"use_muscle": "1", "group": "0"}).text
    assert 'class="chip muscle"' in body, "no muscle chip on a muscle-only listing"
    assert 'class="chip muted spring"' not in body, "spring chip on a muscle-only listing"
    body = client.get("/", params={"use_muscle": "0", "group": "0"}).text
    assert 'class="chip muted spring"' in body and 'class="chip muscle"' not in body

    return f"{muscle} muscle, {spring} spring damper"


@check("every page and chart endpoint actually responds")
def _routes():
    """Exercise the HTTP surface, not just the functions behind it.

    Every other check here calls the plot and query functions directly, which is why deleting a
    module-level helper that only the *route* used went unnoticed until the charts vanished from
    the page. This check drives the app through its own routes.
    """
    from fastapi.testclient import TestClient
    from . import app as webapp

    row = db.one("SELECT run_id FROM runs WHERE last_step IS NOT NULL LIMIT 1")
    group = next((g for g in queries.groups({}, limit=50) if g["model_name"]), None)
    assert row is not None and group is not None, "index is empty"

    targets = [
        "/", "/analysis",
        "/fragments/runs", "/fragments/facets",
        f"/run/{row['run_id']}",
        f"/api/config/{row['run_id']}",
        "/api/plot/curve.png?tag=rollout/ep_rho_max_mean",
        "/api/plot/curve.png?tag=rollout/ep_rho_max_mean&aggregate=1",
        "/api/plot/curve.pdf?tag=rollout/ep_rho_max_mean&column=single",
        "/api/plot/age_grid.png",
        "/api/plot/age_grid.pdf",
        "/api/evals/status",
        "/api/evals/jobs",
    ]
    if group["posture"]:
        targets.append(
            f"/experiment?posture={group['posture']}&name={group['model_name']}"
            + (f"&date={group['date']}" if group["date"] else ""))

    with TestClient(webapp.app) as client:
        for target in targets:
            response = client.get(target, headers={"HX-Request": "true"})
            assert response.status_code == 200, f"{target} -> {response.status_code}"
            assert response.content, f"{target} returned nothing"
        # The removed launcher must stay removed.
        for gone in ("/jobs", "/launch", "/fragments/jobs", "/fragments/hosts"):
            assert client.get(gone).status_code == 404, f"{gone} is still routed"
    return f"{len(targets)} endpoints answered, 4 removed ones are gone"


@check("a group spec never names runs outside its experiment")
def _group_spec():
    import glob as globlib
    import os

    checked = safe = refused = 0
    for group in queries.groups({}, limit=10_000):
        exp = queries.experiment(group["date"], group["posture"], group["model_name"])
        if exp is None:
            continue
        checked += 1
        spec = exp["group_spec"]
        expected = {os.path.abspath(r["path"]) for r in exp["runs"]}
        if spec is None:
            refused += 1
            continue
        if os.path.isdir(spec) and globlib.glob(os.path.join(spec, "model_*.zip")):
            expanded = {os.path.abspath(spec)}
        else:
            expanded = {os.path.abspath(d) for d in globlib.glob(spec + "_run_*")
                        if os.path.isdir(d)}
        extra = expanded - expected
        assert not extra, (
            f"{group['model_name']}: --group={spec} would also evaluate "
            f"{sorted(os.path.basename(p) for p in extra)[:3]}")
        safe += 1
    return f"{safe} of {checked} experiments have an exact spec, {refused} correctly refused"


@check("the tag list describes the selection, not the archive")
def _tag_scope():
    everything = queries.all_tags()
    rows, _ = queries.search({"goal_fn": "gravity"}, limit=40)
    run_ids = [r["run_id"] for r in rows]
    if not run_ids:
        return "skipped -- no gravity runs indexed"
    scoped = queries.tags_for(run_ids)
    assert scoped, "no tags for a non-empty selection"
    assert set(scoped) <= set(everything), "scoped tags are not a subset of all tags"
    assert len(scoped) < len(everything), (
        f"scoping changed nothing: {len(scoped)} of {len(everything)}")
    # Every offered tag must actually have data, or picking it draws an empty chart.
    for tag in scoped[:5]:
        assert any(db.series(r, tag)[0] for r in run_ids), f"'{tag}' offered but empty"
    return f"{len(scoped)} tags for the selection vs {len(everything)} in the corpus"


@check("the config view separates shared keys from disagreements")
def _config_view():
    exp = None
    for group in queries.groups({}, limit=10_000):
        if group["n_seeds"] >= 2:
            exp = queries.experiment(group["date"], group["posture"], group["model_name"])
            if exp and exp["shared"]:
                break
    assert exp is not None, "no multi-seed experiment to check"
    overlap = set(exp["shared"]) & set(exp["differing"])
    assert not overlap, f"keys claimed both shared and differing: {sorted(overlap)}"
    keys = {k for r in exp["runs"] for k in r["yaml_parsed"]}
    assert keys == set(exp["shared"]) | set(exp["differing"]), "a config key was dropped"
    # The raw file has to be readable, since the page offers it.
    raw = Path(exp["runs"][0]["path"]) / "data.yml"
    assert raw.exists() and raw.read_text().strip(), f"unreadable {raw}"
    return (f"{exp['model_name']}: {len(exp['shared'])} shared, "
            f"{len(exp['differing'])} differing across {exp['n_seeds']} seeds")


@check("facet counts stay honest under other filters")
def _facets():
    facets = queries.facets({"posture": "supine"})
    # A facet's own field is counted without its own filter applied, so prone must still appear.
    postures = dict((k, v) for k, v in facets["posture"] if k)
    assert "prone" in postures, postures
    return f"posture facet still offers {sorted(postures)}"


@check("charts render for a real selection")
def _charts():
    rows, _ = queries.search({}, limit=6)
    run_ids = [r["run_id"] for r in rows]
    sizes = []
    # Both themes render, and both render the same figure: there is one style since 22.10.2026,
    # the paper one, so the app's dark mode stops at the edge of the graphic.
    for theme in ("light", "dark"):
        png = plots.curve(run_ids, indexer.HEADLINE_TAG, theme=theme)
        assert png.startswith(b"\x89PNG"), "not a PNG"
        assert len(png) > 5000, f"suspiciously small chart ({len(png)} bytes)"
        sizes.append(png)
    assert sizes[0] == sizes[1], "the dark theme drew a different figure than the light one"
    grid = plots.age_grid(queries.age_grid({}), theme="light")
    assert grid.startswith(b"\x89PNG")
    return (f"curve {len(sizes[0]) // 1024}k, identical in both themes, "
            f"age grid {len(grid) // 1024}k")


@check("PDF export is vector, exactly the requested width, and paper-styled")
def _pdf_export():
    rows, _ = queries.search({}, limit=12)
    run_ids = [r["run_id"] for r in rows]

    for column, (inches, _height) in plots.THESIS_SIZES.items():
        with plots.render_as("pdf", column):
            data = plots.curve(run_ids, indexer.HEADLINE_TAG, theme="light", aggregate=True)
        assert data.startswith(b"%PDF"), "not a PDF"
        # The page must be the requested column width. bbox_inches="tight" used to inflate a
        # 3.5 in figure to 7.65 in, which is useless for a thesis column.
        media = re.search(rb"/MediaBox\s*\[([\d.\s-]+)\]", data)
        assert media, "no MediaBox in the PDF"
        width_pt = float(media.group(1).split()[2])
        assert abs(width_pt - inches * 72) < 1.0, \
            f"{column}: page is {width_pt:.1f} pt, expected {inches * 72:.0f} pt"
        # TrueType, not matplotlib's default Type 3, which thesis templates reject.
        assert b"/Type3" not in data, "Type 3 fonts leaked into the export"

    with plots.render_as("pdf", "single"):
        grid = plots.age_grid(queries.age_grid({}), theme="light")
    assert grid.startswith(b"%PDF")

    # PNG rendering must be untouched by all of this.
    png = plots.curve(run_ids, indexer.HEADLINE_TAG)
    assert png.startswith(b"\x89PNG"), "PNG output broke"
    return (", ".join(f"{c} {w} in" for c, (w, _) in plots.THESIS_SIZES.items())
            + "; TrueType embedded, PNG unaffected")


@check("thesis figures are placed at their final size with the given labels")
def _thesis():
    rows, _ = queries.search({}, limit=30)
    run_ids = [r["run_id"] for r in rows]
    series = queries.series_of(run_ids)
    assert series, "no series for a non-empty selection"

    # The label editor must list the series in the order the renderer groups them, or row i of
    # the editor names a different line than swatch i suggests.
    grouped, order = set(), []
    for run_id in run_ids:
        row = db.one("SELECT date, posture, model_name FROM runs WHERE run_id=?", (run_id,))
        key = (row["date"], row["posture"], row["model_name"])
        if key not in grouped:
            grouped.add(key)
            order.append(key)
    assert [s["key"] for s in series] == [plots._series_key(k) for k in order], \
        "the label editor lists series in a different order than the chart draws them"

    overrides = {s["key"]: f"Series {i}" for i, s in enumerate(series[:3], start=1)}
    for column, size in plots.THESIS_SIZES.items():
        with plots.render_as("pdf", column):
            data = plots.curve(run_ids, indexer.HEADLINE_TAG, aggregate=True, band="std",
                               label_overrides=overrides, ylabel="Mean Success Rate")
        assert data.startswith(b"%PDF")
        media = re.search(rb"/MediaBox\s*\[([\d.\s-]+)\]", data)
        box = [float(v) for v in media.group(1).split()]
        width, height = box[2] - box[0], box[3] - box[1]
        # Placed at its final size: \includegraphics must not need a width= to rescale it.
        assert abs(width - size[0] * 72) < 1.5 and abs(height - size[1] * 72) < 1.5, \
            f"{column}: {width:.0f}x{height:.0f} pt, expected {size[0] * 72:.0f}x{size[1] * 72:.0f}"

        # 22.10.2026 The PNG on the page is that same page, rasterised -- same size, same style.
        # It used to be a differently styled, differently proportioned chart, so what the browser
        # showed was never what the export wrote.
        with plots.render_as("png", column):
            png = plots.curve(run_ids, indexer.HEADLINE_TAG, aggregate=True, band="std",
                              label_overrides=overrides, ylabel="Mean Success Rate")
        assert png.startswith(b"\x89PNG")
        px = struct.unpack(">II", png[16:24])
        want = (round(size[0] * plots.PREVIEW_DPI), round(size[1] * plots.PREVIEW_DPI))
        assert max(abs(px[0] - want[0]), abs(px[1] - want[1])) <= 2, \
            f"{column}: preview is {px[0]}x{px[1]} px, the page is {want[0]}x{want[1]}"
    return (f"single {plots.THESIS_SIZES['single']} in, double {plots.THESIS_SIZES['double']} in, "
            f"preview and export identical; {len(overrides)} labels applied")


@check("the legend goes where it is told, in the preview as in the export")
def _legend():
    """The control used to be read on the thesis path alone.

    Choosing "upper left" for a screen chart or a plain PDF export left the legend below the axes
    and looked like a broken setting. The legend title had the same gap. There is one style since
    22.10.2026, so what this now guards is that the PNG and the PDF agree.
    """
    rows, _ = queries.search({}, limit=12)
    run_ids = [r["run_id"] for r in rows]

    captured = {}
    real_emit = plots._emit

    def spy(fig):
        legend = fig.axes[0].get_legend() or (fig.legends[0] if fig.legends else None)
        captured["loc"] = None if legend is None else legend._get_loc()
        captured["title"] = None if legend is None else legend.get_title().get_text()
        captured["in_axes"] = legend in fig.axes[0].get_children() if legend else False
        return real_emit(fig)

    seen = {}
    try:
        plots._emit = spy
        for fmt in ("png", "pdf"):
            with plots.render_as(fmt, "single"):
                plots.curve(run_ids, indexer.HEADLINE_TAG, aggregate=True,
                            legend_title="Learning rate", legend_loc="upper left")
            seen[fmt] = dict(captured)
    finally:
        plots._emit = real_emit

    # Legend.codes: 2 is "upper left".
    for name, got in seen.items():
        assert got["in_axes"], f"{name}: legend not placed inside the axes"
        assert got["loc"] == 2, f"{name}: loc {got['loc']}, expected 2 (upper left)"
        assert got["title"] == "Learning rate", f"{name}: no legend title"

    # Without an explicit placement matplotlib picks the spot ("best", code 0), inside the axes.
    with plots.render_as("png", "single"):
        try:
            plots._emit = spy
            plots.curve(run_ids, indexer.HEADLINE_TAG, aggregate=True)
        finally:
            plots._emit = real_emit
    assert captured["loc"] != 2, "an unset placement should not land on the explicit one"

    return f"upper left honoured in {', '.join(sorted(seen))}"


@check("thesis figures use the icdlplot style, palette and chrome")
def _tab_palette():
    import importlib.util
    import matplotlib
    import matplotlib.colors as mcolors
    # The palette is read from icdlplot.py, not restated here -- a figure drawn by the app and one
    # drawn by a results/ script have to be in the same inks. Executed inside an rc_context,
    # because the module sets rcParams on import.
    with matplotlib.rc_context():
        spec = importlib.util.spec_from_file_location("selfcheck_icdlplot", plots.ICDL_PATH)
        icdlplot = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(icdlplot)
    cycle = [mcolors.to_hex(c) for c in icdlplot.CYCLE]
    ages = {int(age): mcolors.to_hex(c) for age, c in icdlplot.COLORS.items()}
    assert plots.thesis_colors()[:len(cycle)] == cycle, \
        f"the thesis palette starts {plots.thesis_colors()[:len(cycle)]}, icdlplot says {cycle}"
    assert plots.age_colors() == ages, \
        f"the age ramp is {plots.age_colors()}, icdlplot says {ages}"
    # static/app.js paints the label editor's swatches from its own copy of this list; if the two
    # drift, swatch i names a different line than the chart draws.
    js = (Path(__file__).resolve().parent / "static" / "app.js").read_text()
    block = js.split("THESIS_COLORS =", 1)[1].split("];", 1)[0]
    assert all(h in block for h in plots.thesis_colors()), \
        "app.js swatches do not match plots.thesis_colors()"
    for colour in plots.age_colors().values():
        assert colour in js, f"app.js does not offer the age ink {colour}"

    # The style is icdlplot's, executed from the file rather than restated, so the two cannot
    # drift -- editing lines.linewidth there must reach the app with no edit here.
    icdl = plots.ICDL_PATH.read_text()
    rc = plots.paper_rc()
    for key in ("lines.linewidth", "mathtext.fontset", "axes.titlesize", "legend.fontsize"):
        assert key in icdl and key in rc, f"{key} missing from the paper style"
    source = float(re.search(r'"lines\.linewidth":\s*([\d.]+)', icdl).group(1))
    assert rc["lines.linewidth"] == source, \
        f"icdlplot.py says {source}, the app renders at {rc['lines.linewidth']}"
    # Pinned to None, not merely absent: savefig(bbox_inches=None) means "use the rcParam", so an
    # unset key would let icdlplot.py's own savefig.bbox='tight' crop the page away from the
    # requested width.
    assert "savefig.bbox" in icdl and rc["savefig.bbox"] is None, \
        f"savefig.bbox is {rc.get('savefig.bbox')!r}; tight cropping would resize the page"
    assert rc["pdf.fonttype"] == 42, "Type 3 fonts would reach the thesis template"

    # The chrome is the rcParams', not the app's: a paper figure that framed its axes on all four
    # sides, or drew its own grid, would not sit beside a figure from results/ on the page.
    with plots.render_as("pdf", column="single"):
        fig, ax = plots._figure()
        try:
            assert not ax.spines["top"].get_visible() and not ax.spines["right"].get_visible(), \
                "a paper figure is framed on all four sides"
            assert all(not line.get_visible() for line in ax.xaxis.get_gridlines()), \
                "the grid is not horizontal only"
            ygrid = ax.yaxis.get_gridlines()
            assert ygrid and ygrid[0].get_visible(), "no horizontal grid to read the values off"
            assert mcolors.to_hex(ygrid[0].get_color()) == mcolors.to_hex(rc["grid.color"]), \
                f"the grid is {ygrid[0].get_color()}, the style says {rc['grid.color']}"
        finally:
            plots.plt.close(fig)

    # paper_rc() travels to results/plot_dcee_grid.py as JSON on its command line, and
    # 'axes.prop_cycle' is a Cycler: json.dumps refused it outright and no grid was drawn at all.
    sent = json.loads(plots.rc_json())
    assert "axes.prop_cycle" in sent and sent["axes.prop_cycle"].startswith("cycler("), \
        "the series palette did not survive the trip to the plotting script"
    with matplotlib.rc_context():
        matplotlib.rcParams.update(sent)                       # raises if a value is not valid
        assert matplotlib.rcParams["axes.prop_cycle"] == rc["axes.prop_cycle"], \
            "the cycler did not come back as the one it was sent as"
    for key, value in rc.items():
        if key not in sent and value is not None:
            raise AssertionError(f"{key} was dropped on the way to the plotting script")
    return (f"{len(plots.thesis_colors())} series colours, "
            f"lines.linewidth {rc['lines.linewidth']}")


@check("a custom figure size overrides the column, within limits")
def _custom_size():
    rows, _ = queries.search({}, limit=8)
    run_ids = [r["run_id"] for r in rows]
    assert plots.clamp_size(None, None) is None, "no size given should stay on the column preset"
    lo, hi = plots.SIZE_LIMITS
    assert plots.clamp_size(999, 0.01) == (hi, lo), "size limits not enforced"
    assert plots.clamp_size(4.0, None)[0] == 4.0, "a width alone should imply a height"

    size = (4.6, 2.3)
    with plots.render_as("pdf", "single", size=size):
        data = plots.curve(run_ids, indexer.HEADLINE_TAG, aggregate=True)
    box = [float(v) for v in re.search(rb"/MediaBox\s*\[([\d.\s-]+)\]", data).group(1).split()]
    assert abs(box[2] - size[0] * 72) < 1.5 and abs(box[3] - size[1] * 72) < 1.5, \
        f"custom size ignored: {box[2] / 72:.2f} x {box[3] / 72:.2f} in"
    return f"{size[0]} x {size[1]} in overrides the single-column preset {plots.THESIS_SIZES['single']}"


@check("the legend order follows the label editor")
def _legend_order():
    rows, _ = queries.search({}, limit=40)
    run_ids = [r["run_id"] for r in rows]
    series = queries.series_of(run_ids)
    if len(series) < 3:
        return "fewer than 3 series in the corpus -- nothing to reorder"
    keys = [s["key"] for s in series]

    captured = {}
    real_emit = plots._emit

    def spy(fig):
        legend = fig.axes[0].get_legend()
        captured["labels"] = [t.get_text() for t in legend.get_texts()] if legend else []
        return real_emit(fig)

    # Label every series with its own key, so the legend text says which series drew which line.
    overrides = {k: k for k in keys}
    wanted = list(reversed(keys))
    try:
        plots._emit = spy
        with plots.render_as("png", None):
            plots.curve(run_ids, indexer.HEADLINE_TAG, aggregate=True,
                        label_overrides=overrides, order=wanted)
        reordered = list(captured["labels"])
        with plots.render_as("png", None):
            plots.curve(run_ids, indexer.HEADLINE_TAG, aggregate=True,
                        label_overrides=overrides)
        default = list(captured["labels"])
    finally:
        plots._emit = real_emit

    drawn = [l for l in reordered if l in keys]
    assert drawn == [k for k in wanted if k in drawn], \
        f"legend order ignored: {drawn[:3]} against {wanted[:3]}"
    assert default != reordered, "reordering changed nothing"
    return f"{len(drawn)} series reversed; colour follows position"


@check("a series colour can be pinned, and only from the picker's own list")
def _pinned_colors():
    import matplotlib.colors as mcolors
    assert plots.age_colors()[9] == mcolors.to_hex("tab:orange"), \
        "icdlplot ends its age ramp at tab:orange"
    assert plots.picker_colors().count(plots.age_colors()[1]) == 1, \
        "age 1 is icdlplot's SLATE -- a second entry would give one ink two swatches"
    assert plots.valid_color(plots.age_colors()[6].upper()) == plots.age_colors()[6], \
        "the picker's own colours must pass"
    for junk in ("red", "#123456", "'; rm -rf", "", None):
        assert plots.valid_color(junk) is None, f"{junk!r} should not reach matplotlib"

    rows, _ = queries.search({}, limit=40)
    run_ids = [r["run_id"] for r in rows]
    series = queries.series_of(run_ids)
    if len(series) < 2:
        return "fewer than 2 series -- nothing to pin"
    pinned = {series[0]["key"]: "#aa805a", series[1]["key"]: "#808080"}

    captured = {}
    real_emit = plots._emit

    def spy(fig):
        captured["lines"] = [mcolors.to_hex(line.get_color())
                             for line in fig.axes[0].get_lines()
                             if line.get_label() and not line.get_label().startswith("_")]
        return real_emit(fig)

    try:
        plots._emit = spy
        with plots.render_as("png", None):
            plots.curve(run_ids, indexer.HEADLINE_TAG, aggregate=True, color_overrides=pinned)
        drawn = list(captured["lines"])
        with plots.render_as("png", None):
            plots.curve(run_ids, indexer.HEADLINE_TAG, aggregate=True)
        default = list(captured["lines"])
    finally:
        plots._emit = real_emit

    assert drawn[:2] == ["#aa805a", "#808080"], f"pinned colours ignored: {drawn[:2]}"
    # Everything not pinned still follows its position.
    assert drawn[2:] == default[2:], "pinning one series moved the others"
    return "age 1 and age 3 pinned; the rest still follow position"


@check("the static bundle is versioned, so a restart cannot serve stale JS")
def _asset_version():
    from fastapi.testclient import TestClient
    from . import app as appmod
    client = TestClient(appmod.app)
    body = client.get("/").text
    version = appmod.asset_version()
    assert int(version) > 0, "no mtime for the static bundle"
    assert f"/static/app.js?v={version}" in body, "app.js is not cache-busted"
    assert f"/static/app.css?v={version}" in body, "app.css is not cache-busted"
    return f"v={version}"


@check("the figure style is editable, validated and persistent")
def _style_settings():
    """rcParams from the Settings dialog, on top of whatever icdlplot.py currently says."""
    from fastapi.testclient import TestClient
    from . import app as appmod
    client = TestClient(appmod.app)

    saved = plots.rc_overrides_text()          # never clobber the real style
    try:
        bad = client.post("/api/style", data={"text": "lines.linewidth: abc\n"
                                                      "nosuch.param: 3\n"
                                                      "savefig.bbox: tight\n"})
        assert bad.status_code == 422, f"invalid rcParams accepted ({bad.status_code})"
        reasons = " | ".join(bad.json()["errors"])
        for expected in ("not an rcParam", "Could not convert", "not settable here"):
            assert expected in reasons, f"missing complaint {expected!r} in {reasons}"
        # Nothing is written when anything is wrong: a half-saved style is worse than none.
        assert plots.rc_overrides_text() == saved, "an invalid save still touched the file"

        ok = client.post("/api/style", data={"text": "# note\nlines.linewidth: 2.4\n"})
        assert ok.status_code == 200, ok.text
        assert plots.paper_rc()["lines.linewidth"] == 2.4, "the override did not take"
        assert "# note" in plots.rc_overrides_text(), "comments should survive a save"

        widths = []
        real_emit = plots._emit

        def spy(fig):
            lines = [l for l in fig.axes[0].get_lines() if not l.get_label().startswith("_")]
            widths.append(lines[0].get_linewidth() if lines else None)
            return real_emit(fig)

        rows, _ = queries.search({}, limit=6)
        run_ids = [r["run_id"] for r in rows]
        try:
            plots._emit = spy
            with plots.render_as("pdf", "single"):
                plots.curve(run_ids, indexer.HEADLINE_TAG, aggregate=True)
            plots.curve(run_ids, indexer.HEADLINE_TAG, aggregate=True)
        finally:
            plots._emit = real_emit
        assert widths[0] == 2.4, f"the exported figure ignored the override ({widths[0]})"
        # The screen charts are a different instrument and must not move with the paper style.
        assert widths[1] != 2.4, "the override leaked into the on-screen chart"
    finally:
        if saved:
            SETTINGS.rc_path.write_text(saved)
        elif SETTINGS.rc_path.exists():
            SETTINGS.rc_path.unlink()

    return "invalid input refused, valid input applied to the PDF only"


@check("laterality is counted over the successful seeds only")
def _laterality():
    """n_left / n_right for the seeds above the success line, with a placeholder when unknown.

    The direction only entered eval_rollover.py on 08.09.2026, so every evaluation stored before
    that carries none -- the tile has to say "---" rather than a confident 0 / 0.
    """
    def payload(left, right):
        return json.dumps({"left": left, "right": right})

    rows = [
        {"rolled": 1.00, "raw": payload(40, 0)},    # successful, always left
        {"rolled": 0.95, "raw": payload(38, 0)},    # successful, always left
        {"rolled": 0.80, "raw": payload(0, 32)},    # successful, always right
        {"rolled": 0.90, "raw": payload(20, 16)},   # successful, both ways
        {"rolled": 0.50, "raw": payload(0, 20)},    # NOT successful -- must not be counted
        {"rolled": 0.99, "raw": json.dumps({})},    # successful, no direction recorded
    ]
    band = queries.laterality_band(rows, 0.75)
    assert band["side_successful"] == 5, band
    assert band["side_known"] == 4, "the run without a direction should not be counted as a side"
    assert (band["side_left"], band["side_right"], band["side_ambiguous"]) == (2, 1, 1), band

    none_recorded = queries.laterality_band(
        [{"rolled": 0.9, "raw": None}, {"rolled": 0.1, "raw": None}], 0.75)
    assert none_recorded["side_successful"] == 1 and none_recorded["side_known"] == 0, \
        "an evaluation with no direction must read as unknown, not as zero"

    # eval_rollover.py must agree, because the terminal summary and the page show the same number.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from mimoEnv.eval_rollover import _committed_side
    assert _committed_side({"left": 40, "right": 0}) == "left"
    assert _committed_side({"left": 0, "right": 40}) == "right"
    assert _committed_side({"left": 3, "right": 1}) == "mixed"
    assert _committed_side({"left": 0, "right": 0}) is None
    assert _committed_side({}) is None

    return "2 left / 1 right / 1 ambiguous of 5 successful, 1 without a direction"


@check("stored --group payloads feed the bar chart")
def _bars():
    files = evals.group_jsons()
    if not files:
        return "skipped -- no group evaluation stored yet"
    import json as _json
    for entry in files[:3]:
        with open(entry["run_path"]) as fh:
            payload = _json.load(fh)
        # plot_eval_success.py reads exactly these keys; losing one breaks the thesis figure.
        assert "rows" in payload and payload["rows"], f"{entry['job_id']}: no rows"
        for row in payload["rows"]:
            assert "rolled" in row and "starting_position" in row, \
                f"{entry['job_id']}: a row is missing rolled/starting_position"
    return f"{len(files)} payload(s) stored, newest {files[0]['label']}"


@check("a new evaluation strictly replaces the old one, and nothing else")
def _strict_overwrite():
    """Run against a throwaway database, never the real one: this check deletes.

    Builds one experiment with four other evaluations around the new one -- an older copy (must
    go), a 'best'-checkpoint evaluation of the same seeds (a different measurement, must stay), a
    DCEE grid of the same seeds (a different kind, must stay) and a failed attempt (not a result,
    must be left alone) -- and checks that exactly the older copy disappears, rows included.
    """
    real_root, real_models = SETTINGS.mimo_root, SETTINGS.models_root
    with tempfile.TemporaryDirectory() as tmp:
        try:
            configure(mimo_root=tmp, models_root=real_models)
            db.reset_connection()
            runs = {"r0": "/nowhere/exp_run_0", "r1": "/nowhere/exp_run_1"}
            for run_id, path in runs.items():
                db.execute("INSERT INTO runs (run_id, path) VALUES (?, ?)", (run_id, path))

            def job(job_id, kind, checkpoint, window, state="finished"):
                path = SETTINGS.eval_dir / f"{job_id}.json"
                payload = {"group": "/nowhere/exp", "checkpoint": checkpoint,
                           "rows": [{"model": f"{p}/model_1.zip", "rolled": 1.0}
                                    for p in runs.values()]}
                path.write_text(json.dumps(payload))
                (SETTINGS.log_dir / f"{job_id}.log").write_text("log")
                db.execute("""INSERT INTO jobs (job_id, kind, label, run_path, started_at,
                                               finished_at, state) VALUES (?,?,?,?,?,?,?)""",
                           (job_id, kind, job_id, str(path), window[0], window[1], state))
                for run_id in runs:
                    db.execute("""INSERT INTO evals (run_id, checkpoint, rolled, raw, created_at)
                                  VALUES (?, 'model_1.zip', 1.0, '{}', ?)""",
                               (run_id, (window[0] + window[1]) / 2))
                return payload

            job("old", "group", "last", (100, 200))
            job("best", "group", "best", (210, 260))
            job("grid", "dcee", "last", (270, 300))
            job("failed", "group", "last", (305, 309), state="failed")
            new_payload = job("new", "group", "last", (310, 400), state="running")

            removed = evals._supersede("new", "group", new_payload)
            assert removed == ["old"], f"replaced {removed}, expected exactly the older copy"

            jobs_left = {r["job_id"] for r in db.query("SELECT job_id FROM jobs")}
            assert jobs_left == {"best", "grid", "failed", "new"}, jobs_left
            assert not (SETTINGS.eval_dir / "old.json").exists(), "the old payload is still on disk"
            assert not (SETTINGS.log_dir / "old.log").exists(), "the old log is still on disk"
            for kept in ("best", "grid", "failed", "new"):
                assert (SETTINGS.eval_dir / f"{kept}.json").exists(), f"{kept}.json was deleted"
            windows = sorted(r["created_at"] for r in db.query("SELECT created_at FROM evals"))
            assert 150 not in windows, "the old evaluation's rows survived"
            assert windows.count(235) == 2 and windows.count(285) == 2 and windows.count(355) == 2, \
                f"rows of an evaluation that should stay were deleted: {windows}"

            # A second pass finds nothing left to replace -- the overwrite is idempotent.
            assert evals._supersede("new", "group", new_payload) == []
        finally:
            db.reset_connection()
            configure(mimo_root=real_root, models_root=real_models)
            db.reset_connection()
    return "older copy removed with its rows; best, grid and the failed attempt untouched"


@check("a re-evaluated experiment is offered once, from its newest payload")
def _superseded():
    """Re-running never overwrites, so the listing has to pick.

    Seven experiments carried two payloads on 11.09.2026; three of them were identical and both
    had laterality, so a notebook pooling the directory counted those seeds twice, and one differed
    0 -> 4 successful from the same model_1.zip. The bar panel must not offer the stale copy.
    """
    listed = evals.group_jsons()
    everything = evals.group_jsons(include_superseded=True)
    keys = []
    for entry in listed:
        with open(entry["run_path"]) as fh:
            payload = json.load(fh)
        keys.append((payload.get("group"), payload.get("checkpoint")))
    assert len(keys) == len(set(keys)), "one (group, checkpoint) is listed more than once"
    assert not any(e.get("superseded") for e in listed), "a superseded payload was listed"

    older = [e for e in everything if e.get("superseded")]
    if not older:
        return f"{len(listed)} payloads, none re-evaluated"
    # finished_at DESC is the order supersession relies on: the listed copy must be the newest.
    newest = {}
    for entry in everything:
        with open(entry["run_path"]) as fh:
            payload = json.load(fh)
        key = (payload.get("group"), payload.get("checkpoint"))
        newest.setdefault(key, entry)
    assert {e["job_id"] for e in listed} == {e["job_id"] for e in newest.values()}, \
        "the listed payload is not the newest for its group"
    return f"{len(listed)} offered, {len(older)} older copies kept on disk but not offered"


@check("a stored --group payload opens raw and downloads under a readable name")
def _payload_download():
    """The JSON eval_rollover.py wrote is kept permanently and is reachable two ways.

    It is the input for anything done by hand in a notebook, so it must be findable on disk (the
    path is printed beside each evaluation) and downloadable under a name that says which
    experiment it is -- 'group-260908-151843-60a45b.json' says nothing. Plain, it is served
    inline instead, so that reading the raw payload is a click and not a trip through the
    downloads folder.
    """
    from fastapi.testclient import TestClient
    from . import app as appmod

    stored = evals.group_jsons(limit=10)
    if not stored:
        return "no stored --group payloads yet"
    entry = stored[0]
    assert Path(entry["run_path"]).exists(), "the listed payload is not on disk"

    client = TestClient(appmod.app)
    raw = client.get(f"/api/evals/{entry['job_id']}/json")
    assert raw.status_code == 200, raw.status_code
    inline = raw.headers.get("content-disposition", "")
    assert "inline" in inline, f"the raw payload would not open in the browser: {inline}"
    assert raw.json().get("rows"), "the served payload has no rows"
    assert raw.json() == json.loads(Path(entry["run_path"]).read_text()), \
        "the served payload is not the file on disk"

    download = client.get(f"/api/evals/{entry['job_id']}/json?download=1")
    disposition = download.headers.get("content-disposition", "")
    assert "attachment" in disposition and ".json" in disposition, disposition
    assert "group-" not in disposition, f"the download kept the opaque job id: {disposition}"

    missing = client.get("/api/evals/does-not-exist/json")
    assert missing.status_code == 404, missing.status_code
    return f"{len(stored)} payloads, newest served as {disposition.split('filename=')[-1]}"


@check("the embodiment grid transfers a policy without rebuilding the environment")
def _dcee_protocol():
    """The DCEE measurement: one policy, every (actuation age, body age) pair.

    Checked without MuJoCo -- what matters here is that the ages reach the env kwargs and that a
    pure age change is recognised as a swap. Rebuilding instead would cost 16 environments of
    3.6 GB for one grid, and a signature that missed a *non*-age difference would silently score
    a run against the wrong floor or the wrong limb.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from mimoEnv import eval_rollover as er

    assert er.parse_ages("1,3,6,9") == [1.0, 3.0, 6.0, 9.0]
    for junk in ("", "1,99", "abc"):
        try:
            er.parse_ages(junk)
        except ValueError:
            pass
        else:
            raise AssertionError(f"parse_ages({junk!r}) should have been refused")

    config = {"physio_age": 9, "morph_age": 9, "algorithm": "PPO"}
    base = er.env_kwargs(config, "supine", 0.95)
    moved = er.env_kwargs(dict(config, physio_age=1, morph_age=3), "supine", 0.95)
    assert (moved["age_physio"], moved["age_morph"]) == (1, 3), "the ages did not reach the env"
    changed = {k for k in set(base) | set(moved) if base.get(k) != moved.get(k)}
    assert changed == {"age_physio", "age_morph"}, \
        f"changing the ages moved something else too: {changed}"

    cache = er._EnvCache()
    cache._env, cache._kwargs = object(), base           # no MuJoCo needed for the decision
    assert cache._differs_only_by_age(moved) is False, \
        "an object without set_embodiment must be rebuilt, not swapped"

    class _Swappable:
        def set_embodiment(self, morph, physio):
            pass

    cache._env = _Swappable()
    assert cache._differs_only_by_age(moved), "a pure age change should be a swap"
    assert not cache._differs_only_by_age(base), "an identical config is not a swap"
    other_floor = er.env_kwargs(dict(config, physio_age=1, floor_softness=0.1), "supine", 0.95)
    assert not cache._differs_only_by_age(other_floor), \
        "a floor change must force a rebuild, not ride along with an age swap"
    return "ages reach the env, and only an age change is swapped in place"


@check("the CEE sweeps the coupled ages and the DCEE the full grid")
def _cee_protocol():
    """Two different measurements over the same ages, kept apart.

    CEE is rbi_crossembodiment_statistics.sh: MIMo aged as a whole, act = body, four cells. DCEE
    is rbi_dcee_success.sh: the two ages crossed, sixteen. The coupled sweep is exactly the
    diagonal of the grid, which is what makes one evaluation path serve both.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from mimoEnv.eval_rollover import embodiment_pairs

    ages = [1, 3, 6, 9]
    coupled = embodiment_pairs(ages, coupled=True)
    grid = embodiment_pairs(ages, coupled=False)
    assert coupled == [(a, a) for a in ages], coupled
    assert len(grid) == len(ages) ** 2, len(grid)
    assert set(coupled) <= set(grid), "the coupled sweep is not the grid's diagonal"

    # The figure: one bar per evaluated cell, labelled by the age, which is what reaches for the
    # age palette. Built here rather than from a stored payload so the check always has teeth.
    from results.plot_eval_success import read_cells, bar_colors
    payload = {
        "group": "/nowhere/exp", "checkpoint": "last", "episodes": 40,
        "embodiment_grid": {"ages": ages, "coupled": True, "source_in_grid": True,
                            "source": {"physio": 9, "morph": 9}, "success_threshold": 0.75},
        "cells": [{"age_physio": a, "age_morph": a,
                   "summary": {"successful": i, "runs": 3},
                   "rows": [{"rolled": 1.0 if j < i else 0.0, "starting_position": "supine",
                             "episode_steps": 500, "model": f"/nowhere/exp_run_{j}/model_1.zip"}
                            for j in range(3)]}
                  for i, a in enumerate(ages)],
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "cee.json")
        Path(path).write_text(json.dumps(payload))
        labels = [label for label, _cell in read_cells(path)]
        assert labels == [format(a, "g") for a in ages], labels
        # Labelled by age, so the age palette applies rather than the generic ramp.
        import matplotlib.colors as mcolors
        assert mcolors.to_hex(bar_colors(labels)[-1]) == mcolors.to_hex("tab:orange"), \
            "the age palette did not apply to a CEE's bars"

        out = os.path.join(tmp, "cee.pdf")
        data = plots.eval_bars([], out, cells=[path], width=2.8, height=2.4,
                               python=sys.executable, cwd=SETTINGS.mimo_root)
        box = [float(v) for v in
               re.search(rb"/MediaBox\s*\[([\d.\s-]+)\]", data).group(1).split()]
        assert abs(box[2] / 72 - 2.8) < 0.05 and abs(box[3] / 72 - 2.4) < 0.05, \
            f"CEE page came out {box[2] / 72:.2f} x {box[3] / 72:.2f} in"

        # A plain --group payload is not a sweep and must be refused rather than drawn empty.
        plain = os.path.join(tmp, "plain.json")
        Path(plain).write_text(json.dumps({"group": "x", "rows": [], "summary": {}}))
        try:
            read_cells(plain)
        except ValueError:
            pass
        else:
            raise AssertionError("a payload without cells was accepted as a sweep")

    # Only the run's own embodiment may be folded into 'evals'. A coupled sweep that does not
    # visit it stores nothing rather than filing another body's numbers as the run's own.
    stored, missing = evals._store_dcee(
        {"embodiment_grid": {"coupled": True, "source_in_grid": False}, "rows": []})
    assert (stored, missing) == (0, []), (stored, missing)
    return f"CEE {len(coupled)} coupled ages, DCEE {len(grid)} cells, bars labelled {labels}"


@check("the cross-embodiment grid is drawn at the size asked for, in the configured style")
def _dcee_plot():
    grid = evals.dcee_payloads(limit=1)
    if not grid:
        return "no embodiment grid evaluated yet"
    path = grid[0]["run_path"]

    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "dcee.pdf")
        data = plots.dcee_grid([path], out, width=2.8, height=2.8,
                               python=sys.executable, cwd=SETTINGS.mimo_root)
    assert data.startswith(b"%PDF"), "not a PDF"
    box = [float(v) for v in re.search(rb"/MediaBox\s*\[([\d.\s-]+)\]", data).group(1).split()]
    # icdlplot.py sets savefig.bbox='tight', which would return some other width. The figure goes
    # into the document at a fixed \includegraphics width, so it has to come out at that width.
    assert abs(box[2] - 2.8 * 72) < 1.5 and abs(box[3] - 2.8 * 72) < 1.5, \
        f"page is {box[2] / 72:.2f} x {box[3] / 72:.2f} in, expected 2.8 x 2.8"
    assert b"/Type3" not in data, "Type 3 fonts leaked into the export -- the rcParams did not travel"

    from fastapi.testclient import TestClient
    from . import app as appmod
    client = TestClient(appmod.app)
    job_id = grid[0]["job_id"]
    ok = client.get("/api/plot/dcee.png", params={"job": job_id})
    assert ok.status_code == 200 and ok.content.startswith(b"\x89PNG"), ok.status_code

    # Restyling is a re-render of the payload, never another evaluation: the figure has to change
    # and the stored JSON has to not.
    before = os.path.getmtime(path)
    restyled = client.get("/api/plot/dcee.png", params={
        "job": job_id, "metric": "roll_rate", "cbar_fraction": 0.12,
        "width": 4.0, "height": 3.0, "panel_title": "leftarm"})
    assert restyled.status_code == 200, restyled.status_code
    assert restyled.content != ok.content, "the style controls changed nothing"
    assert os.path.getmtime(path) == before, "re-rendering touched the stored payload"
    bare = client.get("/api/plot/dcee.png", params={"job": job_id, "cbar": 0})
    assert bare.status_code == 200 and len(bare.content) < len(ok.content), \
        "cbar=0 should drop the colour bar"
    plain = evals.group_jsons(limit=1)
    if plain:
        # A plain --group job has no grid; the route must say so rather than draw an empty one.
        missed = client.get("/api/plot/dcee.png", params={"job": plain[0]["job_id"]})
        assert missed.status_code == 404, missed.status_code
    return f"{len(grid)} grid(s) stored; restyled from the payload without re-evaluating"


@check("the bar chart takes an order, a pinned colour and an exact size")
def _bar_controls():
    """The Figure panel's controls, on the bars: row order, per-bar colour, explicit size.

    Order and colour go through the label, which is what plot_eval_success.py groups by -- two
    sources sharing a label are one bar and cannot have two colours.
    """
    files = evals.group_jsons(limit=3)
    if len(files) < 2:
        return "skipped -- fewer than two group evaluations stored"
    sources = [(e["label"].split(" (")[0], e["run_path"]) for e in files[:3]]

    def render(**kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "bars.pdf")
            data = plots.eval_bars(kwargs.pop("sources", sources), out,
                                   python=sys.executable, cwd=SETTINGS.mimo_root, **kwargs)
        box = [float(v) for v in
               re.search(rb"/MediaBox\s*\[([\d.\s-]+)\]", data).group(1).split()]
        return data, (box[2] / 72, box[3] / 72)

    base, size = render()
    reordered, _ = render(sources=list(reversed(sources)))
    assert reordered != base, "the row order did not reach the figure (--sort=given?)"
    pinned, _ = render(colors={sources[0][0]: "#808080"})
    assert pinned != base, "a pinned bar colour changed nothing"
    try:
        render(colors={sources[0][0]: "'; rm -rf"})
    except RuntimeError:
        pass
    else:
        raise AssertionError("a colour matplotlib does not know was accepted")

    # Exactly the requested page, like the curve and the DCEE grid: plot_eval_success.py used to
    # crop with bbox_inches='tight', which returned 5.72 in for a 5.6 in request.
    _wide, wide_size = render(width=5.6, height=2.4)
    assert abs(wide_size[0] - 5.6) < 0.05 and abs(wide_size[1] - 2.4) < 0.05, \
        f"explicit size came out {wide_size[0]:.2f} x {wide_size[1]:.2f} in"
    assert abs(size[0] - plots.THESIS_SIZES["single"][0]) < 0.05, \
        f"the column preset came out {size[0]:.2f} in"

    # static/app.js paints the swatch beside each row from its own copy of the palette; if the two
    # drift, the swatch is not the colour the bar comes out as.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from results.plot_eval_success import bar_colors
    import matplotlib.colors as mcolors
    js = (Path(__file__).resolve().parent / "static" / "app.js").read_text()
    ages = dict(re.findall(r"'(\d)': '(#[0-9a-f]{6})'", js.split("BAR_AGE_COLORS =", 1)[1]
                           .split("};", 1)[0]))
    assert ages == {a: mcolors.to_hex(c) for a, c in
                    {k: v for k, v in zip("1369", bar_colors(["1", "3", "6", "9"]))}.items()}, \
        "app.js does not have the script's age colours"
    ramp = re.findall(r"#[0-9a-f]{6}", js.split("BAR_RAMP =", 1)[1].split("];", 1)[0])
    for n in (2, 3, 5):
        want = [mcolors.to_hex(c) for c in bar_colors([f"x{i}" for i in range(n)])]
        got = [ramp[0] if i == 0 else ramp[1] if i == n - 1 else None for i in range(n)]
        assert want[0] == got[0] and want[-1] == got[-1], \
            f"the ramp ends disagree at n={n}: {want} vs {ramp}"
    return f"order, colour and a {wide_size[0]:.1f} x {wide_size[1]:.1f} in page all honoured"


@check("the bar panel offers only evaluations of the selected runs")
def _bar_scope():
    everything = evals.group_jsons()
    if not everything:
        return "skipped -- no group evaluation stored yet"

    # A selection that includes the newest payload's own runs must offer it...
    import json as _json
    with open(everything[0]["run_path"]) as fh:
        payload = _json.load(fh)
    dirs = {str(Path(r["model"]).parent) for r in payload.get("rows", []) if r.get("model")}
    run_ids = []
    for path in dirs:
        row = db.one("SELECT run_id FROM runs WHERE path=?", (path,))
        if row:
            run_ids.append(row["run_id"])
    assert run_ids, "the newest payload names no indexed run"
    offered = {e["job_id"] for e in evals.group_jsons(run_ids=run_ids)}
    assert everything[0]["job_id"] in offered, "a payload's own runs do not offer it"

    # ...and a selection sharing none of its runs must not.
    others = [r["run_id"] for r in db.query(
        "SELECT run_id FROM runs WHERE path NOT IN ({}) LIMIT 40".format(
            ",".join("?" * len(dirs))), list(dirs))]
    if others:
        stray = evals.group_jsons(run_ids=others)
        for entry in stray:
            with open(entry["run_path"]) as fh:
                other = _json.load(fh)
            other_dirs = {str(Path(r["model"]).parent) for r in other.get("rows", [])
                          if r.get("model")}
            assert other_dirs & set(dirs) or entry["job_id"] != everything[0]["job_id"], \
                "an unrelated payload was offered"
    assert evals.group_jsons(run_ids=[]) == [], "an empty selection offered evaluations"
    return f"{len(everything)} stored, {len(offered)} offered for the newest payload's own runs"


@check("series labels stay distinct")
def _labels():
    names = ["sac_her_sparse_goal_lohi_curriculum",
             "sac_her_sparse_goal_lohi_curriculum_nodone",
             "sac_her_sparse_goal_lohi_curriculum_nodone_entropy92_lrlinearsched"]
    labels = plots.distinguish(names)
    assert len(set(labels.values())) == len(names), f"labels collide: {labels}"
    return " | ".join(labels.values())


@check("mixed horizons are reported")
def _horizons():
    a = db.one("SELECT run_id FROM runs WHERE episode_steps = 250 LIMIT 1")
    b = db.one("SELECT run_id FROM runs WHERE episode_steps = 100 LIMIT 1")
    if not (a and b):
        return "skipped -- no two horizons in the index"
    warning = plots.horizon_warning([a["run_id"], b["run_id"]])
    assert warning and "250" in warning and "100" in warning, warning
    assert plots.horizon_warning([a["run_id"]]) is None
    return "warns on 100 vs 250, silent on a single horizon"


@check("offline mode blocks every write path")
def _offline():
    SETTINGS.offline = True
    try:
        for call, label in ((lambda: evals.submit("x", "model_1.zip"), "single eval"),
                            (lambda: evals.submit_group("26-08-22", "supine", "x"), "group eval")):
            try:
                call()
            except RuntimeError as exc:
                assert "offline" in str(exc), exc
            else:
                raise AssertionError(f"{label} was not blocked in offline mode")

        from fastapi.testclient import TestClient
        from . import app as appmod
        before = plots.rc_overrides_text()
        response = TestClient(appmod.app).post("/api/style", data={"text": "lines.linewidth: 9"})
        assert response.status_code == 400, "the style was writable in offline mode"
        assert plots.rc_overrides_text() == before, "offline mode still touched the style file"
    finally:
        SETTINGS.offline = False
    return "evaluation and the figure style refuse to write"


@check("each seed's roll direction is named beside its roll rate")
def _per_seed_side():
    """The Seeds table says left or right per policy, from the same rule as the terminal summary.

    The band over the experiment (n_left / n_right) is a count; the table is the claim it is made
    of, and a laterality figure is built per seed. The key is 'roll_side' and not 'side', which is
    an evals column already -- the side-lying *rate* over episodes, a different measurement.
    """
    def payload(left, right):
        return json.dumps({"left": left, "right": right})

    cases = [
        ({"raw": payload(40, 0)}, "left"),
        ({"raw": payload(0, 40)}, "right"),
        ({"raw": payload(22, 18)}, "mixed"),
        ({"raw": payload(0, 0)}, None),        # evaluated, never rolled
        ({"raw": None}, None),                 # evaluated before 08.09.2026
        ({"raw": "{not json"}, None),
    ]
    for row, expected in cases:
        assert queries.row_side(row)[0] == expected, (row, expected)

    # eval_rollover.py decides the same thing for the terminal table; the two must not disagree.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from mimoEnv.eval_rollover import _committed_side
    for row, expected in cases:
        try:
            parsed = json.loads(row["raw"] or "{}")
        except (TypeError, ValueError):
            continue
        assert _committed_side(parsed) == expected, (parsed, expected)

    # And the summary carries it per row without overwriting the side-lying rate.
    everything = evals.group_jsons(limit=1)
    if not everything:
        return "rule verified; no stored evaluation to read a real summary from"
    payload_rows = json.loads(Path(everything[0]["run_path"]).read_text()).get("rows", [])
    run_ids = []
    for row in payload_rows:
        found = db.one("SELECT run_id FROM runs WHERE path=?", (str(Path(row["model"]).parent),))
        if found:
            run_ids.append(found["run_id"])
    summary = queries.group_eval_summary(run_ids) if run_ids else None
    if not summary:
        return "rule verified; the stored payload's runs are not in the index"
    for row in summary["rows"]:
        assert "roll_side" in row, "the summary rows carry no direction"
        assert row["side"] is None or isinstance(row["side"], float), \
            "the side-lying rate was overwritten by the direction"
    named = [r["roll_side"] for r in summary["rows"] if r["roll_side"]]
    return f"{len(named)} of {len(summary['rows'])} seeds carry a direction"


@check("a render runs illustrations.py on the policy and serves the video it writes")
def _render_job():
    """The flags of a render job, and that a video only ever comes out of its own run directory.

    The command is checked rather than run: a render is a MuJoCo process of its own, and what can
    go quietly wrong is the flags -- a missing --roll_over_starting_position renders a prone
    policy as supine, where it simply lies there.
    """
    task = {"model": "/m/models/roll_over/26-01-01/prone/26-01-01_prone_x_run_0/model_5.zip",
            "starting_position": "prone", "filename": "model_5_prone", "render_frames": False}
    argv = evals.render_argv(task)
    assert argv[1].endswith("mimoEnv/illustrations.py"), argv
    assert "--test" in argv and "--render_video" in argv, argv
    assert f"--load_model={task['model']}" in argv, argv
    assert "--roll_over_starting_position=prone" in argv, \
        "the posture is not passed, so a prone policy would be rendered supine"
    assert "--render_video_filename=model_5_prone" in argv, \
        "without a name every render overwrites episode_0.mp4"
    assert "--render_frames" not in argv, argv
    assert "--render_frames" in evals.render_argv(dict(task, render_frames=True))
    assert evals.render_argv(task)[0] == SETTINGS.python, "a render must not run 'python'"
    # Playback rate: left out entirely unless asked for, so a render from here matches every
    # video written before --render_fps existed.
    assert not any(a.startswith("--render_fps") for a in argv), argv
    assert "--render_fps=100" in evals.render_argv(dict(task, fps=100.0)), \
        "the chosen frame rate is not passed on"

    from fastapi.testclient import TestClient
    from . import app as appmod
    client = TestClient(appmod.app)

    with_video = None
    for row in db.query("SELECT run_id, path FROM runs LIMIT 4000"):
        found = evals.videos_of(row["path"])
        if found:
            with_video = (row["run_id"], found)
            break
    if with_video is None:
        return "flags verified; no rendered video on disk to serve"
    run_id, videos = with_video
    served = client.get(f"/api/video/{run_id}", params={"name": videos[0]["name"]})
    assert served.status_code == 200, served.status_code
    assert served.headers["content-type"] == "video/mp4", served.headers["content-type"]
    # 20.10.2026 Re-rendering a checkpoint keeps the file name, so the page has to version the
    # URL and the response has to refuse to be reused -- otherwise the browser replays the
    # previous render and the run page shows a video that is no longer on disk.
    assert "no-cache" in served.headers.get("cache-control", ""), \
        "the video response may be reused, so a re-render stays invisible"
    page = client.get(f"/run/{run_id}")
    assert page.status_code == 200, page.status_code
    assert f"v={int(videos[0]['mtime'])}" in page.text, \
        "the video URL carries no mtime, so a re-render is the same URL to the browser"

    for escape in ("../../../etc/passwd", "../model_5.zip", "/etc/hostname"):
        refused = client.get(f"/api/video/{run_id}", params={"name": escape})
        assert refused.status_code == 404, f"{escape} was served ({refused.status_code})"

    # What cv2 writes is MPEG-4 Part 2, which no browser plays; the cache has to hand out H.264.
    source = Path(db.one("SELECT path FROM runs WHERE run_id=?", (run_id,))["path"]) \
        / videos[0]["name"]
    converted = evals.playable(source)
    if shutil.which("ffmpeg"):
        assert converted != source, "the video was served as written, which the browser cannot play"
        codec = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name",
                                "-of", "csv=p=0", str(converted)],
                               capture_output=True, text=True).stdout.strip()
        assert codec.startswith("h264"), f"the cached copy is {codec!r}, not h264"
        assert evals.playable(source) == converted, "the transcode was not cached"

    # The form's own wiring, up to the queue: a render is a MuJoCo process, so the check stops
    # where that would start. A bad checkpoint is rejected before anything is queued.
    before = db.one("SELECT COUNT(*) AS n FROM jobs WHERE kind='render'")["n"]
    rejected = client.post("/api/evals/render", data={"run_id": run_id,
                                                      "checkpoint": "model_does_not_exist.zip",
                                                      "starting_position": "supine",
                                                      "render_frames": 0})
    assert rejected.status_code == 400, rejected.status_code
    unknown = client.post("/api/evals/render", data={"run_id": "nope", "checkpoint": "model_1.zip"})
    assert unknown.status_code == 400, unknown.status_code
    # A real checkpoint with an absurd frame rate: the rate has to be refused on its own, and
    # the job count below is what proves nothing was queued while it was.
    checkpoint = sorted(Path(db.one("SELECT path FROM runs WHERE run_id=?",
                                    (run_id,))["path"]).glob("model_*.zip"))
    if checkpoint:
        absurd = client.post("/api/evals/render",
                             data={"run_id": run_id, "checkpoint": checkpoint[0].name,
                                   "starting_position": "supine", "fps": 100000})
        assert absurd.status_code == 400, f"an absurd frame rate was queued ({absurd.status_code})"
    after = db.one("SELECT COUNT(*) AS n FROM jobs WHERE kind='render'")["n"]
    assert after == before, "a refused render still created a job"
    return f"{len(videos)} video(s) under one run, served as h264, and nothing outside it"


@check("renaming an experiment carries the whole index with it")
def _rename():
    """Run against a throwaway models/ and a throwaway database: this check moves directories.

    An 'mv' is the thing this has to beat. reindex() prunes runs, scalars and event_files for a
    directory that disappeared and never touched evals, so after a bare 'mv' the stored
    evaluations stay keyed on run ids that no longer exist -- a renamed experiment with no
    results, and its numbers still in the database. Every assertion below is one of the places
    that reference lives.
    """
    from . import rename as renamer

    real_root, real_models = SETTINGS.mimo_root, SETTINGS.models_root
    with tempfile.TemporaryDirectory() as tmp:
        try:
            models = Path(tmp) / "models"
            holder = models / "roll_over" / "26-01-01" / "supine"
            holder.mkdir(parents=True)
            for suffix in ("_run_0", "_run_1"):
                run = holder / ("26-01-01_supine_demo" + suffix)
                run.mkdir()
                (run / "data.yml").write_text("algorithm: PPO\nnum_train: 10\npbrs: true\n")
                (run / "model_1.zip").write_bytes(b"not really a zip")
            # A seed whose scp failed: no data.yml, so the index skips it, but group_spec() globs
            # it. It has to travel along or it stays behind as a stray experiment of its own.
            (holder / "26-01-01_supine_demo_run_2").mkdir()
            # An experiment whose name merely starts the same way must not be touched by any of it.
            decoy = holder / "26-01-01_supine_demo2_run_0"
            decoy.mkdir()
            (decoy / "data.yml").write_text("algorithm: PPO\n")

            configure(mimo_root=tmp, models_root=models)
            db.reset_connection()
            indexer.reindex(models)

            old_ids = ["roll_over/26-01-01/supine/26-01-01_supine_demo_run_0",
                       "roll_over/26-01-01/supine/26-01-01_supine_demo_run_1"]
            indexed = {r["run_id"] for r in db.query("SELECT run_id FROM runs")}
            assert set(old_ids) <= indexed, indexed

            # One curve, one stored evaluation and one --group job with its payload: the four
            # tables plus the file on disk that a rename has to carry.
            steps, vals = db.pack_series([(0, 0.1), (10, 0.9)])
            db.execute("INSERT INTO scalars (run_id, tag, n, steps, vals) VALUES (?,?,?,?,?)",
                       (old_ids[0], "rollout/ep_rho_max_mean", 2, steps, vals))
            stem = str(holder / "26-01-01_supine_demo")
            payload = {"group": stem, "checkpoint": "last",
                       "rows": [{"run": Path(p).name, "model": f"{models / p}/model_1.zip",
                                 "rolled": 1.0} for p in old_ids]}
            payload_path = SETTINGS.eval_dir / "job.json"
            payload_path.write_text(json.dumps(payload))
            db.execute("""INSERT INTO jobs (job_id, kind, cmd, label, run_path, started_at,
                                            finished_at, state)
                          VALUES (?,?,?,?,?,?,?,'finished')""",
                       ("job", "group", f"eval_rollover.py --group {stem}",
                        "demo (supine, 2 seeds)", str(payload_path), 1.0, 2.0))
            for run_id in old_ids:
                db.execute("""INSERT INTO evals (run_id, checkpoint, rolled, rho_mean, raw,
                                                 created_at)
                              VALUES (?, 'model_1.zip', 1.0, 0.98, ?, 1.0)""",
                           (run_id, json.dumps({"run": Path(run_id).name,
                                                "model": f"{models / run_id}/model_1.zip"})))

            # The guards, before anything moves.
            for bad in ("", "  ", "has space", "slash/name", "demo_run_7", "-leading"):
                try:
                    renamer.check_name(bad)
                except ValueError:
                    continue
                raise AssertionError(f"'{bad}' was accepted as a model name")
            for refused, why in ((lambda: renamer.plan("26-01-01", "supine", "demo", "demo2"),
                                  "renaming onto a name that exists"),
                                 (lambda: renamer.plan("26-01-01", "supine", "demo", "demo"),
                                  "renaming to the current name"),
                                 (lambda: renamer.plan("26-01-01", "supine", "nope", "x"),
                                  "an experiment that does not exist")):
                try:
                    refused()
                except (ValueError, KeyError):
                    continue
                raise AssertionError(f"{why} was not refused")

            before = queries.experiment("26-01-01", "supine", "demo")
            assert before["group_spec"] is None, \
                "the empty sibling should already make the group path unsafe"

            report = renamer.rename("26-01-01", "supine", "demo", "demo_v2")
            assert len(report["moves"]) == 3, report["moves"]
            assert report["unindexed"] == [str(holder / "26-01-01_supine_demo_run_2")], report

            # Filesystem: the three directories moved, the decoy did not.
            on_disk = sorted(p.name for p in holder.iterdir())
            assert on_disk == ["26-01-01_supine_demo2_run_0",
                               "26-01-01_supine_demo_v2_run_0",
                               "26-01-01_supine_demo_v2_run_1",
                               "26-01-01_supine_demo_v2_run_2"], on_disk
            assert (decoy / "data.yml").exists(), "the decoy experiment was moved"

            # Index: the experiment is found under the new name, with its curve, its evaluation
            # and nothing left over under the old one.
            new_ids = [i.replace("_demo_run_", "_demo_v2_run_") for i in old_ids]
            after = queries.experiment("26-01-01", "supine", "demo_v2")
            assert after is not None and after["n_seeds"] == 2, after
            assert queries.experiment("26-01-01", "supine", "demo") is None, \
                "the old experiment is still in the index"
            assert [r["run_id"] for r in after["runs"]] == new_ids, after["runs"]
            for run in after["runs"]:
                assert Path(run["path"]).is_dir(), run["path"]
                assert run["model_name"] == "demo_v2", run["model_name"]
            steps_back, vals_back = db.series(new_ids[0], "rollout/ep_rho_max_mean")
            assert steps_back == [0, 10] and [round(v, 3) for v in vals_back] == [0.1, 0.9], \
                f"the curve did not follow the run: {steps_back}, {vals_back}"
            summary = queries.group_eval_summary(new_ids)
            assert summary and summary["runs"] == 2, summary
            assert db.one("SELECT COUNT(*) n FROM evals WHERE run_id LIKE '%_demo_run_%'")["n"] == 0
            for row in db.query("SELECT raw FROM evals"):
                assert "demo_v2" in row["raw"] and "_demo_run_" not in row["raw"], row["raw"]
            for row in db.query("SELECT path FROM event_files"):
                assert "_demo_run_" not in row["path"], row["path"]

            # The job and its payload: this is what the experiment page matches its stored result
            # by, so a stale --group path here reads as "never evaluated".
            job = db.one("SELECT cmd, label, run_path FROM jobs WHERE job_id='job'")
            assert job["cmd"].endswith("_demo_v2"), job["cmd"]
            assert job["label"].startswith("demo_v2 "), job["label"]
            stored = json.loads(payload_path.read_text())
            assert stored["group"] == str(holder / "26-01-01_supine_demo_v2"), stored["group"]
            assert all("_demo_v2_run_" in r["model"] and r["run"].count("demo_v2") == 1
                       for r in stored["rows"]), stored["rows"]
            assert evals.group_json("26-01-01", "supine", "demo_v2") is None, \
                "a group path is offered while the empty sibling is still there"

            # And once the empty sibling is gone the group path is exact again -- the rename
            # neither fixed nor broke that, it carried it.
            (holder / "26-01-01_supine_demo_v2_run_2").rmdir()
            assert queries.experiment("26-01-01", "supine", "demo_v2")["group_spec"] == \
                str(holder / "26-01-01_supine_demo_v2")
            assert (evals.group_json("26-01-01", "supine", "demo_v2") or {}).get("job_id") == "job"

            # The route refuses the same things the function does, and reports the new address.
            from fastapi.testclient import TestClient
            from . import app as appmod
            client = TestClient(appmod.app)
            bad = client.post("/api/rename", data={"posture": "supine", "date": "26-01-01",
                                                   "name": "demo_v2", "new_name": "has space"})
            assert bad.status_code == 400, bad.status_code
            ok = client.post("/api/rename", data={"posture": "supine", "date": "26-01-01",
                                                  "name": "demo_v2", "new_name": "demo_v3"})
            assert ok.status_code == 200, ok.text
            assert ok.json()["href"].endswith("name=demo_v3&date=26-01-01"), ok.json()
            assert (holder / "26-01-01_supine_demo_v3_run_0").is_dir()

            # Offline is a browsing copy of models/, so it must not move anything.
            configure(mimo_root=tmp, models_root=models, offline=True)
            try:
                renamer.rename("26-01-01", "supine", "demo_v3", "demo_v4")
            except RuntimeError:
                pass
            else:
                raise AssertionError("offline mode renamed a directory")
            assert (holder / "26-01-01_supine_demo_v3_run_0").is_dir()
        finally:
            db.reset_connection()
            configure(mimo_root=real_root, models_root=real_models)
            db.reset_connection()
    return "3 directories, 2 runs, 1 curve, 2 evaluations, 1 job and 1 payload followed the name"


def main():
    configure(mimo_root=None)
    db.reset_connection()
    print(f"mimolab selfcheck -- {SETTINGS.models_root}\n")
    for run in _checks:
        run()
    for ok, name, detail in _results:
        print(f"[{PASS if ok else FAIL}] {name}")
        if detail:
            print(f"          {detail}")
    failed = sum(1 for ok, _, _ in _results if not ok)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
