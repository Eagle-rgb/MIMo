# mimolab

Browse every trained roll-over policy, launch and watch sweeps on the RBI pool, run evaluations
and plot the results. Server-rendered FastAPI + HTMX; no node, no build step.

## Running it

Because `~/MIMo` is a shared network home, one process on one RBI host sees every run every other
host ever wrote. Run it on a host held out of the training rotation and reach it over SSH:

```bash
# on the app host
conda activate mimo && cd ~/MIMo
python -m mimolab --ssh-user=<rbi-user>

# from the laptop
ssh -L 8770:localhost:8770 -L 8771:localhost:8771 <rbi-user>@anemoi.rbi.cs.uni-frankfurt.de
# then open http://localhost:8770   (8771 serves on-demand TensorBoard)
```

It binds to `127.0.0.1` deliberately: the app can start and kill processes across the pool, so it
must not be reachable from the department network. The tunnel is the authentication.

To browse a local copy of `models/` with every write path disabled:

```bash
python -m mimolab --offline
```

Verify an install against the real `models/` directory:

```bash
python -m mimolab.selfcheck
```

## What it is built on

The run directory *is* the database. `models/roll_over/<date>/<posture>/<run>/` already holds the
hyperparameters (`data.yml`), the training history (the TensorBoard event file) and the artefacts
(`model_*.zip`), so nothing new is recorded at training time and `illustrations.py` is unchanged.

| Module | Job |
|---|---|
| `indexer.py` | Walks `models/`, parses `data.yml` + event files into SQLite |
| `queries.py` | Filtering, faceting, grouping by experiment |
| `plots.py` | matplotlib charts (light and dark), rendered server-side |
| `evals.py` | The serial evaluation queue around `eval_rollover.py`, single runs and `--group` |
| `rename.py` | Renaming an experiment: its run directories and every reference to them |
| `tb.py` | On-demand TensorBoard for a selection |
| `app.py` | Routes |

State lives in `~/MIMo/.mimolab/` — on the shared home on purpose, so job state survives an app
restart and every log stays greppable from any host without the app running.

## Things that are the way they are for a reason

**Renaming an experiment is one operation, not an `mv` — 05.11.2026.** The Rename panel on the
experiment page (and `python -m mimolab.rename`) moves the run directories of all its seeds *and*
rewrites everything the index says about them. That is not a convenience: the directory name is
the experiment's identity here. `runs.run_id` is the path relative to `models/`; `scalars`,
`event_files` and `evals` are keyed on it; `jobs.cmd` holds the `--group` path by which the
experiment page finds its stored result; and the payloads in `.mimolab/evals/` carry an absolute
path to every seed's checkpoint, which `results/plot_eval_success.py` reads to draw the figure.
After a bare `mv`, `reindex()` would prune `runs`, `scalars` and `event_files` for the directory
that disappeared and index the new one — but it never touched `evals`, so every stored evaluation
would stay keyed on a run id that no longer exists: a renamed experiment showing no results, with
its numbers still in the database.

Three choices inside it worth knowing. It renames an **experiment at a time, never one seed** —
the name is what groups seeds, so renaming one would split it off as an experiment of its own.
**Seed directories the index does not know about travel along**, because an empty directory left
by a failed `scp` is still globbed by `group_spec()`, and leaving it behind would both carry the
`No safe --group path` problem over to the new name and leave a stray experiment under the old
one. And the substitution is **one pass over an alternation**, not a `str.replace` per pair:
chained replacements rewrite their own output, so renaming `demo` to `demo_v2` first substituted
the absolute path and then matched `demo` inside the result, producing `demo_v2_v2` — which is the
common case, since extending the old name is what fixing a typo in a number looks like.

What it deliberately leaves alone: `data.yml` (it records the hyperparameters, and `save_model` is
on `illustrations.py`'s exclusion list — the name is not part of what the run *is*, which is why a
rename is safe at all), the logs under `.mimolab/logs/` (a log records a command that really ran
with those arguments), and the H.264 cache, which is keyed on `(path, mtime, size)` and so costs
one more transcode. A rename is refused while the **live** queue still refers to the runs — not
when a `jobs` row merely says `queued`, because the queue is in memory and rows left by a
restarted app would block it forever.

**Posture comes from the path, never from `data.yml`.** All 539 stored runs omit
`roll_over_starting_position` — it is on the deliberate exclusion list in `illustrations.py`.
Anything reading posture from the yaml silently gets `supine` for prone runs. (That was a live bug
in `eval_rollover.py`; it now falls back to the path.)

**The index is a cache keyed on `(path, mtime, size)`.** A cold build over 800 event files takes
~100 s; the steady state is a directory walk plus 800 `stat` calls, about 1.3 s. Scalars are
stored as packed blobs per `(run, tag)` — row-per-point cost 4.3 M rows and 800 MB for the same
data that now fits in 40 MB.

**Dates are a timeline, every other facet is a set.** The date facet is ordered newest-first by
value; every other facet is ordered by count, because there the useful question is where the data
is. Four quick presets sit above it -- Latest, Latest per experiment, Last 7 / 30 days. "Latest per
experiment" resolves each `model_name`'s newest date over the whole corpus, not within the current
filter, so it does not shift as you change other filters.

**Experiments are the default view.** 565 runs collapse to 69 experiments, and the seeds of one
experiment are rarely interesting apart from each other, so the table groups by
`(date, posture, model_name)` unless `view=runs` says otherwise. The control shows both states
rather than naming the one you are not in.

**The actuation model is a chip and a filter, and both states are labelled.** `use_muscle`
changes the action space, the observation and the effort term, so a muscle run is not comparable to
a spring-damper one and a run reloaded under the wrong model does not match its own weights. Unlike
the goal-function chip, which is drawn only for the non-default value, `spring` is shown as well as
`muscle`: `use_muscle` entered `data.yml` only on 02.09.2026, so an absent chip would be ambiguous
between "spring damper" and "not recorded". The indexer coerces the missing key to 0, which is what
`--load_model` defaults to anyway. `muscle` has a colour of its own rather than reusing `--prone`,
which sits two chips to its left on a prone run.

**The Runs tab remembers its filters in a cookie**, set by both the page and the htmx fragment
(filters normally change through the fragment alone, so storing it on the page only would remember
a stale query). Analysis and Jobs have their own URLs, so the link has to be built server-side
before the browser gets there; a plain link to `/` clears the cookie, which is what makes "Reset
filters" work.

**The address bar always holds a real page URL.** `hx-push-url="true"` pushes the URL of the
request htmx made -- `/fragments/runs?<filters>`, which renders no navigation -- so a reload
stranded the user on a bare table. The fragment sends an `HX-Push-Url` header naming the page URL
instead, and any plain browser navigation to a `/fragments/*` route is redirected to the page that
renders it properly. That is what makes Refresh, bookmarking and the back button work.

**The `--group` payloads are kept as files, and the page says where.** Every group evaluation
writes `eval_rollover.py --json` into `.mimolab/evals/<job id>.json` and it stays there -- that
directory is an output, not scratch, because `results/plot_eval_success.py` and any analysis done
by hand read it. The bar panel prints each payload's absolute path (click once to select the whole
line) for reading it straight from a notebook on this machine, and offers a **JSON** link that
serves the same bytes renamed to `<experiment>_<date>.json`, since `group-260908-151843-60a45b.json`
says nothing about what is in it. Single-run evaluations are *not* kept as files -- they go to a
temporary path and survive only as a row in `evals`.

`/api/evals/<job id>/json` serves the payload **inline**, so the Result panel's *Open raw JSON*
opens it in the browser's own viewer; `?download=1` is the same bytes as an attachment under the
readable name, which is what the download links use. Reading what an evaluation actually wrote
should not have to go through the downloads folder.

**A new evaluation strictly replaces the old one.** Until 11.09.2026 every job wrote its own
`<job id>.json` and kept the history -- which meant seven experiments with two payloads each. Three
pairs carried identical numbers with laterality in both, so a notebook globbing the directory
counted those seeds twice; age9 had one copy from before laterality was recorded; and
`sac_her_ep200_tf2` read 0 and then 4 successful seeds from the same `model_1.zip`, because the
protocol changed in between. Now, once a group or DCEE evaluation has **finished and been stored**,
every older finished job of the same kind, `--group` and checkpoint is deleted outright: payload,
log, job row, and its rows in `evals`. Three things are deliberately not part of that: a failed
re-evaluation never costs the old result (the replacement runs only after the store); `best` and
`last` are different measurements and replace only themselves; and a DCEE grid and a plain group
evaluation of the same seeds are different kinds. The old rows are found by the job's own time
window, which is exact because the queue is serial -- checked against the seven real duplicates,
whose windows each held exactly one row per seed. Single-run evaluations from a run page are not
covered: they write no payload file. `group_jsons` still folds duplicates per `(group,
checkpoint)`, now only as a guard for anything a failed cleanup leaves behind.

**Laterality is counted per successful seed, not per episode.** The experiment page adds a
`n_left / n_right` tile beside the >90 %/<10 % banding: how many of the seeds *above the success
line* rolled to one side every single time. Runs below the line are left out -- they roll a handful
of times, so "always left" says nothing about them, and pooling them turns a clean result into a
muddy one. A third number and an `ambiguous` label appear only if some successful seed rolled both
ways, which should not happen; a column that is permanently 0 would be noise. `eval_rollover.py`
only began recording the direction on **08.09.2026**, so every evaluation stored before then reads
`---` rather than a confident `0 / 0` -- re-evaluate to fill it in. The same three counts are in
the `--group` summary (`successful by side`) and in its JSON, so the terminal and the page cannot
disagree.

**Each seed's own direction is in the Seeds table**, in a `Side` column beside its roll rate: the
tile is a count, and a laterality figure is built per policy. Below the success line the chip is
muted -- the direction is real, but three rolls out of forty are not a laterality result -- and a
seed with no direction at all reads as a dash, for the same reason the tile does. The rule is
`queries.row_side`, checked against `eval_rollover._committed_side` so the table and the terminal
cannot drift. The key is `roll_side`, not `side`: that is an `evals` column already, holding the
side-lying *rate* over episodes.

**A policy can be rendered from its run page.** The Render panel runs
`illustrations.py --test --render_video --load_model=<checkpoint>
--roll_over_starting_position=<posture>` on the same serial queue as the evaluations, with the
same log and the same job list -- a render is another MuJoCo process, and two of those do not fit
in 16 GB. The posture defaults to the run's own (rendering a prone policy as supine yields a MIMo
who lies there), and the file is named `<checkpoint>_<posture>.mp4` rather than `episode_0.mp4`,
so a second render replaces only its own. It lands in the run directory, where a render started
from the console puts it too, and every `.mp4` already sitting there is listed and playable.
Because the name is stable across re-renders, the page versions the video URL with the file's
mtime -- otherwise the browser replays the render it already holds under that URL, and a fix to
the renderer looks like it did nothing.

**The camera is static and the playback rate is a choice.** The video used to come from the
environment's own renderer, i.e. gymnasium's default free camera: it stands at `model.stat.extent`
and so showed 0.61 m of scene for a MIMo spanning 0.64 m, cutting off his head and his feet in
every frame. `render.utils.create_video_camera` keeps that viewpoint, stands back 2.0x the extent
and aims itself once, at MIMo as he lies at reset -- it does not follow him, so the floor stays
put and the video shows the ground he covers. The distance is what pays for that: measured over
three evaluation episodes each of two policies, no part of him gets further than 0.51 m from where
he started before the roll is done. **Playback** is `--render_fps`, 60 by default because that is
what every earlier video used; one env step is one frame at any rate and a step is 10 ms, so
100 fps is real time and anything below it is slow motion.

**The videos are transcoded to H.264 before they are served.** `render/utils.py` writes through
`cv2.VideoWriter` with the `mp4v` fourcc, i.e. MPEG-4 Part 2, which no browser decodes in a
`<video>` element -- Firefox reports "No MP4 audio () or video () tracks" on a perfectly good
file. `evals.playable` converts with ffmpeg into `.mimolab/videos/`, keyed on (path, mtime, size)
like the index, so the copy is a cache and deleting it costs one transcode. Doing it here rather
than changing the writer leaves `illustrations.py` alone and makes the videos already on disk
playable. Without ffmpeg the original is served: it still downloads, it just may not play.

**The CEE is the same job with `--embodiment_ages`, and it is bars, not a grid.** The two
cross-embodiment sweeps the cluster scripts distinguish are both offered on the experiment page:
the **CEE** ages MIMo as a whole (act = body, four cells, `rbi_crossembodiment_statistics.sh`) and
the **DCEE** crosses the two ages (sixteen, `rbi_dcee_success.sh`). The coupled sweep is the grid's
diagonal, so one evaluation path serves both and only `embodiment_pairs` differs; it costs a
quarter of the DCEE. A single axis reads as bars rather than a heatmap, so the CEE goes through
`plot_eval_success.py --cells`, one bar per cell labelled by the age it was scored at — which is
also what makes the script reach for its age palette, so a CEE panel sits beside the other age
figures. The two are separate job kinds, so running one never supersedes the other.

**Only the run's own embodiment is folded into `evals`, and only when the sweep visited it.** A run
trained at act 6 / body 9 has no cell in a coupled sweep; `eval_rollover` then fills the payload's
top level from another cell so it stays a valid `--group` result and sets `source_in_grid: false`,
and the store skips it. Filing another body's numbers as the run's own evaluation is the error that
guard exists for; the job note says so when it fires.

**The cross-embodiment grid is the same job with `--embodiment_grid`.** The experiment page can
score every seed on all 16 (actuation age, body age) pairs -- the DCEE measurement -- reusing the
group queue, log and progress counter, so a grid reports "run 53 of 96" rather than restarting the
count in every cell. Two things are deliberate. Only the **source** cell is folded into `evals`: a
grid is sixteen evaluations of the same seeds, and storing them all would make the experiment page
average a run against bodies it never trained on, so the DB keeps exactly what a plain `--group`
run would have produced. And the figure is drawn by `results/plot_dcee_grid.py` in a subprocess,
for the same reason the bar chart is -- one implementation of the thesis figure, not two -- with
the paper rcParams passed along as `--rcparams` so the Settings dialog reaches a figure rendered in
another process. **The rcParams go over as JSON, and not every rcParam is a JSON value** --
`plots.rc_json()` is the encoder. When `icdlplot.py` gained an `axes.prop_cycle` (22.10.2026) that
call raised `Object of type Cycler is not JSON serializable` before the subprocess was even
started, and the page reported a grid that would not draw. A cycler now travels as the string
matplotlib's own `matplotlibrc` syntax uses, which `rcParams.update()` parses straight back into
one; a tuple (`grid.linestyle`) arrives as a list, which matplotlib accepts; anything else that
will not serialise is dropped rather than guessed at, because the script imports `icdlplot.py`
itself and a dropped key falls back to the house style rather than to matplotlib's default.

**Restyling a grid is a re-render, never a re-evaluation.** The payload is the output; every
control under "Figure style" -- panel title, figure title, width, height, colour-bar width, success
threshold, metric -- is a parameter on the image URL and costs one subprocess. Two defaults changed
from the notebook on the way, both because it is sized for four panels across a text block: the
colour bar is `fraction=0.05` on a single panel, where the notebook's 0.02 is a hairline, and a
single panel gets **no** title, because the one thing it could say is the source embodiment and
that already appears in the caption. `--panel_titles=auto` asks for it back.

**Experiments are evaluated as a group, and the `--group` path is verified before it is used.**
The experiment page runs `eval_rollover.py --group` over every seed -- the *last* checkpoint of
each, never `model_best.zip`, with identical episode seeds so the runs are paired. The spec is the
run path with the `_run_<i>` tail removed, but that prefix is expanded and compared against the
experiment's own runs before being offered: some experiments were sorted by hand into
subdirectories (`intrinsic_only_vesti/bad/..._run_7` next to `good/..._run_11`), and a path wide
enough to catch those would also evaluate other experiments living in the same parent. 90 of 94
experiments get an exact spec; the other 4 are refused with an explanation rather than quietly
evaluating the wrong set. Results are folded back into `evals` keyed by run directory, so the
group summary and the per-run pages cannot disagree.

**One evaluation at a time.** A MIMo env is ~3.6 GB RSS, so the queue depth of 1 is a correctness
constraint, not a tunable. Subprocesses are launched with `sys.executable`, not `"python"` -- the
server runs inside the `mimo` env but a subprocess inherits `PATH`, where `python` can be the base
interpreter with no numpy, and that only fails when an evaluation is finally launched.

**The tag list describes the selection, not the archive.** The corpus spans a year of changing
callbacks, so the union of all tags offers curriculum and eval metrics that most selections never
recorded -- picking one drew an empty chart. `tags_for()` restricts the dropdown to tags the
selected runs actually logged: 30 instead of 63 for a typical experiment.

**The configuration is shown three ways.** A key/value table, the raw `data.yml` verbatim
(`/api/config/<run_id>`), and -- on an experiment -- split into what all seeds agree on and where
they disagree. Seeds should differ only by the random seed; anything else that varies is either a
deliberate sub-sweep or a mistake, and either way it is the first thing worth seeing.

**The paper style is read out of `results/icdlplot.py`, not restated.** The module is executed
inside a `matplotlib.rc_context()` and the rcParams it touched are the diff, cached on the file's
mtime — so changing `lines.linewidth` there reaches the app with no edit here and no restart.
Executing it plainly would apply serif type and 300 dpi to the on-screen charts as well, because
rcParams are process-global. On top of that sit the overrides from the **Settings** dialog in the
top bar: `key: value` lines (YAML, so JSON works too), validated against `matplotlib.rcParams` and
its own validators before anything is written, and saved to `.mimolab/paper_rc.yml` — a file rather
than a row in the index, because the index is a cache that is meant to be deletable and a style is
not. Nothing is written when any line is wrong, so the dialog reports every complaint at once
instead of saving half a style. `savefig.bbox`, `savefig.pad_inches`, `backend` and `interactive`
are dropped from *both* sources: the first two resize the page out from under the column setting,
the others swap the renderer under a running server. `pdf.fonttype`/`ps.fonttype` 42 are applied
last and cannot be overridden — Type 3 fonts are rejected outright by several thesis templates.

**Thesis figures are rendered at their final size, with the legend you choose.** The Analysis page
has a `thesis` style that follows `results/training_plot_no_sig.py`: `results/icdlplot.py`'s
rcParams (serif, CM mathtext, 10 pt), a mean ± std band clipped to [0, 1], a frameless legend
inside the axes, and serif axis names taken from a lookup rather than the raw tag.

**There is one style, and it is `results/icdlplot.py`'s (22.10.2026).** Top and right spines
dropped, the rest and the x ticks in its pale grey, no y tick marks, a dashed horizontal grid the
values are read off, axis labels in its muted grey and the title in its ink. Every one of those is
an rcParam, so following the house style means *touching none of them* -- which is the fix: the
chart used to frame its axes on all four sides in ink and draw its own dotted grey grid, after the
old reference figure `example_plot.png`.

**That style is now used for every chart the app draws, not only for exports.** There was a screen
style beside it -- sans type, a data-viz palette, a framed axes, both-axis grid, the tag as a bold
title -- and the Analysis page had a Screen/Thesis selector to switch between them. So the figure
on the page was never the figure the export wrote, which is the one thing a preview has to be. The
selector is gone, `render_as()` has no `style` argument any more, and the PNG in the browser is
the PDF, rasterised at `PREVIEW_DPI` (200), on white, uncropped, at the same page size. The app's
dark theme therefore stops at the edge of the graphic, as it does in a document viewer; `theme`
is still accepted everywhere and ignored. The caption that explained how to read a metric
(`success_rate` is not a roll rate) was screen furniture inside the figure and is page text now --
`plots.TAG_NOTES`, rendered under the chart on the run page and from a JSON blob on the Analysis
page.

The palette is `results/icdlplot.py`'s `CYCLE`, read out of the file like the rcParams are (and
cached on the same mtime), with the rest of matplotlib's `tab` cycle behind it for a selection
wider than the house palette. It was the `tab` cycle reordered orange / grey / green / blue, which
is the same drift in colour that the chrome had in line work. Lines carry no separate pale variant:
the band is the line's own colour at low alpha, which the earlier pastel palette needed a darkened
twin for. `static/app.js` keeps a hex copy for the swatches beside the label inputs, and a
selfcheck compares the two -- so an edit in `icdlplot.py` surfaces as a failed check here rather
than as two palettes in one document.

**The legend goes where the control says, in every style, and can carry a title.** `legend_loc` was
read on the thesis path alone, so picking "upper left" for a screen chart or a plain PDF export
silently left the legend under the axes -- the setting looked broken because it was. An explicit
placement now wins everywhere and puts the legend inside the axes; "auto" keeps the default below
the axes, never over the data. An in-axes legend is marked `set_in_layout(False)`: constrained
layout counts it as content and shrinks the axes around it, which squeezed a single-column figure
into a third of its width. Each series gets a free-text legend label, keyed on `date|posture|model_name`, so
renaming one cannot move it onto another line; `series_of()` lists them in the order the renderer
groups them, so the swatch beside an input is the colour of the line it names. The page is emitted
at 2.8 x 2.6 in (one column) or 5.6 x 2.9 in (two) -- 5.6 in is the thesis text block, so "2 columns"
is the full text width and "1 column" is half of it. That is why `\includegraphics` needs no
`width=`: rescaling in LaTeX is what makes the type in one figure disagree with the next. **Width
and Height in the figure options override the preset** when a figure has to match a neighbour on
the page; the values are inches and are clamped to 1.5-20 in, below which the 10 pt type no longer
fits and above which a PDF page stops being a figure.

**The label editor is also the legend order and the colour picker.** Each row has an up/down
control, the row order goes to the renderer as a list of series keys, and colour follows position
-- so moving a row to the top makes that series orange. Anything the list does not name keeps its
place behind the ones it does, which is what makes the sort stable while a selection is being
widened. Clicking a swatch pins a colour instead: the thesis palette plus `results/icdlplot.py`'s
age ramp (`age 3` #9e795e, `age 6` #ce7c36, `age 9` #ff7f0e), where **age 1 is a note on the house
slate rather than a swatch of its own** -- icdlplot starts its ramp at `SLATE`, and two entries
would mean one ink with two swatches. A pinned colour is marked with a ring, since "orange" otherwise
reads the same whether it was chosen or merely fell out of the row order. The value is validated
against that list server-side, so a hand-edited URL cannot push an arbitrary string at matplotlib.

**The static bundle is versioned with its own mtime** (`/static/app.js?v=<mtime>`). Without it a
browser keeps the JS it fetched before the server was restarted, and a fix that is on disk and
passing its checks looks broken in the page -- which is what happened to the legend reordering: the
arrows are server-rendered, so they appeared, while the handler that moves the row did not exist in
the cached script.

**The bar panel has the Figure panel's controls, and shares their code.** Each row carries an
up/down pair and a colour swatch, exactly like a series in the Figure panel: row order is bar
order (the sources go out in that order and the script is asked for `--sort=given`), and clicking
a swatch pins that bar's colour. The order arrows and the colour picker are not written twice --
the table carries `data-redraw="main"` or `"bars"` and one handler dispatches on it. Two details
differ from the curve, and both follow from how the chart works: a bar exists only for a *ticked*
row, so an unticked row shows an empty swatch rather than borrowing a colour from a bar that is
not drawn; and the pin is keyed on the **bar label**, not on the job, because two payloads sharing
a label are one bar and cannot have two colours. Width and Height in inches override the column
preset, as in the Figure panel.

**An untouched bar used to be labelled with its job id.** The panel sent no label at all when the
text field was empty, and `plot_eval_success.py` then falls back to the payload's file name --
`group-260911-143616-8de353`. The effective label (the field, else the experiment name the
placeholder shows) is now always sent, which is also what makes the colour key stable.

**The evaluation bar chart is drawn by `results/plot_eval_success.py`, not reimplemented.** A
`--group` run keeps its JSON in `.mimolab/evals/`, and the bar panel shells out to that script with
the stored payloads. It is the script the thesis figures already come from, so a second
implementation would only give the document two subtly different charts. Column width maps to
`--panel_width`, divided by the number of postures the payload contains, because the script lays
one panel out per posture and multiplies the width by their count.

**Charts export as vector PDF, re-laid-out rather than re-encoded.** Every chart has an Export PDF
control; the link is the chart's own URL with `.png` swapped for `.pdf`, so the figure you export
is the figure you are looking at. The PDF is not the screen figure in another container: it is
the same figure in the same style from `results/icdlplot.py` (serif, 10 pt, `pdf.fonttype 42`
so no Type 3 fonts reach a thesis template), always light, at a real column width -- 2.8 in single
or 5.6 in double. That needs `layout="constrained"` and *no* `bbox_inches="tight"`: tight cropping
resizes the page to whatever the content needs, which turned a 3.5 in request into 7.65 in. That is
also the one rcParam of `icdlplot.py` deliberately not adopted -- `savefig.bbox` is `"tight"` there
-- and the effective style pins `savefig.bbox` to `None` so an edit to that file cannot
reintroduce it. Note that `savefig(bbox_inches=None)` means *use the rcParam*, not "no cropping",
so refusing the key alone would not have been enough. The legend sits
inside the axes and is marked `set_in_layout(False)`, so constrained layout gives the data the
full width instead of shrinking the axes around a long legend.

**TensorBoard is spawned, not proxied**, with `--logdir_spec` so each run gets a legible legend
name instead of one invented from a shared parent path.
