"""The evaluation queue.

eval_rollover.py is the authority for reportable numbers -- it forces ISR off, pins the goal,
disables done_active, uses deterministic actions and aggregates rho_max >= 0.95 per episode. None
of that is reimplemented here; this module only schedules it and stores what comes back.

Serial by construction: one MIMo env is ~3.6 GB RSS, so a depth-1 queue is a correctness
constraint, not a tunable.
"""

import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from . import db
from .config import SETTINGS, MUJOCO_GL, EVAL_CONCURRENCY

_queue = queue.Queue()
_worker = None
_lock = threading.Lock()
_current = {"task": None, "started": None}


def _run_group_eval(task):
    """Invoke eval_rollover.py --group once, streaming its output to a log.

    Popen rather than run(): a group of 16 seeds takes several minutes and eval_rollover prints
    '[i/n] <run>' as it goes, which is the only progress signal there is. Parsing it as it
    arrives is what lets the page say 'run 7 of 16' instead of just spinning. An embodiment grid
    counts through all its cells in the same '[i/n]', so the same parser covers both -- a DCEE run
    is 16x the work and a bar that restarted at 1 in every cell would be useless.
    """
    job_id = task["job_id"]
    log_path = SETTINGS.log_dir / f"{job_id}.log"
    # Kept, not temporary: results/plot_eval_success.py draws the thesis bar chart straight from
    # this payload, so the file is the handover between evaluation and figure.
    SETTINGS.eval_dir.mkdir(parents=True, exist_ok=True)
    json_path = SETTINGS.eval_dir / f"{job_id}.json"

    argv = [SETTINGS.python, "mimoEnv/eval_rollover.py",
            f"--group={task['group_spec']}",
            f"--episodes={int(task.get('episodes', 40))}",
            f"--checkpoint={task.get('checkpoint', 'last')}",
            f"--json={json_path}"]
    if task.get("embodiment_grid"):
        argv.append(f"--embodiment_grid={task['embodiment_grid']}")
    if task.get("embodiment_ages"):
        argv.append(f"--embodiment_ages={task['embodiment_ages']}")
    if task.get("starting_position"):
        argv.append(f"--starting_position={task['starting_position']}")
    if task.get("success_threshold") is not None:
        argv.append(f"--success_threshold={task['success_threshold']}")
    if task.get("csv"):
        argv.append(f"--csv={task['csv']}")

    env = dict(os.environ, MUJOCO_GL=MUJOCO_GL, PYTHONUNBUFFERED="1")
    progress = re.compile(r"^\[(\d+)/(\d+)\]")
    with open(log_path, "w") as log:
        log.write(" ".join(argv) + "\n\n")
        log.flush()
        proc = subprocess.Popen(argv, cwd=SETTINGS.mimo_root, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            log.write(line)
            log.flush()
            match = progress.match(line)
            if match:
                done, total = match.group(1), match.group(2)
                db.execute("UPDATE jobs SET note=? WHERE job_id=?",
                           (f"run {done} of {total}", job_id))
        proc.wait()

    try:
        with open(json_path) as fh:
            payload = json.load(fh)
    except (OSError, ValueError):
        tail = ""
        try:
            with open(log_path, errors="replace") as fh:
                tail = "".join(fh.readlines()[-25:])
        except OSError:
            pass
        raise RuntimeError(tail or f"eval_rollover exited with {proc.returncode} and wrote no JSON")
    payload["_json_path"] = str(json_path)
    return payload


def _store_group(payload):
    """Fold each run's row into 'evals', so the group result and the per-run pages agree.

    Rows are matched back to the index by the run directory, not by the printed name: the name is
    only a basename and two collections can hold the same one.
    """
    now = time.time()
    stored, missing = 0, []
    for row in payload.get("rows", []):
        run_dir = str(Path(row["model"]).parent)
        found = db.one("SELECT run_id FROM runs WHERE path=?", (run_dir,))
        if found is None:
            missing.append(row.get("run"))
            continue
        db.execute("""INSERT INTO evals (run_id, checkpoint, episodes, goal, policy_goal,
                                         episode_steps, starting_position, rolled, side,
                                         rho_mean, rho_min, rho_max, steps_mean, raw, created_at)
                      VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                   (found["run_id"], row.get("checkpoint"), row.get("episodes"), row.get("goal"),
                    None, row.get("episode_steps"), row.get("starting_position"),
                    row.get("rolled"), row.get("side"), row.get("rho_mean"), row.get("rho_min"),
                    row.get("rho_max"), row.get("steps_mean"), json.dumps(row), now))
        stored += 1
    return stored, missing


def _store_dcee(payload):
    """Fold the source cell of an embodiment sweep into 'evals', and nothing else.

    A sweep holds several evaluations of the same seeds, one per embodiment. Storing them all
    would make the experiment page average a run against bodies it was never trained on. The
    top-level 'rows' are the run's own embodiment -- exactly what a plain --group run would have
    produced -- so folding those keeps the two agreeing.

    They are only that when the sweep actually visited it: a run trained at act 6 / body 9 has no
    cell in a coupled sweep, and eval_rollover then fills the top level from another cell so the
    payload stays a valid --group result. 'source_in_grid' is false there, and nothing is stored --
    folding another embodiment's numbers in as the run's own is the error worth avoiding.
    """
    meta = payload.get("embodiment_grid") or {}
    if meta and not meta.get("source_in_grid", True):
        return 0, []
    return _store_group(payload)


def _run_eval(task):
    """Invoke eval_rollover.py once and return the parsed payload."""
    model = task["model"]
    run_dir = Path(model).parent
    posture = task.get("starting_position")

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        json_path = tmp.name

    argv = [SETTINGS.python, "mimoEnv/eval_rollover.py",
            f"--model={model}",
            f"--episodes={int(task.get('episodes', 50))}",
            f"--json={json_path}"]
    if posture:
        # Always explicit. data.yml never records the posture, so eval_rollover's own fallback
        # would read 'supine' for every prone run.
        argv.append(f"--starting_position={posture}")
    if task.get("goal") is not None:
        argv.append(f"--goal={task['goal']}")
    if task.get("policy_goal") is not None:
        argv.append(f"--policy_goal={task['policy_goal']}")
    if task.get("policy_goal_sweep"):
        argv.append(f"--policy_goal_sweep={task['policy_goal_sweep']}")
    if task.get("episode_steps"):
        argv.append(f"--episode_steps={int(task['episode_steps'])}")

    env = dict(os.environ, MUJOCO_GL=MUJOCO_GL)
    proc = subprocess.run(argv, cwd=SETTINGS.mimo_root, env=env,
                          capture_output=True, text=True, timeout=task.get("timeout", 7200))
    try:
        with open(json_path) as fh:
            payload = json.load(fh)
    except (OSError, ValueError):
        payload = None
    finally:
        try:
            os.unlink(json_path)
        except OSError:
            pass

    if payload is None:
        raise RuntimeError((proc.stderr or proc.stdout or "eval produced no output")[-2000:])
    payload["stdout"] = proc.stdout[-8000:]
    return payload


def render_argv(task):
    """The illustrations.py command one render job runs.

    Separate from _run_render so the selfcheck can read it without starting an environment: a
    render is a MuJoCo process of its own, and the flags are the part that can go quietly wrong.
    """
    argv = [SETTINGS.python, "mimoEnv/illustrations.py", "--test", "--render_video",
            f"--load_model={task['model']}",
            f"--roll_over_starting_position={task['starting_position']}",
            f"--render_video_filename={task['filename']}"]
    if task.get("fps"):
        argv.append(f"--render_fps={task['fps']:g}")
    if task.get("render_frames"):
        argv.append("--render_frames")
    return argv


def _run_render(task):
    """Invoke illustrations.py --test --render_video once and return the video it wrote.

    Popen and a log like the group evaluation: a render is one episode but a slow one -- every
    frame is software-rasterised -- and the log is the only sign it is alive.

    The video lands in the run directory, because illustrations.py sets 'save_dir' to the
    checkpoint's own directory under --load_model. That is also where a render started from the
    console puts it, so the two cannot drift apart.
    """
    job_id = task["job_id"]
    log_path = SETTINGS.log_dir / f"{job_id}.log"
    save_dir = Path(task["model"]).parent
    name = task["filename"]
    argv = render_argv(task)

    env = dict(os.environ, MUJOCO_GL=MUJOCO_GL, PYTHONUNBUFFERED="1")
    with open(log_path, "w") as log:
        log.write(" ".join(argv) + "\n\n")
        log.flush()
        proc = subprocess.Popen(argv, cwd=SETTINGS.mimo_root, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            log.write(line)
            log.flush()
        proc.wait()

    video = save_dir / f"{name}.mp4"
    if not video.exists():
        tail = ""
        try:
            with open(log_path, errors="replace") as fh:
                tail = "".join(fh.readlines()[-25:])
        except OSError:
            pass
        raise RuntimeError(tail or f"illustrations.py exited with {proc.returncode} "
                                   f"and wrote no video")
    return video


def _store(task, payload):
    run_id = task["run_id"]
    checkpoint = os.path.basename(task["model"])
    now = time.time()
    for row in payload.get("rows", []):
        db.execute("""INSERT INTO evals (run_id, checkpoint, episodes, goal, policy_goal,
                                         episode_steps, starting_position, rolled, side,
                                         rho_mean, rho_min, rho_max, steps_mean, raw, created_at)
                      VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                   (run_id, checkpoint, payload.get("episodes"), payload.get("goal"),
                    row.get("policy_goal"), payload.get("episode_steps"),
                    payload.get("starting_position"), row.get("rolled"), row.get("side"),
                    row.get("rho_mean"), row.get("rho_min"), row.get("rho_max"),
                    row.get("steps_mean"), json.dumps(row), now))


def _delete_job(job, payload):
    """Remove one finished evaluation completely: its stored rows, its payload, its log, its job.

    The rows are found by the job's own time window. That is exact because the queue is serial --
    no other evaluation can write between a job being queued and finishing -- and it is narrowed to
    the job's own runs on top. Verified on 11.09.2026 against seven real jobs: every window held
    exactly as many rows as the experiment has seeds.
    """
    run_ids = []
    for row in payload.get("rows", []):
        if not row.get("model"):
            continue
        found = db.one("SELECT run_id FROM runs WHERE path=?", (str(Path(row["model"]).parent),))
        if found:
            run_ids.append(found["run_id"])
    if run_ids and job.get("started_at") and job.get("finished_at"):
        db.execute(f"""DELETE FROM evals WHERE created_at BETWEEN ? AND ?
                       AND run_id IN ({','.join('?' * len(run_ids))})""",
                   [job["started_at"], job["finished_at"]] + run_ids)
    for path in (job.get("run_path"), SETTINGS.log_dir / f"{job['job_id']}.log"):
        try:
            if path and str(path).endswith((".json", ".log")):
                os.unlink(path)
        except OSError:
            pass
    db.execute("DELETE FROM jobs WHERE job_id=?", (job["job_id"],))


def _supersede(job_id, kind, payload):
    """Strictly replace every older evaluation of the same kind, group and checkpoint.

    11.09.2026 Re-running used to keep both, and the directory filled with copies a notebook
    globbing it would count twice. Asked for as a strict overwrite, so the older job goes entirely
    -- file, log, job and its rows in 'evals'.

    Called only once the new job has been stored, so a re-evaluation that fails never costs the
    result it was meant to replace. The checkpoint is part of the key because 'best' and 'last'
    are two different measurements, and the kind is, because a DCEE grid does not replace a plain
    group evaluation of the same seeds or the other way round.
    """
    key = (payload.get("group"), payload.get("checkpoint"))
    removed = []
    for old in db.query("""SELECT * FROM jobs WHERE kind=? AND state='finished' AND job_id != ?
                           AND run_path LIKE '%.json'""", (kind, job_id)):
        old = dict(old)
        try:
            with open(old["run_path"]) as fh:
                old_payload = json.load(fh)
        except (OSError, ValueError):
            continue
        if (old_payload.get("group"), old_payload.get("checkpoint")) != key:
            continue
        _delete_job(old, old_payload)
        removed.append(old["job_id"])
    return removed


def _loop():
    while True:
        task = _queue.get()
        if task is None:
            return
        job_id = task["job_id"]
        with _lock:
            _current["task"] = task
            _current["started"] = time.time()
        db.execute("UPDATE jobs SET state='running' WHERE job_id=?", (job_id,))
        try:
            if task.get("kind") in ("group", "dcee", "cee"):
                payload = _run_group_eval(task)
                stored, missing = (_store_dcee(payload) if task["kind"] in ("dcee", "cee")
                                   else _store_group(payload))
                db.execute("UPDATE jobs SET run_path=? WHERE job_id=?",
                           (payload.get("_json_path") or task["group_spec"], job_id))
                cells = payload.get("cells")
                note = (f"{len(cells)} embodiments, {stored} run(s) stored" if cells
                        else f"{stored} run(s) stored")
                if cells and not (payload.get("embodiment_grid") or {}).get("source_in_grid", True):
                    note += " (the sweep does not contain the run's own embodiment)"
                if missing:
                    note += f"; {len(missing)} not in the index"
                # The replacement is complete and stored; only now may the old result go.
                try:
                    removed = _supersede(job_id, task["kind"], payload)
                    if removed:
                        note += f"; replaced {len(removed)} older evaluation(s)"
                except Exception as exc:              # never fail a good job over the cleanup
                    note += f"; could not remove the older evaluation: {exc}"
                db.execute("UPDATE jobs SET note=? WHERE job_id=?", (note, job_id))
            elif task.get("kind") == "render":
                video = _run_render(task)
                playable(video)                       # transcode now, not on the first view
                size = video.stat().st_size / 1e6
                db.execute("UPDATE jobs SET run_path=?, note=? WHERE job_id=?",
                           (str(video), f"{video.name}, {size:.1f} MB", job_id))
            else:
                payload = _run_eval(task)
                _store(task, payload)
            db.execute("UPDATE jobs SET state='finished', finished_at=?, exit_code=0 WHERE job_id=?",
                       (time.time(), job_id))
        except Exception as exc:
            db.execute("""UPDATE jobs SET state='failed', finished_at=?, exit_code=1, note=?
                          WHERE job_id=?""", (time.time(), str(exc)[-2000:], job_id))
        finally:
            with _lock:
                _current["task"] = None
                _current["started"] = None
            _queue.task_done()


def start_worker():
    global _worker
    if _worker is None or not _worker.is_alive():
        _worker = threading.Thread(target=_loop, name="mimolab-eval", daemon=True)
        _worker.start()
    return _worker


def submit(run_id, checkpoint, episodes=50, goal=None, policy_goal=None,
           policy_goal_sweep=None, episode_steps=None, starting_position=None):
    """Queue one evaluation. Returns the job row."""
    if SETTINGS.offline:
        raise RuntimeError("offline mode: evaluation is disabled")

    run = db.one("SELECT * FROM runs WHERE run_id=?", (run_id,))
    if run is None:
        raise KeyError(run_id)
    model = str(Path(run["path"]) / checkpoint)
    if not Path(model).exists():
        raise FileNotFoundError(model)

    posture = starting_position or (run["posture"] if run["posture"] in ("prone", "supine") else None)
    job_id = f"eval-{time.strftime('%y%m%d-%H%M%S')}-{os.urandom(3).hex()}"
    label = f"{run['model_name']} / {checkpoint}"
    if policy_goal_sweep:
        label += f" (sweep {policy_goal_sweep})"

    db.execute("""INSERT INTO jobs (job_id, kind, host, cmd, label, run_path, started_at, state)
                  VALUES (?,?,?,?,?,?,?,?)""",
               (job_id, "eval", "local", f"eval_rollover.py {checkpoint}", label,
                run["path"], time.time(), "queued"))

    task = {"job_id": job_id, "run_id": run_id, "model": model, "episodes": episodes,
            "goal": goal, "policy_goal": policy_goal, "policy_goal_sweep": policy_goal_sweep,
            "episode_steps": episode_steps, "starting_position": posture}
    start_worker()
    _queue.put(task)
    return dict(db.one("SELECT * FROM jobs WHERE job_id=?", (job_id,)))


def submit_render(run_id, checkpoint, starting_position=None, render_frames=False, fps=None):
    """Queue one 'illustrations.py --test --render_video' on a checkpoint. Returns the job row.

    The posture defaults to the run's own, read from its path -- data.yml never records it, and
    rendering a prone policy as supine produces a MIMo who simply lies there.

    'fps' is playback only -- one env step is one frame at any rate, and 100 fps is real time.
    """
    if SETTINGS.offline:
        raise RuntimeError("offline mode: rendering is disabled")

    run = db.one("SELECT * FROM runs WHERE run_id=?", (run_id,))
    if run is None:
        raise KeyError(run_id)
    model = str(Path(run["path"]) / checkpoint)
    if not Path(model).exists():
        raise FileNotFoundError(model)

    posture = starting_position or run["posture"]
    if posture not in ("prone", "supine"):
        raise ValueError(f"no starting position for {run_id}; pass one explicitly")

    fps = float(fps) if fps else None
    if fps is not None and not 1 <= fps <= 240:
        raise ValueError(f"fps out of range: {fps:g}")

    # One file per (checkpoint, posture), so a re-render replaces its own video and a second
    # checkpoint does not overwrite the first -- illustrations.py defaults every render to
    # 'episode_0.mp4', which is what makes a run directory's videos unidentifiable.
    filename = f"{Path(checkpoint).stem}_{posture}"
    job_id = f"render-{time.strftime('%y%m%d-%H%M%S')}-{os.urandom(3).hex()}"

    db.execute("""INSERT INTO jobs (job_id, kind, host, cmd, label, run_path, started_at, state)
                  VALUES (?,?,?,?,?,?,?,?)""",
               (job_id, "render", "local",
                f"illustrations.py --test --render_video {checkpoint} ({posture})"
                + (f" at {fps:g} fps" if fps else ""),
                f"{run['model_name']} / {checkpoint}", run["path"], time.time(), "queued"))

    task = {"job_id": job_id, "kind": "render", "run_id": run_id, "model": model,
            "starting_position": posture, "filename": filename, "fps": fps,
            "render_frames": bool(render_frames)}
    start_worker()
    _queue.put(task)
    return dict(db.one("SELECT * FROM jobs WHERE job_id=?", (job_id,)))


def playable(path):
    """A browser-playable copy of a rendered video, cached in .mimolab/videos/.

    render/utils.py writes the episode through cv2.VideoWriter with the 'mp4v' fourcc, i.e.
    MPEG-4 Part 2, which no browser decodes in a <video> element -- Firefox reports "No MP4 audio
    () or video () tracks" on a perfectly good file. Transcoding to H.264 here rather than
    changing the writer leaves illustrations.py alone and makes the videos already on disk
    playable too.

    Keyed on (path, mtime, size) like the index, so a re-render transcodes again and nothing else
    does. Without ffmpeg the original is served: it still downloads, it just may not play.
    """
    src = Path(path)
    try:
        stat = src.stat()
    except OSError:
        return src
    key = hashlib.sha1(f"{src}|{stat.st_mtime_ns}|{stat.st_size}".encode()).hexdigest()[:16]
    out = SETTINGS.video_dir / f"{key}.mp4"
    if out.exists():
        return out
    if not shutil.which("ffmpeg"):
        return src
    SETTINGS.video_dir.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part.mp4")
    proc = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
                           "-c:v", "libx264", "-pix_fmt", "yuv420p",
                           # The frames are written at an odd size often enough (480x480 is fine,
                           # a 'keyframes' strip is not) and H.264 needs even dimensions.
                           "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                           "-movflags", "+faststart", str(tmp)],
                          capture_output=True, text=True, timeout=600)
    if proc.returncode != 0 or not tmp.exists():
        try:
            tmp.unlink()
        except OSError:
            pass
        return src
    tmp.replace(out)
    return out


def videos_of(run_path):
    """The rendered videos sitting in a run directory, newest first.

    Anything illustrations.py left there, not only what was rendered from here: a render started
    from the console writes 'episode_0.mp4' into the same directory and should be listed too.
    """
    directory = Path(run_path)
    if not directory.is_dir():
        return []
    found = []
    for path in sorted(directory.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True):
        found.append({"name": path.name, "size": path.stat().st_size,
                      "mtime": path.stat().st_mtime})
    return found


def submit_group(date, posture, model_name, episodes=40, checkpoint="last",
                 success_threshold=0.75):
    """Queue an eval_rollover.py --group over every seed of one experiment."""
    if SETTINGS.offline:
        raise RuntimeError("offline mode: evaluation is disabled")

    from . import queries
    experiment = queries.experiment(date, posture, model_name)
    if experiment is None:
        raise KeyError(f"{date} / {posture} / {model_name}")
    spec = experiment["group_spec"]
    if not spec:
        raise ValueError("could not derive a --group path for this experiment")

    job_id = f"group-{time.strftime('%y%m%d-%H%M%S')}-{os.urandom(3).hex()}"
    label = f"{model_name} ({posture}, {experiment['n_seeds']} seeds)"
    db.execute("""INSERT INTO jobs (job_id, kind, cmd, label, run_path, started_at, state)
                  VALUES (?,?,?,?,?,?,?)""",
               (job_id, "group", f"eval_rollover.py --group {spec}", label, spec,
                time.time(), "queued"))

    task = {"job_id": job_id, "kind": "group", "group_spec": spec, "episodes": episodes,
            "checkpoint": checkpoint, "success_threshold": success_threshold,
            "starting_position": posture if posture in ("prone", "supine") else None,
            "run_ids": [r["run_id"] for r in experiment["runs"]]}
    start_worker()
    _queue.put(task)
    return dict(db.one("SELECT * FROM jobs WHERE job_id=?", (job_id,)))


def _submit_sweep(kind, date, posture, model_name, episodes, checkpoint, success_threshold,
                  ages):
    """Queue an embodiment sweep over one experiment -- the CEE or the DCEE.

    The same job as submit_group with one flag added, so it shares the queue, the log and the
    progress parsing. The two differ only in which embodiments are visited: 'cee' walks the ages
    with act = body (len(ages) cells), 'dcee' crosses them (len(ages)**2). One env serves the
    whole sweep, but every cell is a full pass over every seed.
    """
    if SETTINGS.offline:
        raise RuntimeError("offline mode: evaluation is disabled")

    from . import queries
    experiment = queries.experiment(date, posture, model_name)
    if experiment is None:
        raise KeyError(f"{date} / {posture} / {model_name}")
    spec = experiment["group_spec"]
    if not spec:
        raise ValueError("could not derive a --group path for this experiment")
    sweep = ",".join(str(float(a)).rstrip("0").rstrip(".") for a in
                     [float(part) for part in str(ages).replace(" ", "").split(",") if part])
    if not sweep:
        raise ValueError("no ages given for the embodiment sweep")

    flag = "--embodiment_ages" if kind == "cee" else "--embodiment_grid"
    n_ages = len(sweep.split(","))
    n_cells = n_ages if kind == "cee" else n_ages ** 2

    job_id = f"{kind}-{time.strftime('%y%m%d-%H%M%S')}-{os.urandom(3).hex()}"
    label = f"{model_name} ({posture}, {experiment['n_seeds']} seeds, {n_cells} embodiments)"
    db.execute("""INSERT INTO jobs (job_id, kind, cmd, label, run_path, started_at, state)
                  VALUES (?,?,?,?,?,?,?)""",
               (job_id, kind, f"eval_rollover.py --group {spec} {flag}={sweep}",
                label, spec, time.time(), "queued"))

    task = {"job_id": job_id, "kind": kind, "group_spec": spec, "episodes": episodes,
            "checkpoint": checkpoint, "success_threshold": success_threshold,
            "starting_position": posture if posture in ("prone", "supine") else None,
            "run_ids": [r["run_id"] for r in experiment["runs"]]}
    task["embodiment_ages" if kind == "cee" else "embodiment_grid"] = sweep
    start_worker()
    _queue.put(task)
    return dict(db.one("SELECT * FROM jobs WHERE job_id=?", (job_id,)))


def submit_dcee(date, posture, model_name, episodes=40, checkpoint="last",
                success_threshold=0.75, ages="1,3,6,9"):
    """The DCEE: every (actuation age, body age) pair, i.e. len(ages)**2 cells."""
    return _submit_sweep("dcee", date, posture, model_name, episodes, checkpoint,
                         success_threshold, ages)


def submit_cee(date, posture, model_name, episodes=40, checkpoint="last",
               success_threshold=0.75, ages="1,3,6,9"):
    """The CEE: MIMo aged as a whole, act = body, i.e. len(ages) cells."""
    return _submit_sweep("cee", date, posture, model_name, episodes, checkpoint,
                         success_threshold, ages)


def sweep_json(kind, date, posture, model_name):
    """The most recent embodiment-sweep payload of this kind for this experiment, if any."""
    from . import queries
    experiment = queries.experiment(date, posture, model_name)
    if experiment is None:
        return None
    spec = experiment["group_spec"]
    if not spec:
        return None
    row = db.one("""SELECT job_id, run_path, finished_at FROM jobs
                    WHERE kind=? AND state='finished' AND run_path LIKE '%.json'
                      AND cmd LIKE ?
                    ORDER BY finished_at DESC LIMIT 1""", (kind, f"%{spec} %"))
    if row and Path(row["run_path"]).exists():
        return dict(row)
    return None


def dcee_json(date, posture, model_name):
    return sweep_json("dcee", date, posture, model_name)


def cee_json(date, posture, model_name):
    return sweep_json("cee", date, posture, model_name)


def group_json(date, posture, model_name):
    """The most recent --group payload for this experiment, as a job row, if there is one.

    Same shape as sweep_json, because the page links all three the same way: through
    /api/evals/<job_id>/json, which needs the job id and not just the path.
    """
    from . import queries
    experiment = queries.experiment(date, posture, model_name)
    if experiment is None:
        return None
    spec = experiment["group_spec"]
    if not spec:
        return None
    # The spec ends a --group command, where a sweep carries its flags after it. Matching on
    # '%<spec>%' alone would let '..._age1' pick up the job for '..._age1_metabolicpen34'.
    row = db.one("""SELECT job_id, run_path, finished_at FROM jobs
                    WHERE kind='group' AND state='finished' AND run_path LIKE '%.json'
                      AND (cmd LIKE ? OR cmd LIKE ?)
                    ORDER BY finished_at DESC LIMIT 1""", (f"%{spec}", f"%{spec} %"))
    if row and Path(row["run_path"]).exists():
        return dict(row)
    return None


def sweep_payloads(kind="dcee", limit=50):
    """Stored embodiment-sweep payloads of one kind ('dcee' or 'cee'), newest first."""
    rows = db.query("""SELECT job_id, label, run_path, finished_at FROM jobs
                       WHERE kind=? AND state='finished' AND run_path LIKE '%.json'
                       ORDER BY finished_at DESC LIMIT ?""", (kind, limit))
    return [dict(r) for r in rows if r["run_path"] and Path(r["run_path"]).exists()]


def dcee_payloads(limit=50):
    return sweep_payloads("dcee", limit)


def group_jsons(limit=200, run_ids=None, include_superseded=False):
    """Stored --group payloads, newest first, one per (group, checkpoint).

    Since 11.09.2026 a new evaluation strictly replaces the old one (see _supersede), so there is
    normally nothing to fold away here; this stays as the guard for copies written before then or
    left behind by a cleanup that failed. Before that, every job wrote its own '<job_id>.json' and
    the directory kept the history. That history is not what a figure wants, though -- by 11.09.2026
    seven experiments had been evaluated twice, age9 once before laterality was recorded and once
    after, and sac_her_ep200_tf2 at 0 and then 4 successful seeds from the same model_1.zip
    because the protocol changed in between. Offering both means ticking the stale one by accident,
    or counting every seed twice. So the newest payload for a (group, checkpoint) supersedes the
    older ones here. Newest wins even at a different episode count, which is the same rule
    queries.group_eval_summary applies per run, so the bar panel and the experiment page agree.
    A different checkpoint is a different evaluation and is never folded away.

    'include_superseded' returns the older ones too, flagged 'superseded' -- for resolving a job id
    that is already in a URL, not for listing.

    'run_ids' restricts the list to payloads that actually evaluated runs in that selection --
    the bar panel sits on the Analysis page, where offering every evaluation ever made means the
    chart can be built from experiments the page is not showing. Matching is done on the run
    directories inside each payload rather than on the job's label, because a label is free text
    and two experiments can share one.
    """
    rows = db.query("""SELECT job_id, label, run_path, finished_at FROM jobs
                       WHERE kind='group' AND state='finished' AND run_path LIKE '%.json'
                       ORDER BY finished_at DESC LIMIT ?""", (limit,))
    found = [dict(r) for r in rows if r["run_path"] and Path(r["run_path"]).exists()]

    # Read each payload once: both the supersession and the selection filter need it.
    kept, seen = [], set()
    for entry in found:
        try:
            with open(entry["run_path"]) as fh:
                payload = json.load(fh)
        except (OSError, ValueError):
            continue
        key = (payload.get("group"), payload.get("checkpoint"))
        if key in seen:
            if not include_superseded:
                continue
            entry["superseded"] = True
        seen.add(key)
        kept.append((entry, payload))

    if run_ids is None:
        return [entry for entry, _payload in kept]

    wanted = set()
    for run_id in run_ids:
        row = db.one("SELECT path FROM runs WHERE run_id=?", (run_id,))
        if row and row["path"]:
            wanted.add(os.path.abspath(row["path"]))
    if not wanted:
        return []

    matching = []
    for entry, payload in kept:
        dirs = {os.path.abspath(str(Path(row["model"]).parent))
                for row in payload.get("rows", []) if row.get("model")}
        if dirs & wanted:
            entry["n_runs"] = len(dirs)
            entry["n_selected"] = len(dirs & wanted)
            matching.append(entry)
    return matching


def job(job_id):
    row = db.one("SELECT * FROM jobs WHERE job_id=?", (job_id,))
    return dict(row) if row else None


def recent(limit=25):
    return [dict(r) for r in db.query(
        "SELECT * FROM jobs ORDER BY started_at DESC LIMIT ?", (limit,))]


def tail_log(job_id, lines=200):
    path = SETTINGS.log_dir / f"{job_id}.log"
    if not path.exists():
        return ""
    with open(path, errors="replace") as fh:
        return "".join(fh.readlines()[-lines:])


def status():
    with _lock:
        current = dict(_current["task"]) if _current["task"] else None
        started = _current["started"]
    pending = _queue.qsize()
    # ~40 s per 50 episodes, measured. Enough to be worth showing, not enough to promise.
    eta = None
    if current or pending:
        # ~40 s per 50 episodes, measured; a group multiplies that by its seed count.
        seeds = len((current or {}).get("run_ids") or [1])
        per_job = 40.0 * (current or {}).get("episodes", 50) / 50.0 * seeds
        eta = int(per_job * (pending + (1 if current else 0)))
    return {"current": current, "started": started, "pending": pending,
            "concurrency": EVAL_CONCURRENCY, "eta_seconds": eta}


def active_paths():
    """Every run directory, group path and run id the *live* queue still refers to.

    The 'jobs' table is not the answer to "is anything running": the queue lives in memory, so a
    row left 'queued' by an app that has since been restarted is never going to run. This database
    holds several of those from October 2026. What may not be renamed or moved under the worker's
    feet is what is in this set.
    """
    with _lock:
        tasks = [_current["task"]] + list(_queue.queue)
    refs = set()
    for task in tasks:
        if not task:
            continue
        for key in ("group_spec", "model", "run_id", "run_path"):
            if task.get(key):
                refs.add(str(task[key]))
        for run_id in task.get("run_ids") or []:
            refs.add(str(run_id))
    return refs


def sweep_rows(run_id, checkpoint):
    """Every fed-goal result for one checkpoint, for the goal-response chart."""
    rows = db.query("""SELECT policy_goal, rolled, side, rho_mean FROM evals
                       WHERE run_id=? AND checkpoint=? AND policy_goal IS NOT NULL
                       ORDER BY policy_goal""", (run_id, checkpoint))
    return [(r["policy_goal"], r["rolled"], r["side"], r["rho_mean"]) for r in rows]


def latest(run_id, checkpoint=None):
    if checkpoint:
        return db.one("""SELECT * FROM evals WHERE run_id=? AND checkpoint=? AND policy_goal IS NULL
                         ORDER BY created_at DESC LIMIT 1""", (run_id, checkpoint))
    return db.one("""SELECT * FROM evals WHERE run_id=? AND policy_goal IS NULL
                     ORDER BY created_at DESC LIMIT 1""", (run_id,))
