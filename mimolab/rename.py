"""Renaming an experiment: its run directories and every reference the index holds to them.

A plain ``mv`` is not enough here, and what it loses it loses silently. The directory name *is*
the experiment's identity in this app: ``runs.run_id`` is the path relative to ``models/``,
``scalars``, ``event_files`` and ``evals`` are keyed on it, ``jobs.cmd`` carries the ``--group``
path that the experiment page matches its stored payload by, and the payloads under
``.mimolab/evals/`` hold an absolute path to every seed's checkpoint -- those are an output, not a
cache, because ``results/plot_eval_success.py`` draws the thesis figure straight from them.

After an ``mv``, ``indexer.reindex()`` prunes ``runs``, ``scalars`` and ``event_files`` for the
directory that disappeared and indexes the new one -- but it never touched ``evals``, so every
stored evaluation would be left keyed on a run id that no longer exists. The experiment page would
then show a freshly indexed experiment with no results, while its numbers sat in the database
unreachable. So the rename is one operation over all of it: move the directories, rewrite the
rows, rewrite the payloads.

Nothing here writes into ``data.yml``. That file records the hyperparameters of the run, and
``save_model`` is on ``illustrations.py``'s deliberate exclusion list -- it describes the
invocation, not the model -- so the name lives in the path and nowhere else. A rename therefore
cannot change what the run *is*, which is the reason it is safe at all.

Granularity is the experiment, i.e. every seed at once. A single seed cannot be renamed on
purpose: the name is what groups seeds into an experiment, so renaming one would split it off
into an experiment of its own with one seed, no ``--group`` path and a `No safe --group path`
notice on both halves.

Two things are deliberately left alone. The logs under ``.mimolab/logs/`` keep the old paths: a
log is the record of a command that really ran with those arguments, and rewriting it would
falsify it. And the H.264 cache in ``.mimolab/videos/`` is keyed on (path, mtime, size), so a
rename invalidates the entries for these runs and the next view transcodes once more.
"""

import json
import os
import re
from pathlib import Path

from . import db, evals, indexer
from .config import SETTINGS

# What may stand in a model name. The run directory holds it verbatim and the index parses it
# back out with indexer.RUN_DIR_RE, so anything outside this would come back as one of the
# unparseable video directories: no date, no seed index, posture guessed from a substring.
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]*$")

# A name ending in a seed suffix is refused rather than escaped. RUN_DIR_RE's name group is
# non-greedy with an optional '_run_<i>' tail, so 'foo_run_3' parses as seed 3 of 'foo' whenever
# the directory carries no suffix of its own -- the bare group directory and seed 3 would collide.
SEED_TAIL_RE = re.compile(r"_run_\d+$")


def check_name(name):
    """Raise unless *name* can be a model name that survives the trip through a path."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("the new name is empty")
    if name != name.strip():
        raise ValueError("the new name has leading or trailing whitespace")
    if not NAME_RE.match(name):
        raise ValueError(f"'{name}': a run directory holds the name verbatim, so it may contain "
                         "only letters, digits, '_', '.', '+' and '-', and must start with a "
                         "letter or digit")
    if SEED_TAIL_RE.search(name):
        raise ValueError(f"'{name}' ends in a seed suffix: the index would read it as seed "
                         f"{SEED_TAIL_RE.search(name).group(0)[5:]} of a shorter experiment")
    return name


def retarget(dirname, old_name, new_name):
    """The directory name *dirname* with its model-name component replaced.

    Verifies the result parses back the way it has to -- same date, same posture, same seed index,
    the new name -- rather than trusting the string surgery. That assertion is the whole guard
    against renaming an experiment into something the index cannot read.
    """
    match = indexer.RUN_DIR_RE.match(dirname)
    if not match:
        raise ValueError(f"'{dirname}' does not follow <date>_<posture>_<name>[_run_<i>]")
    date, posture, name, seed = match.groups()
    if name != old_name:
        raise ValueError(f"'{dirname}' is not a directory of '{old_name}' -- it reads '{name}'")
    out = f"{date}_{posture}_{new_name}" + ("" if seed is None else f"_run_{seed}")
    back = indexer.RUN_DIR_RE.match(out)
    if not back or back.groups() != (date, posture, new_name, seed):
        raise ValueError(f"'{out}' would not index back as '{new_name}'")
    return out


class _Rewriter:
    """Rewrites any reference to the renamed directories, in one pass.

    Every affected directory is ``<stem>`` or ``<stem>_run_<i>`` for one stem, so substituting the
    stem alone covers the ``--group`` path, the seed directories and the checkpoint paths under
    them. Two forms are needed: the absolute path, and the bare directory name, which is how
    ``rows[].run`` in a payload spells it.

    One pass, through a single alternation, rather than a ``str.replace`` per pair. A chain of
    replacements rewrites its own output: renaming 'demo' to 'demo_v2' substituted the absolute
    stem, and the bare-name pair then matched the *result* -- 'demo_v2' contains 'demo' -- and
    produced 'demo_v2_v2'. Every rename whose new name extends the old one hit that, which is the
    common case, since that is what correcting a typo in a number looks like.
    """

    def __init__(self, moves):
        subs = {}
        for src, dst in moves:
            src_stem = SEED_TAIL_RE.sub("", str(src))
            dst_stem = SEED_TAIL_RE.sub("", str(dst))
            subs[src_stem] = dst_stem
            subs[os.path.basename(src_stem)] = os.path.basename(dst_stem)
        self.subs = subs
        # Longest first: an alternation takes the first branch that matches at a position, so the
        # absolute path has to be offered before the bare name it ends with.
        self._pattern = re.compile("|".join(
            re.escape(key) for key in sorted(subs, key=len, reverse=True)))

    def apply(self, text):
        if not text:
            return text
        return self._pattern.sub(lambda m: self.subs[m.group(0)], text)


def plan(date, posture, model_name, new_name):
    """What a rename would do, with every reason it cannot be done.

    Returns a dict; raises ValueError or KeyError when the rename is refused. Read it before
    calling :func:`rename`, which plans again itself -- the plan is the preview, not a token.
    """
    from . import queries

    check_name(new_name)
    if new_name == model_name:
        raise ValueError("that is the current name")

    experiment = queries.experiment(date, posture, model_name)
    if experiment is None:
        raise KeyError(f"no experiment '{model_name}' ({posture}, {date})")

    moves, run_ids, seen = [], [], set()
    for run in experiment["runs"]:
        src = Path(run["path"])
        moves.append((src, src.with_name(retarget(src.name, model_name, new_name))))
        run_ids.append(run["run_id"])
        seen.add(src)

    # Seed directories the index does not know about travel along. A seed whose scp failed leaves
    # an empty directory: the indexer skips it (no data.yml) but group_spec() still globs it, and
    # the mismatch is exactly how 'No safe --group path for this experiment' happens. Leaving it
    # behind under the old name would carry that problem over to the new name and leave a stray
    # directory that looks like an experiment of its own.
    unindexed = []
    for parent in sorted({src.parent for src, _ in moves}):
        if not parent.is_dir():
            continue
        for path in sorted(parent.iterdir()):
            if path in seen or not path.is_dir():
                continue
            try:
                target = retarget(path.name, model_name, new_name)
            except ValueError:
                continue                      # another experiment, or not a run directory
            moves.append((path, path.with_name(target)))
            unindexed.append(str(path))
            seen.add(path)

    missing = [str(src) for src, _ in moves if not src.is_dir()]
    if missing:
        raise ValueError("indexed but not on disk: " + ", ".join(missing))
    taken = [dst.name for _, dst in moves if dst.exists()]
    if taken:
        # Named, not counted: on a collision it matters *which* directories are in the way, and
        # the message goes into a form field, so it is the first few and the total.
        raise ValueError(f"'{new_name}' is taken -- {len(taken)} directories exist already, "
                         f"among them " + ", ".join(sorted(taken)[:3]))

    # Only the live queue can block, not the 'jobs' table. The queue is in memory, so rows left
    # 'queued' by an app that has since been restarted are never going to run -- refusing on those
    # would block a rename forever. There are such rows in this database.
    active = evals.active_paths()
    busy = sorted({ref for ref in active
                   for src, _ in moves if ref == str(src) or ref.startswith(str(src) + os.sep)}
                  | {ref for ref in active for rid in run_ids if ref == rid})
    if busy:
        raise ValueError("an evaluation in the queue still refers to these runs: "
                         + ", ".join(busy))

    rewriter = _Rewriter(moves)
    payloads = []
    stems = {re.sub(SEED_TAIL_RE, "", str(src)) for src, _ in moves}
    for path in sorted(SETTINGS.eval_dir.glob("*.json")):
        try:
            with open(path) as fh:
                payload = json.load(fh)
        except (OSError, ValueError):
            continue
        # Matched on the payload's own group path, not on a text search: that keeps the rewrite
        # inside payloads that really evaluated this experiment, so replacing a bare directory
        # name cannot reach an experiment of the same name in another collection.
        if str(payload.get("group") or "") in stems:
            payloads.append(str(path))

    marks = ",".join("?" * len(run_ids)) or "NULL"
    n_evals = db.one(f"SELECT COUNT(*) n FROM evals WHERE run_id IN ({marks})", run_ids)["n"]
    n_scalars = db.one(f"SELECT COUNT(*) n FROM scalars WHERE run_id IN ({marks})", run_ids)["n"]
    jobs = [r["job_id"] for r in db.query("SELECT job_id, cmd, run_path FROM jobs")
            if rewriter.apply(r["cmd"]) != r["cmd"]
            or rewriter.apply(r["run_path"]) != r["run_path"]]

    return {
        "date": date, "posture": posture, "old_name": model_name, "new_name": new_name,
        "moves": [(str(src), str(dst)) for src, dst in moves],
        "run_ids": run_ids, "unindexed": unindexed, "payloads": payloads,
        "n_runs": len(experiment["runs"]), "n_evals": n_evals, "n_scalars": n_scalars,
        "jobs": jobs,
        "href": f"/experiment?posture={posture}&name={new_name}"
                + (f"&date={date}" if date else ""),
    }


def rename(date, posture, model_name, new_name):
    """Rename one experiment. Returns the executed plan, with what was rewritten filled in.

    Order is directories, then database, then payloads. A failed move is undone before raising,
    and so is a failed database write -- the index can be rebuilt from ``models/`` at any time,
    but only if ``models/`` is in one piece, so the filesystem is what gets put back. A payload
    that cannot be rewritten is reported instead of unwinding the rename: the database is already
    consistent at that point, and the fix is one file.
    """
    if SETTINGS.offline:
        raise RuntimeError("offline mode: this is a browsing copy of models/, so it is read-only")

    report = plan(date, posture, model_name, new_name)
    moves = [(Path(src), Path(dst)) for src, dst in report["moves"]]
    rewriter = _Rewriter(moves)
    done = []
    try:
        for src, dst in moves:
            os.rename(src, dst)
            done.append((src, dst))
    except OSError as exc:
        for src, dst in reversed(done):
            try:
                os.rename(dst, src)
            except OSError:
                pass
        raise RuntimeError(f"could not rename {src} -> {dst}: {exc}; nothing was changed")

    try:
        _rewrite_index(moves, rewriter, report)
    except Exception:
        for src, dst in reversed(done):
            try:
                os.rename(dst, src)
            except OSError:
                pass
        raise

    rewritten, failed = [], []
    for path in report["payloads"]:
        try:
            text = Path(path).read_text()
            tmp = Path(path).with_suffix(".json.part")
            tmp.write_text(rewriter.apply(text))
            tmp.replace(path)
            rewritten.append(path)
        except OSError as exc:
            failed.append(f"{path}: {exc}")
    report["payloads_rewritten"] = rewritten
    report["payload_errors"] = failed
    return report


def _rewrite_index(moves, rewriter, report):
    """Carry the rename into the index, in one transaction."""
    models_root = str(SETTINGS.models_root)
    conn = db.connect()
    with conn:                                   # commits, or rolls back on an exception
        for src, dst in moves:
            old_id = os.path.relpath(str(src), models_root)
            new_id = os.path.relpath(str(dst), models_root)
            if not conn.execute("SELECT 1 FROM runs WHERE run_id=?", (old_id,)).fetchone():
                continue                         # an unindexed sibling: nothing to carry over
            conn.execute("UPDATE scalars SET run_id=? WHERE run_id=?", (new_id, old_id))
            conn.execute("UPDATE evals SET run_id=? WHERE run_id=?", (new_id, old_id))
            conn.execute("UPDATE event_files SET run_id=? WHERE run_id=?", (new_id, old_id))
            conn.execute("UPDATE runs SET run_id=?, path=?, model_name=? WHERE run_id=?",
                         (new_id, str(dst), report["new_name"], old_id))

        # A job's label is the only place the bare model name appears, and it appears there as
        # free text ("<name> (supine, 18 seeds)", "<name> / model_1.zip"). Rewriting it is
        # anchored at the start and must be followed by a separator: a bare 'age9' substituted
        # anywhere in free text would also hit 'age9_metabolicpen34'.
        label_re = re.compile(r"^" + re.escape(report["old_name"]) + r"(?=\s|$)")
        for row in conn.execute("SELECT job_id, label FROM jobs").fetchall():
            if row["label"] and label_re.match(row["label"]):
                conn.execute("UPDATE jobs SET label=? WHERE job_id=?",
                             (label_re.sub(report["new_name"], row["label"]), row["job_id"]))

        # Paths inside the remaining text columns. event_files.path is the key the incremental
        # indexer compares (path, mtime, size) against, so leaving it would re-parse every event
        # file of the experiment on the next pass and leave the old rows behind as well.
        for table, key, columns in (("event_files", "path", ("path",)),
                                    ("evals", "eval_id", ("raw",)),
                                    ("jobs", "job_id", ("cmd", "run_path"))):
            for row in conn.execute(f"SELECT {key}, {','.join(columns)} FROM {table}").fetchall():
                updates = {c: rewriter.apply(row[c]) for c in columns
                           if row[c] and rewriter.apply(row[c]) != row[c]}
                if updates:
                    sets = ",".join(f"{c}=?" for c in updates)
                    conn.execute(f"UPDATE {table} SET {sets} WHERE {key}=?",
                                 list(updates.values()) + [row[key]])


def main(argv=None):
    """python -m mimolab.rename --posture=supine --name=<old> --to=<new> [--date=yy-mm-dd]

    The same function the Rename panel calls, for a rename from the console. One difference, and
    it is the reason the panel exists: the queue lives in the server's memory, so a separate
    process cannot see it and :func:`plan`'s guard against renaming runs out from under a running
    evaluation does not apply here. Check the app's queue first, or use the panel.
    """
    import argparse

    from .config import configure

    parser = argparse.ArgumentParser(prog="mimolab.rename", description=__doc__.split("\n\n")[0])
    parser.add_argument("--mimo-root", default=None)
    parser.add_argument("--models-root", default=None)
    parser.add_argument("--posture", required=True, choices=("prone", "supine"))
    parser.add_argument("--name", required=True, help="the experiment's current model name")
    parser.add_argument("--to", required=True, dest="new_name", help="the new model name")
    parser.add_argument("--date", default=None, help="yy-mm-dd; omit for an undated experiment")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    args = parser.parse_args(argv)

    configure(mimo_root=args.mimo_root, models_root=args.models_root)
    db.reset_connection()

    try:
        if args.dry_run:
            report = plan(args.date, args.posture, args.name, args.new_name)
        else:
            report = rename(args.date, args.posture, args.name, args.new_name)
    except (ValueError, KeyError, RuntimeError) as exc:
        print(f"refused: {exc}")
        return 1

    for src, dst in report["moves"]:
        print(f"  {os.path.basename(src)}  ->  {os.path.basename(dst)}")
    print(f"\n{len(report['moves'])} directories"
          f" ({len(report['unindexed'])} not in the index),"
          f" {report['n_runs']} indexed runs, {report['n_scalars']} curve rows,"
          f" {report['n_evals']} stored evaluations,"
          f" {len(report['jobs'])} job rows, {len(report['payloads'])} payloads")
    if args.dry_run:
        print("\n--dry-run: nothing was changed")
    else:
        for err in report.get("payload_errors", []):
            print(f"payload not rewritten -- {err}")
        print(f"\nrenamed to '{report['new_name']}'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
