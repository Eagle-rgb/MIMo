""" Does the pelvis lead the shoulder girdle when MIMo rolls? Hip against chest rotation.

24.10.2026 Hypothesis: in every roll MIMo's hip rotates ahead of his chest, i.e. up to side lying
the hip has always turned further than the chest -- "positive" axial rotation, Richter et al.'s
(1989) "Pelvis Leads". The collected Kobayashi CSVs hold only the y displacement of five sites, so
the episodes are replayed (same runs, same seeds 0..9, same deterministic policy and the same
stopping rule as 'kobayashi16_collect_episodes.py') and the orientation of 'hip' and 'chest' is
recorded per step.

The roll angle of a body is atan2(-R[2, 1], R[2, 0]): R[2, 0] is the belly axis against the
vertical (what rho is built from), R[2, 1] the left axis against it. Dropping R[2, 2] removes the
pitch, the same idea as 'MIMoRollOverEnv._roll_cosine'. 0 is supine, +90 lying on his left side;
multiplied by the roll direction (eval_rollover's 'left_up', read at the first rho >= 0.5) it is
positive in the direction of the roll for both sides. The axial rotation is
theta_hip - theta_chest: positive when the pelvis is ahead. 'hip' is the pelvis and 'chest' the
upper trunk the arms hang from; between them sit the three twist joints hip_rot1, hip_rot2 and
chest_rot, +-18 deg each, so MIMo can twist by at most about 54 deg.

24.10.2026 theta_hip - theta_chest is *not* the axial rotation, and is not bounded by those 54 deg:
it peaks at 74.7 deg. Each roll angle is measured about the segment's own long axis, so once the
chest leans sideways (hip_lean1/2 and chest_lean, +-50 deg together) or bends against the hip the
two angles live in different planes. Replaying age 9 runs 0-2 with all eight trunk joints
recorded, the joint chain reproduces the chest frame exactly; at each episode's peak (median
65.4 deg) the twist joints alone give 52.9 and twist plus lean 60.2. With the twist joints pinned
at 18 deg, the chain still allows 73 deg at side lying with a level hip and over 110 deg mid-roll.
The figure's axial rotation is therefore the sum of the three twist joints, sign-flipped so that
positive means the pelvis is ahead (the joints turn the chest against the hip); the roll angles
stay for the question of which segment is turned further. MuJoCo's limits are soft, so the sum
reaches 57-59 deg.

    python results/kobayashi/axial_rotation.py --collect --age 6 --date 26-10-08 \\
        --suffix age6_metabolicpen34 --out results/kobayashi/metabolicpen_age6/axial_rotation.csv
    python results/kobayashi/axial_rotation.py            # figures from the collected CSVs

One MuJoCo env per process; run the collections one after another.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

HERE = os.path.join(ROOT, 'results', 'kobayashi')
DEFAULT_SOURCES = {6: os.path.join(HERE, 'metabolicpen_age6', 'axial_rotation.csv'),
                   9: os.path.join(HERE, 'metabolicpen', 'axial_rotation.csv')}
TWIST_JOINTS = ['robot:hip_rot1', 'robot:hip_rot2', 'robot:chest_rot']
BEND_JOINTS = ['robot:hip_bend1', 'robot:hip_bend2']
HIP_COLOR, CHEST_COLOR = '#7a4fb0', '#1d2633'
# Below this the two girdles count as aligned (Richter's "Aligned Pelvis and Shoulder Girdle").
ALIGNED_DEG = 5.0


# ---------------------------------------------------------------- collection (MuJoCo)

def collect(args):
    import mujoco
    from mimoEnv.eval_rollover import (build_env, load_run_config, LATERALITY_BODIES,
                                       SIDE_LYING_THRESHOLD, ROLL_THRESHOLD)
    from results.kobayashi.kobayashi16_collect_episodes import find_runs, load_policy

    model_dir = args.model_dir or os.path.join(ROOT, 'models', 'roll_over', args.date)
    runs = find_runs(model_dir, args.date, 'supine', args.suffix, run_num=args.run)
    if not runs:
        raise ValueError(f"No runs {args.date}_supine_{args.suffix}_run_* under {model_dir}")
    config = load_run_config(os.path.join(runs[0][1], 'model_1.zip'))
    if args.age is not None:
        config = dict(config, physio_age=args.age, morph_age=args.age)
    env = build_env(config, 'supine', None)
    qadr = {j: env.model.jnt_qposadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, j)]
            for j in TWIST_JOINTS + BEND_JOINTS}

    def angle(body):
        R = env.data.body(body).xmat.reshape(3, 3)
        return np.arctan2(-R[2, 1], R[2, 0])

    rows = []
    for run, root in runs:
        model = load_policy(os.path.join(root, 'model_1.zip'), env, algorithm=config.get('algorithm', 'PPO'))
        n_ok = 0
        for n_try in range(args.num_episodes):
            # Exactly the loop of 'collect_kobayashi_site_y_displacement_series'.
            obs, _ = env.reset(seed=n_try)
            t0 = env.data.time
            rho_max = float(env.unwrapped.get_achieved_goal_cos_mean()[0])
            steps, left_up, done, step = [], None, False, 0
            while True:
                rho = float(env.unwrapped.get_achieved_goal_cos_mean()[0])
                steps.append(dict(step=step, t=(env.data.time - t0) * 1000.0, rho=rho,
                                  hip=angle('hip'), chest=angle('chest'),
                                  **{j.split(':')[1]: env.data.qpos[a] for j, a in qadr.items()}))
                if done:
                    break
                action, _ = model.predict(obs, deterministic=True)
                obs, _, term, trunc, _ = env.step(action)
                step += 1
                rho_max = max(rho_max, float(env.unwrapped.get_achieved_goal_cos_mean()[0]))
                if left_up is None and rho_max >= SIDE_LYING_THRESHOLD:
                    left_up = np.mean([env.data.body(b).xmat.reshape(3, 3)[2, 1] for b in LATERALITY_BODIES])
                rolled = rho_max >= ROLL_THRESHOLD
                done = rolled or term or trunc or step >= args.episode_steps
            n_ok += rolled
            d = pd.DataFrame(steps)
            for body in ('hip', 'chest'):
                d[body] = np.degrees(np.unwrap(d[body].values))
            # Rolled left is left_up < 0, and a left roll has theta > 0. No side lying, no left_up:
            # take the side the hip turned furthest to.
            if left_up is not None:
                sign = 1.0 if left_up < 0 else -1.0
            else:
                sign = 1.0 if d.hip.values[d.hip.abs().values.argmax()] >= 0 else -1.0
            d['hip'] *= sign
            d['chest'] *= sign
            d['twist'] = np.degrees(d[[j.split(':')[1] for j in TWIST_JOINTS]].sum(axis=1)) * sign
            d['run'], d['try_'], d['rolled'], d['left'] = int(run), n_try + 1, rolled, sign > 0
            d['episode'] = n_ok if rolled else 0  # the CSV's 'Episode' numbering
            rows.append(d)
            print(f"run {run} try {n_try + 1}: rolled {rolled}, {step} steps", flush=True)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(args.out, index=False)
    print(f"Wrote {args.out}")


# ---------------------------------------------------------------- per-episode measures

def episodes(df, rolled_only=True):
    """ One dict per episode, side lying at the first step with rho >= 0.5. """
    out = []
    for (run, tr), d in df.groupby(['run', 'try_']):
        if rolled_only and not d.rolled.iloc[0]:
            continue
        d = d.reset_index(drop=True)
        sl = d.index[d.rho >= 0.5]
        if len(sl) == 0:
            continue
        i_sl = sl[0]
        ax = (d.hip - d.chest).values
        tw = -d.twist.values  # positive: pelvis ahead, like ax
        pre = ax[1:i_sl + 1]  # step 0 is the reset pose
        post = ax[i_sl:]

        def first(body, deg):
            idx = np.nonzero(d[body].values >= deg)[0]
            return d.t.values[idx[0]] if len(idx) else np.nan

        if np.all(np.abs(ax[1:]) < ALIGNED_DEG):
            richter = 'aligned'
        elif np.all(pre > -ALIGNED_DEG) and np.all(post > -ALIGNED_DEG):
            richter = 'pelvis'
        elif np.all(pre < ALIGNED_DEG) and np.all(post < ALIGNED_DEG):
            richter = 'shoulder'
        elif (pre.max() > ALIGNED_DEG) and (pre.min() < -ALIGNED_DEG):
            richter = 'changes'
        else:
            richter = 'changes after side lying'
        out.append(dict(run=run, try_=tr, d=d, i_sl=i_sl, t_sl=d.t.values[i_sl],
                        ax0=ax[0], ax_sl=ax[i_sl], ax_max=ax[1:].max(), ax_min_pre=pre.min(),
                        share_pre=np.mean(pre > 0), share_post=np.mean(post > 0),
                        hip_sl=d.hip.values[i_sl], chest_sl=d.chest.values[i_sl],
                        t45_hip=first('hip', 45), t45_chest=first('chest', 45),
                        t90_hip=first('hip', 90), t90_chest=first('chest', 90),
                        tw_sl=tw[i_sl], tw_max=tw[1:].max(), tw_min_pre=tw[1:i_sl + 1].min(),
                        twist_corr=np.corrcoef(ax, tw)[0, 1] if np.std(ax) > 0 else np.nan,
                        richter=richter))
    return out


def summary(label, es):
    n = len(es)
    g = lambda key: np.array([e[key] for e in es])
    lead45 = g('t45_chest') - g('t45_hip')
    lead90 = g('t90_chest') - g('t90_hip')
    print(f"\n== {label}: {n} rolls")
    print(f"  axial rotation at reset      median {np.median(g('ax0')):+.1f} deg "
          f"(range {g('ax0').min():+.1f} .. {g('ax0').max():+.1f})")
    print(f"  hip ahead at side lying      {np.sum(g('ax_sl') > 0)}/{n}; axial rotation there "
          f"median {np.median(g('ax_sl')):.1f} deg, IQR {np.percentile(g('ax_sl'), 25):.1f}..{np.percentile(g('ax_sl'), 75):.1f}, "
          f"min {g('ax_sl').min():+.1f}")
    print(f"  hip ahead at every step to SL {np.sum(g('share_pre') == 1)}/{n}; "
          f"never behind by > {ALIGNED_DEG:g} deg {np.sum(g('ax_min_pre') > -ALIGNED_DEG)}/{n}; "
          f"median share of steps {np.median(g('share_pre')):.2f}, min {g('share_pre').min():.2f}")
    print(f"  most negative axial rotation before SL: median {np.median(g('ax_min_pre')):+.1f}, "
          f"min {g('ax_min_pre').min():+.1f} deg")
    print(f"  peak hip - chest             median {np.median(g('ax_max')):.1f}, max {g('ax_max').max():.1f} deg")
    print(f"  twist joints (axial rotation): pelvis ahead at side lying {np.sum(g('tw_sl') > 0)}/{n}, "
          f"median {np.median(g('tw_sl')):.1f} deg, IQR {np.percentile(g('tw_sl'), 25):.1f}..{np.percentile(g('tw_sl'), 75):.1f}; "
          f"never < -{ALIGNED_DEG:g} deg before SL {np.sum(g('tw_min_pre') > -ALIGNED_DEG)}/{n}; "
          f"peak median {np.median(g('tw_max')):.1f}, max {g('tw_max').max():.1f} deg")
    print(f"  hip reaches 45 deg first     {np.sum(lead45 > 0)}/{np.sum(np.isfinite(lead45))}, "
          f"lead median {np.nanmedian(lead45):.0f} ms; 90 deg first {np.sum(lead90 > 0)}/{np.sum(np.isfinite(lead90))}, "
          f"lead median {np.nanmedian(lead90):.0f} ms")
    print(f"  hip ahead after SL (to rho 0.95): median share {np.median(g('share_post')):.2f}, "
          f"all steps {np.sum(g('share_post') == 1)}/{n}")
    print(f"  time to side lying           median {np.median(g('t_sl')):.0f} ms")
    print(f"  corr(hip - chest, twist joints) median {np.nanmedian(g('twist_corr')):+.3f}")
    rc = pd.Series([e['richter'] for e in es]).value_counts()
    print("  Richter head-trunk: " + ", ".join(f"{k} {v} ({100 * v / n:.0f} %)" for k, v in rc.items()))


# ---------------------------------------------------------------- figure

def resample(e, n=101):
    """ hip, chest and twist joints on 0..100 % of the time from start to side lying. """
    d = e['d'].iloc[:e['i_sl'] + 1]
    s = np.linspace(0, 1, n)
    x = d.t.values / d.t.values[-1]
    out = {k: np.interp(s, x, d[k].values) for k in ('hip', 'chest')}
    out['twist'] = np.interp(s, x, -d.twist.values)
    return out


def figure(data, out_dir, width):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from results.kobayashi.kobayashi16_figures import setup_style, save, INK, MUTED, LINE, AGE_COLORS

    setup_style()
    ages = sorted(data)
    fig, axes = plt.subplots(len(ages), 3, figsize=(width, 2.15 * len(ages) + 0.35),
                             gridspec_kw=dict(width_ratios=[1.15, 1.15, 1.0]))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.93, bottom=0.085, wspace=0.42, hspace=0.6)
    s = np.linspace(0, 100, 101)
    for row, age in zip(np.atleast_2d(axes), ages):
        es = data[age]
        rs = [resample(e) for e in es]
        hip = np.array([r['hip'] for r in rs])
        chest = np.array([r['chest'] for r in rs])
        twist = np.array([r['twist'] for r in rs])

        a = row[0]
        for arr, c, lab in ((hip, HIP_COLOR, 'hip (pelvis)'), (chest, CHEST_COLOR, 'chest (shoulder girdle)')):
            a.fill_between(s, *np.percentile(arr, [25, 75], axis=0), color=c, alpha=0.18, lw=0)
            a.plot(s, np.median(arr, axis=0), color=c, lw=1.8, label=lab)
        a.set_xlim(0, 100)
        a.set_ylim(-10, 120)
        a.set_yticks([0, 45, 90])
        a.set_ylabel('roll angle [deg]')
        a.set_title(f'{age} m.o. (n = {len(es)}): roll angle', loc='left')
        if age == ages[0]:
            a.legend(loc='upper left', handlelength=1.2, borderaxespad=0.1)

        a = row[1]
        for tr in twist:
            a.plot(s, tr, color=AGE_COLORS[age], lw=0.5, alpha=0.18)
        a.plot(s, np.median(twist, axis=0), color=INK, lw=1.8)
        a.axhline(0, color=MUTED, lw=0.9)
        # The three twist joints between hip and chest, +-18 deg each.
        a.axhline(54, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        a.text(2, 56, 'joint limit 3 x 18 deg', fontsize=7, color=MUTED, va='bottom')
        a.set_xlim(0, 100)
        a.set_ylim(-36, 66)  # age 9 run 10 try 6 reaches -33.5 (chest leads first)
        a.set_yticks([-30, -15, 0, 15, 30, 45, 60])
        a.set_ylabel('twist joints [deg]')
        a.set_title('axial rotation', loc='left')
        n_ok = sum(e['tw_min_pre'] > -ALIGNED_DEG for e in es)
        #a.text(98, -17, f'hip never > {ALIGNED_DEG:g} deg behind: {n_ok}/{len(es)}', ha='right',
        #       va='bottom', fontsize=7, color=MUTED)

        a = row[2]
        t_hip = np.array([e['t45_hip'] for e in es])
        t_chest = np.array([e['t45_chest'] for e in es])
        hi = np.nanmax([t_hip, t_chest]) * 1.08
        hi = 500
        a.plot([0, hi], [0, hi], color=LINE, lw=1.0)
        a.scatter(t_hip, t_chest, s=7, color=AGE_COLORS[age], alpha=0.6, lw=0)
        a.set_xlim(0, hi)
        a.set_ylim(0, hi)
        a.set_aspect('equal', adjustable='box')
        a.set_xlabel('hip at 45 deg [ms]')
        a.set_ylabel('chest at 45 deg [ms]')
        a.set_title('first to 45 deg', loc='left')
        n_first = np.sum(t_chest > t_hip)
        #a.text(0.96 * hi, 0.04 * hi, f'hip first: {n_first}/{len(es)}', ha='right', va='bottom', fontsize=7, color=MUTED)
    for a in np.atleast_2d(axes)[-1, :2]:
        a.set_xlabel('time to side lying [%]')
    os.makedirs(out_dir, exist_ok=True)
    save(fig, out_dir, 'axial_rotation')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--collect', action='store_true', help="Replay episodes and write --out.")
    p.add_argument('--age', type=float, help="Age to build MIMo at (default: the run's own).")
    p.add_argument('--date')
    p.add_argument('--suffix')
    p.add_argument('--run', type=int, help="Only this run number.")
    p.add_argument('--model_dir')
    p.add_argument('--num_episodes', type=int, default=10)
    p.add_argument('--episode_steps', type=int, default=500)
    p.add_argument('--out')
    p.add_argument('--summary', nargs='*', default=[], metavar='LABEL=CSV',
                   help="Print the per-episode measures of further collected CSVs, e.g. a baseline.")
    p.add_argument('--out_dir', default=os.path.join(HERE, 'figures'))
    p.add_argument('--width', type=float, default=5.6)
    args = p.parse_args()

    if args.collect:
        collect(args)
        sys.exit(0)

    data = {}
    for age, path in DEFAULT_SOURCES.items():
        data[age] = episodes(pd.read_csv(path))
        summary(f'{age} m.o.', data[age])
    for item in args.summary:
        label, path = item.split('=', 1)
        df = pd.read_csv(path)
        summary(label, episodes(df))
        failed = episodes(df, rolled_only=False)
        if len(failed) > len(episodes(df)):
            summary(label + ' (all episodes reaching side lying)', failed)
    figure(data, args.out_dir, args.width)
