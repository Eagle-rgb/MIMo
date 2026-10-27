""" This file i"""
import os
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import argparse
from results.tb_plot_utils import load_tensorboard_runs, interpolate_runs_to_dict
import pandas as pd
import results.icdlplot as icdlplot
from results.utils import DATE_FORMAT, valid_date

# --- Configuration ---
TAGS_TO_LOAD = ["rollout/ep_rew_mean", "rollout/success_rate", "rollout/side_lying_success_rate", "rollout/ctrl_cost", "rollout/ep_rho_max_mean"]
N_POINTS = 500  # Resolution of the x axis

# icdlplot.COLORS is a dict over the ages (1/3/6/9), no longer a list. Coloured by position
# the four entries are exactly the age ramp slate -> tab:orange; anything beyond four curves
# continues into icdlplot's own series cycle (22.10.2026 -- it was a hand-typed tab chain, which
# is a fifth palette on a page that already carries the house one). Age 1 is icdlplot's SLATE and
# is already in the ramp, so the cycle contributes it only once.
PALETTE = (list(icdlplot.COLORS.values())
           + [c for c in icdlplot.CYCLE if c not in icdlplot.COLORS.values()])

def ink(index, overrides=None):
    """ The colour of curve 'index': the one picked explicitly, else its position in the palette. """
    if overrides and index < len(overrides) and overrides[index]:
        return overrides[index]
    return PALETTE[index % len(PALETTE)]

def get_model_training_data_aggregated(dates, suffixes, haltungen, tags, xmax, dir='.'):
    """ Expects 'dates', 'suffixes', 'haltungen' and 'tags' of
    equal size. Loads data for each model training. Normalizes and
    fits to a sigmoid. Returns a list matching the size of the
    parameter lists containing entries with normlization statistics
    and sigmoid parameters. """
    all_model_data = load_tensorboard_runs(base_dir=os.path.abspath(dir), tags=tags, date_filter=dates, suffix_filter=suffixes)
    # list of individual model training data.
    model_data = []
    n_models = len(dates)

    if all_model_data.empty:
        raise ValueError

    for i in range(n_models):
        date = dates[i]
        suffix = suffixes[i]
        haltung = haltungen[i]
        tag = tags[i]

        # 'df_model' still has many runs. We need to average over runs.
        df_model = all_model_data[(all_model_data['Date']==date) &
                              (all_model_data['Suffix']==suffix) &
                              (all_model_data['Haltung']==haltung) &
                              (all_model_data['Tag']==tag)]
        
        if df_model.empty:
            raise ValueError(f"No data found for date {date}, suffix {suffix}, haltung {haltung}, tag {tag}")
        
        df_stats = interpolate_runs_to_dict(df_model, n_points=N_POINTS, min_step=0, max_step=xmax)
        values = df_stats['mean']
        steps = df_stats['steps']
        std = df_stats['std']

        num_runs = len(df_model['Run'].unique())

        entry = {
            'model_idx': i,
            'value': values,
            'step': steps,
            'std': std,
            'num_runs': num_runs,
            # The interpolated individual runs, {run_id: values}. Only '--individual' draws them.
            'runs': df_stats['runs'],
        }

        model_data.append(entry)

    return model_data

def plot_data(data, labels: list[str], max_x: int, save_file: str, append_num_runs_to_label: bool=False,
              legend_title: str=None, ylabel: str="Mean Success Rate", ncol: int=2,
              colors: list[str]=None, individual: bool=False):
    x_axis = np.linspace(0, max_x, N_POINTS)

    # (5.6,3) is the default to use in my thesis for a 2col plot.
    width = 5.6
    if ncol == 1:
        width *= 0.48
    plt.figure(figsize=(width,3))
    color_idx = 0

    for model_data in data:
        model_idx = model_data['model_idx']
        values = model_data['value']
        label = labels[model_idx]

        if individual:
            # One curve per run, no mean and no band. With a single model the curve is named
            # after its run, with several the model comes first -- otherwise a legend of nothing
            # but 'run 0' does not say which model each one belongs to.
            for run_id in sorted(model_data['runs'].keys()):
                run_label = f"run {run_id}" if len(data) == 1 else f"{label}, run {run_id}"
                plt.plot(x_axis, model_data['runs'][run_id], label=run_label,
                         color=ink(color_idx, colors))
                color_idx += 1
            continue

        if append_num_runs_to_label:
            label += f", {model_data['num_runs']} runs"

        plt.plot(x_axis, values, label=label, color=ink(color_idx, colors))
        # Prevent drawing over 1.0 or under 0.0 for success rate.
        std_min = np.clip(values - model_data['std'], 0.0, 1.0)
        std_max = np.clip(values + model_data['std'], 0.0, 1.0)
        plt.fill_between(x_axis, std_min, std_max, alpha=0.15, color=ink(color_idx, colors))
        color_idx += 1

    if legend_title:
        plt.legend(title=legend_title)
    else:
        plt.legend()
    plt.xlabel('Steps')
    plt.ylabel(ylabel)
    # 22.10.2026 No plt.grid() here: it drew a grid on both axes, over the dashed horizontal one
    # icdlplot.py turns on for every figure, so the learning curves carried a different grid than
    # the DCEE grid and the success bars they sit beside in the thesis.
    plt.tight_layout()
    plt.savefig(f'{save_file}.pdf',
                dpi=300,
                bbox_inches='tight',
                format='pdf')

# --- Start ---
if __name__ == "__main__":
        # 0. Load the arguments: date and model suffix.
    # '--date' and '--suffix' are optional parameters used to filter which training
    # data to include in the plot. '--date' may be specified and is specified followed
    # by a date in 'yy-mm-dd' format. If a date is specified, this date is used in
    # the output .png file name.
    # '--suffix' is specified by following it up with
    # a list of suffixes that should be allowed. If exactly one suffix is specified, then
    # this suffix is included in the output .png file name.
    parser = argparse.ArgumentParser()
    max_models = 8

    parser.add_argument('--name', required=True, type=str, help=f"Output filename")
    parser.add_argument('--num_runs_in_label', action='store_true', help=f"Suffix label " \
                        "with number of runs.")
    parser.add_argument('--legend_title', type=str, required=False, help="Title for legend.")
    parser.add_argument('--tag', type=str, default="rollout/success_rate", required=False,
                        help="Tag to load. Default: rollout/success_rate.")
    parser.add_argument('--ylabel', type=str, default="Mean Success Rate", help="y label")
    parser.add_argument("--ncol", type=int, default=2, choices=[1,2], help="Width of this (1 or 2)")
    parser.add_argument("--individual", action='store_true',
                        help="Draw every seed as its own curve instead of the mean with a std "
                             "band. --num_runs_in_label has no effect then: the legend names "
                             "the runs one by one.")
    parser.add_argument("--colors", type=str, default=None,
                        help="Comma separated colours, one per model, e.g. "
                             "'tab:gray,#aa805a,tab:orange'. Empty entries keep the default "
                             "palette (the icdlplot age ramp, then the tab chain).")

    for i in range(1,max_models+1):
        parser.add_argument(f'--date{i}', required=i==1, type=valid_date, help=f"Date of the runs {i}")
        parser.add_argument(f'--suffix{i}', required=i==1, type=str, help=f"Model name suffix {i}")
        parser.add_argument(f'--label{i}', required=i==1, type=str, help=f"Label for model {i}")
        parser.add_argument(f'--haltung{i}', required=i==1, type=str, choices=['prone', 'supine'], help=f"Haltung of model {i}")
        #parser.add_argument(f'--tag{i}', required=i==1, choices=['success_rate'], help=f"Tag to load for model {i}")
    args = parser.parse_args()
    dates = []
    suffixes = []
    labels = []
    haltungen = []
    tags = []

    for i in range(1,max_models+1):
        suffix = getattr(args, f'suffix{i}')
        if suffix is None:
            break
        
        date = getattr(args, f'date{i}')

        # default to date1 if not specified.
        if date is None:
            date = dates[0]
        else:
            date = date.strftime(DATE_FORMAT)


        
        label = getattr(args, f'label{i}')
        if label is None:
            raise ValueError(f"No label provided for model {i}")
        
        haltung = getattr(args, f'haltung{i}')

        # default to haltung1 if not specified.
        if haltung is None:
            haltung = haltungen[0]
        
        #tag = getattr(args, f'tag{i}')
        #if suffix is None:
        #    raise ValueError(f"No tag provided for model {i}")
        
        dates.append(date)
        suffixes.append(suffix)
        labels.append(label)
        haltungen.append(haltung)
        tags.append(args.tag)

    if len(dates) == 0:
        raise ValueError("No models specified...")
    
    data: pd.DataFrame = get_model_training_data_aggregated(dates, suffixes, haltungen, tags, 1e6)
    colors = [c.strip() or None for c in args.colors.split(',')] if args.colors else None
    plot_data(data, labels, 1e6, args.name, args.num_runs_in_label, args.legend_title, args.ylabel,
              args.ncol, colors, args.individual)