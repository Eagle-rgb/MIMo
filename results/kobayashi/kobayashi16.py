"""
Kobayashi, Watanabe & Taga (2016) limb-coordination analysis of MIMo's supine-to-prone rolls.

Reads the episodes written by 'kobayashi16_collect_episodes.py' (lateral displacement of TR and
the four wrists/ankles in mm, sampled every 10 ms) and, per episode:

1. crops at side lying, relabels the limbs ipsilateral/contralateral and mirrors the episode so
   the roll is in +y,
2. low-passes every marker at 6 Hz (4th-order Butterworth, zero phase), as in the paper,
3. fits a sigmoid to each min-max normalised displacement (fractional logit, 'glmfit_logit');
   T is the time of the sigmoid's midpoint and V its maximal slope; an episode whose TR fit has
   R^2 < 0.6 is dropped, and so is one where a moving limb's fit has R^2 <= 0.6 (--min_limb_r2),
4. classifies IA/IL as stationary or moving by their net displacement per time in a window
   around T_TR (support pattern, Fig. 5) and the timing of every moving limb against T_TR
   (movement pattern, Table 1, plus the CL-leading variants B*, D*, E*, F*).

The paper's thresholds (100 mm/s in a +-250 ms window, Th = 250 ms) are for infants.
03.11.2026 The stationary test uses them as they are (--thresh 100, --range 250); the synchronous
band Th is its own parameter (--th), set by Kobayashi's own rule (10 % of the maximum dT of the
moving limbs) on MIMo's data, see DEFAULT_TH.
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from results.signal_utils import smooth_x_butterworth, glmfit_logit

SUPPORT_PATTERNS = [
    'Two Stationary',
    'Stationary IA',
    'Stationary IA - IL moving backward',
    'Stationary IL',
    'Stationary IL - IA moving backward',
    'No stationary'
]

MOVEMENT_PATTERNS = [
    'A', 'B', 'C', 'D', 'E', 'F', 'R'
]

# Kobayashi's patterns plus their variants with CL leading; see 'classify_movement_extended'.
MOVEMENT_PATTERNS_EXTENDED = [
    'A', 'B', 'C', 'D', 'E', 'F', 'B*', 'D*', 'E*', 'F*', 'R'
]

# Episodes with this many samples or fewer before side lying are skipped. filtfilt with a
# 4th-order filter needs more than 3 * 5 = 15 samples to pad; at 10 ms this is 0.26 s.
MIN_SAMPLES = 26
# 29.10.2026 Kobayashi's exclusion of a moving limb whose sigmoid fit has R^2 <= 0.6, now the
# default everywhere (was opt-in on 28.10.2026). It drops about half of MIMo's rolls, almost all
# through a U-shaped IA; see 'analysis_kobayashi'.
MIN_LIMB_R2 = 0.6
# 03.11.2026 Th, the half-width of the synchronous band for the timing of the moving limbs, is
# now its own parameter instead of T_H (the stationary window). Kobayashi: "Th was set such that
# Th was approximately 10 % of the value of the maximum dT of the moving limbs" -- he got 0.25 s.
# The same rule on MIMo at Kobayashi's own window and threshold (T_H 250 ms, 100 mm/s, limb R^2
# check on), max |dT| over the moving limbs of the analysed episodes:
#   1 m.o. 263 ms (CA), 3 m.o. 415 ms (CA), 6 m.o. 172 ms (CL), 9 m.o. 199 ms (IA)
# DEFAULT_TH is 10 % of the maximum over 6 and 9 months pooled, the counterparts of Kobayashi's
# younger and older group, whose trials he also pooled: 199 ms -> 20 ms. All four ages pooled would
# be 41.5 ms, set by a single CA at 3 months. '--th auto' applies the rule to whatever data is
# analysed instead.
TH_FRACTION = 0.1
DEFAULT_TH = 20.0
TIMED_LIMBS = ('IA', 'IL', 'CA', 'CL')

def is_roll_to_left(data):
    """ Returns 'True' if the data shows a roll to the left side. Else,
    it returns 'False'. This is determined on the last displacement value
    of the torso. If it is negative, we have a roll over the right and else
    it is a roll over the left. """
    return data['TR'].values[-1] >= 0

def crop_until_milestone(data: pd.DataFrame, milestone="Side_Lying"):
    """ Crops given DataFrame 'data' so that it goes only up until reaching the
    given milestone. The milestone is presented as a string and is either
    'Side_Lying' or '45_Deg'. The DataFrame has columns 'Side_Lying' and
    '45_Deg' and we filter so that we only have entries with those being 'False'.

    Also removes milestone columns from data.
    """
    if milestone is None:
        return data.drop(columns=['Side_Lying', '45_Deg'])

    if milestone not in ["Side_Lying", "45_Deg"]:
        raise ValueError()
    
    df = data[data[milestone] == False]
    return df.drop(columns=['Side_Lying', '45_Deg'])

def relabel_right_left_limbs_in_rolling_direction(data):
    """ Relabel wrists and ankles to 'ipsilateral' or 'contralateral' arm/leg, i.e.
    IA, IL, CA and CL based on the direction of the rollover.
    We expect 'data' to contain them labeled as 'Right Wrist', 'Left Wrist',
    'Right Ankle' and 'Left Ankle'.
    This operation does not happen in-place. A new dataframe is returned. """
    if is_roll_to_left(data):
        return data.rename(columns={
            'Left Ankle': 'IL',
            'Right Ankle': 'CL',
            'Left Wrist': 'IA',
            'Right Wrist': 'CA'})
    
    # Roll over the right.
    return data.rename(columns={
        'Left Ankle': 'CL',
        'Right Ankle': 'IL',
        'Left Wrist': 'CA',
        'Right Wrist': 'IA'})

def reorient_rollover(data):
    """ Reorients the rollover so that it is always a
    rollover over the left side so that y displacements are positive.
    
    Guesses the direction of rollover by checking final torso relative
    displacement. If it is negative, this was a right rollover (bad!!).
    """
    if is_roll_to_left(data):
        # good!
        return
    data.iloc[:, :] *= -1

def fit_normalized_to_sigmoid(data):
    """ Min-max normalises the series 'data' (index: time in ms) to [0, 1] and fits
    sigmoid(beta_0 + beta_1 * t) to it with 'glmfit_logit'.

    Returns three things:
    * the fitted sigmoid at the same time steps, scaled back to the units of 'data'
      (pd.Series, so it can be compared with 'data' for R^2),
    * (beta_0, beta_1) in units of the normalised data, beta_1 in 1/ms,
    * (min_value, max_value) used for the normalisation.
    """
    # Get normalization statistics, i.e. max and min.
    max_value = data.max()
    min_value = data.min()

    # Normalize the data.
    data = data.apply(lambda x: (x - min_value) / (max_value - min_value))
    y = data.values
    x = data.index.values

    beta_0, beta_1 = glmfit_logit(x, y)

    # Reconstruction
    sigmoid = lambda x: 1.0 / (1.0 + np.exp(-(beta_0 + beta_1 * x)))
    vals_fitted = sigmoid(x)

    # Unnormalize data
    vals_fitted = (max_value - min_value) * vals_fitted + min_value

    data[:] = vals_fitted
    return data, (beta_0, beta_1), (min_value, max_value)

def calculate_velocities_df(df):
    df_velocities = df.copy()
    for key in df_velocities.keys():
        displacement_series = df_velocities[key]
        df_velocities[key] = np.gradient(displacement_series.values, displacement_series.index.values / 1000.0)
        # 16.10.2026 Replaced by 'np.gradient'.
        # velocities = calculate_velocities(displacement_series)
        # df_velocities[key] = velocities

    return df_velocities

def calculate_average_velocity(velocities_df, a, b):
    """ Calculates the average (signed) velocity for each limb (key) in 'velocities_df'
    in the interval [a, b], i.e. the limb's net displacement over the window divided by its
    length. 'classify_stationary_limbs_kobayashi' compares its magnitude to the threshold. """
    velocity_mean_df = []

    # Mask all timesteps inside the interval [a, b].
    t = velocities_df.index.values
    m = (t >= a) & (t <= b)

    for key in velocities_df:
        velocities = velocities_df[key].values
        mean = np.mean(velocities[m])

        # 19.10.2026 Net displacement, not the mean speed np.mean(|v|) used from 16.10.2026.
        # We read Kobayashi's "average speed of limb displacement" as the net displacement:
        # under the mean speed, a limb that only jitters rapidly in place would count as
        # moving, whereas 'not stationary' should mean a limb that travels a substantial
        # distance. A limb that swings out and back within the window therefore counts as
        # stationary. This choice matters: on out_sacher_26-08-20 the mean speed classified
        # only 291 of 1797 episodes as 'Two Stationary', the net displacement 802.
        # The original code (before 16.10.2026) computed the same quantity by interpolating
        # the velocity at 10 points in [a, b] and integrating with np.trapezoid.

        velocity_mean_df.append({
            'key': key,
            'mean': mean
        })

    return pd.DataFrame(velocity_mean_df)

def classify_stationary_limbs_kobayashi(velocity_mean_df: pd.DataFrame, thresh_mm_sec: float):
    return velocity_mean_df[abs(velocity_mean_df['mean']) <= thresh_mm_sec]

def calculate_max_sigmoid_velocity(beta_1):
    """ Returns the slope of the normalised sigmoid at its midpoint, i.e. V in Kobayashi's
    Fig. 6. The derivative of P(t) = sigmoid(beta_0 + beta_1 t) is beta_1 * P * (1 - P),
    which is largest at P = 0.5. beta_1 is in 1/ms, so V is in (displacement range)/s:
    V = 5 means the marker crosses 5 times its own min-max range per second at its fastest.
    Not mm/s -- that would need a multiplication by the range. """
    return beta_1 * 0.5**2.0 * 1000.0

def get_time_and_velocity_maximum_sigmoid_velocity(df_displacement, key):
    """ Returns T_{key} (ms, midpoint of the fitted sigmoid), V_{key} (1/s, see
    'calculate_max_sigmoid_velocity') and the fitted curve in mm. """
    reconstructed_values, (beta_0, beta_1), _ = fit_normalized_to_sigmoid(df_displacement[key])
    T = -beta_0 / beta_1
    V = calculate_max_sigmoid_velocity(beta_1)
    return T, V, reconstructed_values

def get_timing_moving_limb(T_TR, T_Limb, Th):
    """ Returns the timing of a moving limb relative to the torso as a string:
    'leading' if T_Limb < T_TR - Th, 'following' if T_Limb > T_TR + Th, else 'synchronous'.
    Kobayashi's following limb is the one that pushes off late (CL in patterns B, D, E).
    Th is in ms; since 03.11.2026 its own parameter (--th), no longer the stationary window. """
    # 19.10.2026 Reverted to Kobayashi's definition after a test with the labels swapped:
    # "If the velocity of the moving limb reached a maximum before the TR maximum, dT had a
    # negative value (i.e., the moving limb leads the TR)." The swapped version only turns
    # MIMo's leading CL into a 'following' one, which is how the August report found B and D.
    Delta = T_Limb - T_TR
    if Delta < -Th:
        return 'leading'
    elif Delta > Th:
        return 'following'
    else:
        return 'synchronous'

def max_abs_dT(stats_list):
    """ Largest |T_limb - T_TR| over the moving limbs of the given episodes (analysis_kobayashi
    dicts), and (limb, index into stats_list) of where it is. A stationary IA/IL has no T. """
    best, where = -np.inf, None
    for i, st in enumerate(stats_list):
        for limb in TIMED_LIMBS:
            if limb in ('IA', 'IL') and st[f'Stationary_{limb}']:
                continue
            dT = abs(st[f'T_{limb}'] - st['T_TR'])
            if dT > best:
                best, where = dT, (limb, i)
    return best, where

def kobayashi_th(stats_list, fraction=TH_FRACTION):
    """ Kobayashi's rule for Th: 'fraction' (10 %) of the maximum |dT| of the moving limbs. """
    return fraction * max_abs_dT(stats_list)[0]

def label_timings(stats, Th):
    """ (Re)labels every moving limb of one analysed episode leading/synchronous/following with
    band +-Th, in place. Nothing else in the analysis depends on Th, so a Th that is only known once
    every episode is analysed ('--th auto') is applied with this afterwards. """
    for limb in TIMED_LIMBS:
        if limb in ('IA', 'IL') and stats[f'Stationary_{limb}']:
            stats[f'Timing_{limb}'] = 'stationary'
        else:
            stats[f'Timing_{limb}'] = get_timing_moving_limb(stats['T_TR'], stats[f'T_{limb}'], Th=Th)
    stats['Th'] = Th
    return stats

def analysis_kobayashi(df_filtered: pd.DataFrame, thresh=100.0, T_H=250.0, min_limb_r2=MIN_LIMB_R2, Th=None):
    """ Kobayashi 2016 analysis of one filtered episode (index: time in ms, columns TR, IA, IL,
    CA, CL in mm, roll in +y). The defaults are the paper's infant values; MIMo's come from the
    command line. Returns a dict, or None if the torso fit is rejected -- or, with
    'min_limb_r2' not None, if the fit of a moving limb is (see 5.).

    1. Fits a sigmoid to TR and rejects the episode if R^2 < 0.6.
    2. Fits CA and CL, which Kobayashi always treats as moving: T_CA, T_CL, V_CA, V_CL.
    3. Classifies IA and IL as stationary if their net displacement in T_TR +- T_H, divided by
       the window length, is at most 'thresh' mm/s, and fits the moving ones (T, V, direction from the sign of V).
    4. Labels every moving limb leading/synchronous/following against T_TR with band +-Th
       (03.11.2026; Th=None is the old behaviour, Th = T_H).
    5. Records R^2 of every moving limb's fit (R2_<limb>, NaN for a stationary IA/IL) and, if
       'min_limb_r2' is given, rejects the episode when one of them is at most that value.

    28.10.2026 Step 5 is Kobayashi's ("Identification of movement patterns in rolling":
    "Displacement of each moving limb ... fitted to a sigmoid curve ... If the R-squared value
    between raw curve and sigmoid one was no more than 0.6, the data were excluded"). It was
    missing: only TR was checked, so a limb whose displacement is no sigmoid at all still got a
    T and a timing label. On age 9 model 1, IA moves backward and then forward (U-shaped), its
    fit has R^2 0.00-0.03 and T_IA lands anywhere between -156 and +341 ms, which split one
    near-identical movement into R and E*. 29.10.2026 On by default; min_limb_r2=None turns it off
    and reproduces the reports written before.
    """
    # Get the torso speeds, normalize them to [0, 1] and fit to a sigmoid using log. regression.
    torso = df_filtered['TR']

    T_TR, V_TR, torso_sigmoid = get_time_and_velocity_maximum_sigmoid_velocity(df_filtered, 'TR')

    # Verify that R-squared value is > 0.6
    r2 = r2_score(torso, torso_sigmoid)
    if r2 < 0.6:
        print(f"Too low R-squared value: {r2}!")
        return None
    
    # Calculate T_CA and T_CL.
    T_CA, V_CA, fit_CA = get_time_and_velocity_maximum_sigmoid_velocity(df_filtered, 'CA')
    T_CL, V_CL, fit_CL = get_time_and_velocity_maximum_sigmoid_velocity(df_filtered, 'CL')
    r2_limbs = {'IA': np.nan, 'IL': np.nan,
                'CA': r2_score(df_filtered['CA'], fit_CA), 'CL': r2_score(df_filtered['CL'], fit_CL)}

    # Pattern Classification.
    # Copy so we can use it later to fit nonstationary ipsilateral limb displacement to sigmoid.
    df_velocities = calculate_velocities_df(df_filtered)

    # DataFrame containing only the ipsilateral limbs.
    df_ipsilateral = df_velocities[['IA', 'IL']]

    T_TR_Left = T_TR - T_H
    T_TR_Right = T_TR + T_H
    duration_mimo = df_filtered.index.max() # ms
    if T_TR_Left < 0: T_TR_Left = 0
    if T_TR_Right > duration_mimo: T_TR_Right = duration_mimo
    df_mean = calculate_average_velocity(df_ipsilateral, T_TR_Left, T_TR_Right)
    df_stationary = classify_stationary_limbs_kobayashi(df_mean, thresh_mm_sec=thresh)

    stationary_ia = not df_stationary[df_stationary['key'] == 'IA'].empty
    stationary_il = not df_stationary[df_stationary['key'] == 'IL'].empty

    # Calculate T_IA, T_IL for nonstationary ipsilateral limbs.
    T_IA = 0
    T_IL = 0
    V_IA = 0
    V_IL = 0
    direction_il = 'stationary'
    direction_ia = 'stationary'
    if not stationary_ia:
        T_IA, V_IA, fit_IA = get_time_and_velocity_maximum_sigmoid_velocity(df_filtered, 'IA')
        direction_ia = 'forward' if V_IA > 0 else 'backward'
        r2_limbs['IA'] = r2_score(df_filtered['IA'], fit_IA)
    if not stationary_il:
        T_IL, V_IL, fit_IL = get_time_and_velocity_maximum_sigmoid_velocity(df_filtered, 'IL')
        direction_il = 'forward' if V_IL > 0 else 'backward'
        r2_limbs['IL'] = r2_score(df_filtered['IL'], fit_IL)

    entry_stats = {
        'Stationary_IA': stationary_ia,
        'Stationary_IL': stationary_il,
        'T_TR': T_TR,
        'T_CA': T_CA,
        'T_CL': T_CL,
        'T_IA': T_IA,
        'T_IL': T_IL,
        'V_TR': V_TR,
        'V_CA': V_CA,
        'V_CL': V_CL,
        'V_IA': V_IA,
        'V_IL': V_IL,
        'Direction_IA': direction_ia,
        'Direction_IL': direction_il,
        'T_H': T_H,
        'R2_TR': r2,
        **{f'R2_{limb}': v for limb, v in r2_limbs.items()},
    }

    # Do not discard data if trunk fit is OK, but limb fit is not. Then, we only do not classify the movement
    # pattern, but we still classify the support pattern!
    if min_limb_r2 is not None:
        # "no more than 0.6" excludes, so <=; NaN (stationary) compares False and passes.
        failed = [limb for limb, v in r2_limbs.items() if v <= min_limb_r2]
        if failed:
            print("Too low limb R-squared value: " + ', '.join(f"{l} {r2_limbs[l]:.2f}" for l in failed))
            entry_stats['R2_Limb_Failed'] = True
            return entry_stats

    entry_stats['R2_Limb_Failed'] = False
        
    # Calculate timing of moving limbs (leading, synchronous, following)
    label_timings(entry_stats, T_H if Th is None else Th)

    return entry_stats

def classify_support(df):
    ia_stat = df['Stationary_IA']
    il_stat = df['Stationary_IL']
    ia_dir = df['Direction_IA']
    il_dir = df['Direction_IL']
    
    if ia_stat and il_stat:
        return SUPPORT_PATTERNS[0]
    elif ia_stat and not il_stat:
        return SUPPORT_PATTERNS[2] if il_dir == 'backward' else SUPPORT_PATTERNS[1]
    elif il_stat and not ia_stat:
        return SUPPORT_PATTERNS[4] if ia_dir == 'backward' else SUPPORT_PATTERNS[3]
    else:
        return SUPPORT_PATTERNS[5]
    
def classify_movement(df):
    ia_s, il_s = df['Stationary_IA'], df['Stationary_IL']
    t_ia, t_il, t_ca, t_cl = df['Timing_IA'], df['Timing_IL'], df['Timing_CA'], df['Timing_CL']
    # Kobayashi 2016, Table 1. Anything else is R (residual).
    if ia_s and il_s and t_ca == 'synchronous' and t_cl == 'synchronous': return MOVEMENT_PATTERNS[0]
    if ia_s and il_s and t_ca == 'synchronous' and t_cl == 'following': return MOVEMENT_PATTERNS[1]
    if ia_s and not il_s and t_il == 'synchronous' and t_ca == 'synchronous' and t_cl == 'synchronous': return MOVEMENT_PATTERNS[2]
    if ia_s and not il_s and t_il == 'synchronous' and t_ca == 'synchronous' and t_cl == 'following': return MOVEMENT_PATTERNS[3]
    if il_s and not ia_s and t_ia == 'synchronous' and t_ca == 'synchronous' and t_cl == 'following': return MOVEMENT_PATTERNS[4]
    # Movement pattern F: IA and IL not stationary and all four limbs move synchronously.
    if not ia_s and not il_s \
        and t_ca == 'synchronous' and t_cl == 'synchronous' \
        and t_ia == 'synchronous' and t_il == 'synchronous': \
            return MOVEMENT_PATTERNS[5]
    return MOVEMENT_PATTERNS[6]

def classify_movement_extended(df):
    """ Kobayashi's Table 1 plus the starred patterns B*, D*, E* and F*, which take apart what
    'classify_movement' lumps into R. X* has exactly the stationary limbs and the IA/IL/CA timing
    of pattern X, but CL *leads* the trunk instead of following it (B, D, E) or moving with it
    (F). A, whose only difference from B is CL synchronous instead of following, has no star of
    its own: with CL leading both A and B become B*, and C and D become D*.

    19.10.2026 Added because MIMo's CL leads in most episodes (median dT_CL -60 ms on
    out_sacher_26-08-20), while Kobayashi's infants' CL follows (median +0.28 s). Under Table 1
    alone those episodes all end up in R, which hides that MIMo uses the infants' support
    structure and differs only in when the contralateral leg comes in. """
    pattern = classify_movement(df)
    if pattern != 'R' or df['Timing_CL'] != 'leading':
        return pattern
    as_if = dict(df)
    for cl_timing in ('following', 'synchronous'):
        as_if['Timing_CL'] = cl_timing
        pattern = classify_movement(as_if)
        if pattern in ('B', 'D', 'E', 'F'):
            return pattern + '*'
    return 'R'

def timing_tuple(df):
    """ The full combination behind a pattern, e.g. 'IA:stat IL:syn CA:syn CL:lead', so that what
    stays in R can be listed instead of only counted. """
    short = {'stationary': 'stat', 'leading': 'lead', 'synchronous': 'syn', 'following': 'fol'}
    return ' '.join(f"{limb}:{short[df[f'Timing_{limb}']]}" for limb in ('IA', 'IL', 'CA', 'CL'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--load_data', required=True, type=str,
                        help="Load the specified .csv file and perform Kobayashi classification on it.")
    # 16.10.2026 Both defaults are Kobayashi's (100 mm/s within T_TR +- 250 ms) with time
    # compressed by a factor of 3: the window shrinks to 250/3 = 83 ms and the speed threshold
    # grows to 3 * 100 = 300 mm/s, so the net displacement a stationary limb may make
    # inside the window stays 100 mm/s * 0.5 s = 50 mm. The factor itself is uncertain -- ~3 from the example roll in
    # Kobayashi's Fig. 3, ~12 from Siegel et al. (2024, 3.6 s supine to lateral) against
    # MIMo's ~0.3 s -- so report the patterns for more than one value.
    # 20.10.2026 300/83 stay fixed: they are what our paper from earlier this year used.
    # Checked and rejected: Kobayashi's own rule Th = 10 % of the maximum dT gives Th = 28 ms on
    # out_sacher_26-08-20 (max |dT| 284 ms over fits with R^2 >= 0.6; the raw maximum is 702 s
    # from failed IA fits), i.e. a factor 8.8 and 880 mm/s. That makes 82.5 % of episodes
    # 'Two Stationary'. The maximum grows with the number of trials (his 129, our 1797 x 4) and
    # disagrees with the speed-based factor of ~5 from V_TR.
    # (That rejection scaled the stationary window and threshold along with Th; since 03.11.2026
    # the 10 % rule sets Th alone, and the window and threshold stay Kobayashi's.)
    # 03.11.2026 Back to Kobayashi's own window and threshold, 250 ms / 100 mm/s, fixed from now on.
    # What used to be scaled with them, the synchronous band Th, is its own parameter (--th).
    parser.add_argument('--thresh', type=float, default=100.0,
                        help="Net displacement per time (mm/s) in the window below which IA/IL count as stationary. "
                             "Default 100, Kobayashi's.")
    parser.add_argument('--range', type=float, default=250.0,
                        help="T_H, half-width (ms) of the window around T_TR for the stationary test. "
                             "Default 250, Kobayashi's. No longer Th, see --th.")
    parser.add_argument('--th', type=lambda v: v if v == 'auto' else float(v), default=DEFAULT_TH,
                        help="Th (ms): half-width of the synchronous band for the timing of the moving limbs. "
                             f"Default {DEFAULT_TH:g} = 10 %% of the max |dT| at 6 and 9 months, see DEFAULT_TH; "
                             "'auto' = 10 %% of the max |dT| of this data.")
    # 28.10.2026 Kobayashi's R^2 check for the moving limbs, see 'analysis_kobayashi'.
    # 29.10.2026 On by default; 'none' turns it off and reproduces the reports written before.
    parser.add_argument('--min_limb_r2', type=lambda v: None if v.lower() == 'none' else float(v),
                        default=MIN_LIMB_R2,
                        help="Exclude an episode if the sigmoid fit of a moving limb has R^2 <= this. "
                             "Default 0.6, Kobayashi's; 'none' checks only the trunk.")
    parser.add_argument('--save_full_report', type=str, required=False,
                        help="Saves the full pattern report under this .csv name.")
    parser.add_argument('--save_velocities_npy', type=str, required=False,
                        help="Saves normalized mean and std velocities of TR, CA and CL to .npy.")
    parser.add_argument('--save_episode_velocities_npy', type=str, required=False,
                        help="Saves the normalized velocities of every analysed episode to .npy, "
                             "shape (n_episodes, 3), columns V_TR, V_CA, V_CL in 1/s.")
    # 16.10.2026 --checkpoint, --goal, --episode_steps and --seed0 removed: they configured the
    # rollouts, which kobayashi16_collect_episodes.py does now, and were read nowhere here.

    args = parser.parse_args()
    df = pd.read_csv(args.load_data, index_col=['Run', 'Episode', 'Time'])

    groupby_run = df.groupby('Run')

    # Statistics of the runs. Includes:
    # V_TR, V_CA, V_CL: Velocities of maximum displacement after normalized & fitted to sigmoid.
    # Stationary_IA: True / False if IA stationary
    # Stationary_IL: True / False if IL stationary
    stats_list = []

    for run, df_run in groupby_run:
        for episode, df_episode in df_run.groupby(['Episode']):
            episode = episode[0]
            # Crop DataFrame to the section relevant for our analysis. This until side lying.
            df_episode = crop_until_milestone(df_episode, milestone='Side_Lying')

            if len(df_episode) <= MIN_SAMPLES:
                print(f"Skipping run {run}, episode {episode}, because it is too short!")
                continue

            df_episode = relabel_right_left_limbs_in_rolling_direction(df_episode)
            reorient_rollover(df_episode)

            # 16.10.2026 Analyse on the recorded time axis. This used to go through
            # resample_df_to_60hz(..., target_fs=100), i.e. 100 Hz -> 100 Hz, which only
            # stretched time by N/(N-1) and threw the recorded times away, and then filtered
            # with smooth_x_butterworth's default fs=60, which on 100 Hz data puts the 6 Hz
            # cutoff at 10 Hz. Kobayashi's 60 Hz is his camera rate; nothing in the analysis
            # needs it, and resampling to it would leave filtfilt fewer samples.
            df_episode = df_episode.droplevel(['Run', 'Episode'])
            df_episode.index = np.round(df_episode.index.values, 6)  # 30.00000000000003 -> 30.0
            dt_ms = np.diff(df_episode.index.values)
            if not np.allclose(dt_ms, dt_ms[0]):
                raise ValueError(f"Run {run}, episode {episode}: samples are not equally spaced.")
            fs = 1000.0 / dt_ms[0]
            df_episode = df_episode.apply(lambda s: smooth_x_butterworth(s.values, fs=fs))

            entry_stats = analysis_kobayashi(df_episode, thresh=args.thresh, T_H=args.range,
                                             min_limb_r2=args.min_limb_r2,
                                             Th=None if args.th == 'auto' else args.th)

            if entry_stats is None:
                continue

            entry_stats['Run'] = run
            entry_stats['Episode'] = episode

            stats_list.append(entry_stats)

    max_dT, (limb_max, i_max) = max_abs_dT(stats_list)
    print(f"max |dT| of the moving limbs: {max_dT:.0f} ms ({limb_max}, run {stats_list[i_max]['Run']}, "
          f"episode {stats_list[i_max]['Episode']}) -> 10 % = {TH_FRACTION * max_dT:.1f} ms")
    if args.th == 'auto':
        args.th = TH_FRACTION * max_dT
        for entry_stats in stats_list:
            label_timings(entry_stats, args.th)
    df_stats = pd.DataFrame(stats_list)
    df_stats_movement = pd.DataFrame(s for s in stats_list if not s['R2_Limb_Failed'])
    df_stats['Support_Pattern'] = df_stats.apply(classify_support, axis=1)
    df_stats_movement['Support_Pattern'] = df_stats.apply(classify_support, axis=1)
    df_stats_movement['Movement_Pattern'] = df_stats_movement.apply(classify_movement, axis=1)
    df_stats_movement['Movement_Pattern_Ext'] = df_stats_movement.apply(classify_movement_extended, axis=1)
    df_stats_movement['Timing_Tuple'] = df_stats_movement.apply(timing_tuple, axis=1)

    V_TR_mean = df_stats['V_TR'].mean()
    V_CA_mean = df_stats['V_CA'].mean()
    V_CL_mean = df_stats['V_CL'].mean()
    V_TR_std = df_stats['V_TR'].std()
    V_CA_std = df_stats['V_CA'].std()
    V_CL_std = df_stats['V_CL'].std()

    # V is in normalised units (displacement range per second), as in Kobayashi's Fig. 6.
    print(f"V_TR_mean: {V_TR_mean} 1/s")
    print(f"V_CA_mean: {V_CA_mean} 1/s")
    print(f"V_CL_mean: {V_CL_mean} 1/s")
    print(f"V_TR_std: {V_TR_std} 1/s")
    print(f"V_CA_std: {V_CA_std} 1/s")
    print(f"V_CL_std: {V_CL_std} 1/s")

    print(f"T_H: {args.range:g} ms, stationary threshold: {args.thresh:g} mm/s, Th: {args.th:.1f} ms")

    n = len(df_stats)
    print(f"\nSupport patterns (n = {n}):")
    support_counts = df_stats['Support_Pattern'].value_counts()
    for pattern in SUPPORT_PATTERNS:
        count = support_counts.get(pattern, 0)
        print(f"  {pattern:<36} {count:>5}  {100.0 * count / n:5.1f} %")
    n_movement = len(df_stats_movement)
    print(f"\nMovement patterns, Kobayashi's Table 1 / extended (n = {n_movement}):")
    table1_counts = df_stats_movement['Movement_Pattern'].value_counts()
    extended_counts = df_stats_movement['Movement_Pattern_Ext'].value_counts()
    for pattern in MOVEMENT_PATTERNS_EXTENDED:
        table1 = f"{table1_counts.get(pattern, 0):>5}" if pattern in MOVEMENT_PATTERNS else "    -"
        count = extended_counts.get(pattern, 0)
        print(f"  {pattern:<3} {table1}  {count:>5}  {100.0 * count / n_movement:5.1f} %")
    residual = df_stats_movement.loc[df_stats_movement['Movement_Pattern_Ext'] == 'R', 'Timing_Tuple'].value_counts()
    print(f"\nWhat remains in R ({residual.sum()} episodes, {len(residual)} combinations):")
    for combination, count in residual.head(10).items():
        print(f"  {count:>5}  {100.0 * count / n_movement:5.1f} %  {combination}")

    if args.save_velocities_npy is not None:
        means_stds = np.array([V_TR_mean, V_CA_mean, V_CL_mean, V_TR_std, V_CA_std, V_CL_std])
        np.save(args.save_velocities_npy, means_stds)

    # 22.10.2026 Per episode rather than mean/std, so the plot can show the distribution. Rows
    # are the episodes that passed the torso R^2 check, in the order of df_stats.
    if args.save_episode_velocities_npy is not None:
        np.save(args.save_episode_velocities_npy, df_stats[['V_TR', 'V_CA', 'V_CL']].to_numpy())

    df_patterns = df_stats_movement[['Run', 'Episode', 'Support_Pattern', 'Movement_Pattern',
                            'Movement_Pattern_Ext', 'Timing_Tuple']]

    if args.save_full_report is not None:
        df_patterns.to_csv(args.save_full_report)