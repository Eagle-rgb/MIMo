
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.interpolate import interp1d
import pandas as pd

def resample_to_60hz(data_original, original_fs=100, target_fs=60):
    """ Kobayashi uses a 60Hz camera to record infant movement, while we sample
    each two timesteps, i.e. with a frequency of 100Hz. This is not a perfect
    multiple of kobayashi's 60Hz, which is why we must resample to get values
    as they would be in a 60Hz recording.
    
    Returns both the new time scale and the resampled values.
    """
    # Create time scales
    # 16.10.2026 Was np.linspace(0, len/original_fs, len), which spaces N samples over N
    # intervals' worth of time: every sample sat at i * N/(N-1) / original_fs, i.e. the
    # episode was stretched by N/(N-1) (2.5 % at N = 40) before resampling. Sample i was
    # taken at i / original_fs, and the last one at (N-1) / original_fs.
    n = len(data_original)
    time_old = np.arange(n) / original_fs

    # New time scale for 60Hz frequency, up to (and including) the last original sample.
    num_samples_new = int(np.floor((n - 1) * target_fs / original_fs + 1e-9)) + 1
    # do not use np.linspace!!! this only gives us an approximate 60Hz, but we want EXACTLY
    # 60Hz. This is especially important for something like seaborn linplot where we want to
    # plot the std and that is only calculated if the x-axis values match EXACTLY.
    time_new = [x * 1.0 / target_fs for x in range(num_samples_new)]
    time_new = np.array(time_new)

    # Interpolate to calculate values. 'extrapolate' only ever reaches past the last sample by
    # float rounding of the grid above.
    f = interp1d(time_old, data_original, kind='linear', fill_value='extrapolate') # oder 'cubic' für mehr Glätte

    return time_new, f(time_new)

def resample_df_to_60hz(df, original_fs=100, target_fs=60):
    """ Resamples an entire pandas Dataframe. """
    entries = {}
    time_scale_resampled = None
    for key in df.keys():
        time_scale_resampled, val_resampled = resample_to_60hz(data_original=df[key], original_fs=original_fs, target_fs=target_fs)
        entries[key] = val_resampled

    time_scale_resampled *= 1000.0  # convert to ms.
    df = pd.DataFrame(entries, index=time_scale_resampled)
    df.index.name = 'Time from Onset [ms]'
    return df

def smooth_x_butterworth(data, cutoff_hz=6, fs=60):
    """ Butterworth Lowpass Filter zero-phase.

    Parameters:
    * data: List of x values.
    * cutoff_hz: 6Hz to align with Kobayashi.
    * fs: Sampling rate of data in Hz. The default 60 only fits data resampled to 60 Hz;
      the cutoff is cutoff_hz / (fs/2) of Nyquist, so filtering 100 Hz data with fs=60
      silently moves the cutoff to 10 Hz.
    """
    # Nyquist criteria
    nyquist = 0.5 * fs
    low = cutoff_hz / nyquist
    
    # order: 4
    b, a = butter(4, low, btype='low')
    
    # filtfilt wendet den Filter vorwärts und rückwärts an -> kein Delay
    smoothed_data = filtfilt(b, a, data)
    
    return smoothed_data

def glmfit_logit(x, y, n_iter=100, tol=1e-10):
    """ Binomial GLM with fractional input data y [0, 1],
    solved by IRLS (iterative reweighted least squares) --
    what MATLAB's glmfit(x, [y ones], 'binomial') computes.
    x is standardised internally, otherwise X'WX is
    ill-conditioned for x in ms. Returns (beta_0, beta_1)
    in units of x.
    """
    xm, xs = x.mean(), x.std()
    X = np.column_stack([np.ones_like(x), (x - xm) / xs])
    b = np.zeros(2)

    for _ in range(n_iter):
        eta = X @ b  # eta = beta_0 + beta_1*x as linear
                     # predictor.
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(mu * (1.0 - mu), 1e-12, None)
        b_new = np.linalg.solve(
            X.T @ (w[:, None] * X), X.T @ (w * (eta + (y - mu) / w)))
        converged = np.max(np.abs(b_new - b)) < tol
        b = b_new
        if converged:
            break

    beta_1 = b[1] / xs
    return b[0] - beta_1 * xm, beta_1
    