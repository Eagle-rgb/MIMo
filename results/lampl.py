""" Lampl (1993), "Evidence of saltatory growth in infancy", Am. J. Hum. Biol. 5:641-652, Fig. 1.

"Daily Length, Case 1": a male infant measured daily (11 days missing) from day 90 to day 218 of
age. Thirteen significant saltations of 0.65-1.5 cm, separated by 2-15 days of stasis; total
growth 12.2 +- 0.4 cm (final minus initial), sum of saltations 12.5 cm.

20.10.2026 Digitised from the PDF (Masterarbeit/papers/260812_saltatory_growth.pdf, p. 645),
rendered at 600 dpi. Both axes were calibrated on their major ticks by least squares -- eight on
x (days 100..205), fourteen on y (60..73 cm), residuals 0.09 days and 0.01 cm -- at 11.27 px per
day and 109.2 px per cm. Each row below is one of the paper's horizontal bars, "the mean length of
the subject during the stasis intervals", found as a run of dark pixels of >= 25 px; the short
fourth plateau (63.2 cm, two measurements) is under that and was read off by hand. Resolution is
therefore ~0.1 day and ~0.01 cm, but the bar ends include the line caps, so a plateau's start and
end are good to about half a day.

Checks against the text: 14 plateaus, i.e. 13 saltations; amplitudes 0.62-1.50 cm (paper:
0.65-1.5); sum of the saltations 12.51 cm (paper: 12.5).
"""

import numpy as np

CASE1_PLATEAUS = np.array([
    # start day, end day, length (cm)
    (89.2, 92.8, 59.80),
    (92.4, 104.1, 60.79),
    (104.3, 115.3, 62.29),
    (115.0, 117.0, 63.19),
    (117.3, 130.2, 63.80),
    (129.7, 141.6, 65.09),
    (141.6, 156.8, 65.93),
    (156.8, 165.9, 66.98),
    (165.9, 173.0, 67.62),
    (172.5, 180.8, 68.32),
    (181.3, 189.9, 69.15),
    (189.5, 199.1, 70.12),
    (198.6, 213.6, 70.81),
    (213.5, 217.5, 72.31),
])

CASE1_FIRST_DAY, CASE1_LAST_DAY = 90, 218
""" The measured window as the paper states it; the bars above overhang it by their line caps. """


def saltation_days(plateaus=CASE1_PLATEAUS):
    """ The day of each saltation: halfway between one plateau's end and the next one's start. """
    return (plateaus[:-1, 1] + plateaus[1:, 0]) / 2.0


def statistics(amplitudes_cm, stasis_days):
    """ Mean, SD (sample, as in the paper), median, min and max of both quantities. """
    out = {}
    for name, values in (("Amplitude of saltations (cm)", amplitudes_cm),
                         ("Duration of stasis (days)", stasis_days)):
        values = np.asarray(values, dtype=float)
        out[name] = {"n": len(values), "Mean": values.mean(),
                     "SD": values.std(ddof=1) if len(values) > 1 else float("nan"),
                     "Median": np.median(values), "Min": values.min(), "Max": values.max()}
    return out


def case1_statistics():
    """ :func:`statistics` for Case 1.

    Stasis is the time between consecutive saltations, so only the twelve *interior* plateaus
    have one: the first and last are cut by the start and end of the measurements.
    """
    return statistics(np.diff(CASE1_PLATEAUS[:, 2]), np.diff(saltation_days()))


def print_statistics(stats, title):
    print(title)
    for name, row in stats.items():
        print(f"  {name:<30}" + "  ".join(f"{k} {v:6.2f}" if k != "n" else f"n {v:3d}"
                                          for k, v in row.items()))
