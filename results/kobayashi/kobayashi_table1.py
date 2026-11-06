""" Kobayashi et al. (2016) Table 1 and Kobayashi et al. (2021) Table 1: occurrence of the movement
patterns A-F and of the CL-leading variants X*, read off the tables, written to refdata/.

03.11.2026 The refdata files movement_16_age6/9 and movement_21_age9 only hold A-F, normalised among
themselves. MIMo's patterns are plotted with X* stacked on top (kobayashi16_figures.fig_patterns),
so the infants need the same split. X* is the row with the stationary limbs and the IA/IL/CA timing
of X, but CL leading the trunk (see kobayashi16.classify_movement_extended). In the tables:

  Kobayashi 2016, younger: IA -, IL -, CA sync, CL leading   3.5 %   -> B*
  Kobayashi 2016, older:   IA -, IL -, CA sync, CL leading   0.8 %   -> B*
  Kobayashi 2021:          IA -, IL sync, CA sync, CL lead   0.8 %   -> D*
                           IA sync, IL -, CA sync, CL lead   0.8 %   -> E*
                           IA sync, IL sync, CA sync, CL lead 0.8 %  -> F*

No other row of either table has CL leading with an otherwise matching combination.

Writes movement_ext_<study>_age<age>.npy, shape (2, 6): row 0 A-F, row 1 A*-F*, in % of all trials
exactly as printed in the table (not normalised; the figure normalises by the sum, which is then
the same denominator as MIMo's, A-F plus X*). Checks that row 0 normalised reproduces the existing
movement_<study>_age<age>.npy.
"""
import os

import numpy as np

REFDATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'refdata')
#                       A     B     C     D     E    F
TABLE1 = {
    ('16', 6): ([23.3, 17.4, 11.6, 5.8, 1.2, 1.2],
                [0.0, 3.5, 0.0, 0.0, 0.0, 0.0]),
    ('16', 9): ([14.2, 15.0, 23.6, 7.9, 5.5, 3.9],
                [0.0, 0.8, 0.0, 0.0, 0.0, 0.0]),
    ('21', 9): ([8.5, 15.5, 14.0, 13.2, 6.2, 6.2],
                [0.0, 0.0, 0.0, 0.8, 0.8, 0.8]),
}

if __name__ == '__main__':
    for (study, age), (plain, star) in TABLE1.items():
        ext = np.array([plain, star])
        old = np.load(os.path.join(REFDATA, f'movement_{study}_age{age}.npy'))
        assert np.allclose(100 * ext[0] / ext[0].sum(), old), (ext[0], old)
        path = os.path.join(REFDATA, f'movement_ext_{study}_age{age}.npy')
        np.save(path, ext)
        print(f"Kobayashi 20{study}, {age} m.o.: X* {star} % of trials; wrote {path}")
