"""Prüft im DCEE pro Policy die Aussage "more strength never lowers success".

Für jede Policy (ein Seed/Run eines Quell-Experiments) wird jeder Schritt

    (a, b) -> (a + i, c),   i >= 1 Altersstufe, c beliebig

zwischen zwei Zellen des Embodiment-Grids getestet (a = Aktuierungsalter, b/c = Körperalter).
Ein Gegenbeispiel liegt vor, wenn die Policy in (a, b) erfolgreich ist und in (a + i, c) nicht,
also wenn mehr Stärke den Erfolg kippt: successful -> not successful.

Erfolg wird wie in plot_dcee_grid.py aus der Rollrate neu berechnet (rolled > threshold), nicht
aus dem gespeicherten 'successful'-Flag, damit --threshold nachträglich geändert werden kann.

    python results/dcee_strength_monotonicity.py               # beide Haltungen, metabolicpen34
    python results/dcee_strength_monotonicity.py --verbose     # jedes Gegenbeispiel einzeln
    python results/dcee_strength_monotonicity.py --same_body   # nur c = b (Körper festgehalten)

Erwartung laut Thesis: belegt für supine -> prone (0 Gegenbeispiele bei allen Policies),
widerlegt für prone -> supine (mindestens ein Gegenbeispiel).
"""
import argparse
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from results.mimolab_utils import get_baseline_experiments  # noqa: E402

POSTURES = (('supine', False, 'supine -> prone'), ('prone', True, 'prone -> supine'))


def policy_grids(payload):
    """{run: {(age_physio, age_morph): rolled}} aus einer DCEE-Payload."""
    grids = defaultdict(dict)
    for cell in payload['cells']:
        key = (float(cell['age_physio']), float(cell['age_morph']))
        for row in cell.get('rows', []):
            if row.get('rolled') is not None:
                grids[row['run']][key] = float(row['rolled'])
    return grids


def check_policy(grid, ages, threshold, same_body=False):
    """(Anzahl getesteter Schritte, Liste der Gegenbeispiele) für eine Policy.

    Getestet werden nur Schritte, deren Ausgangszelle erfolgreich ist -- nur dort kann der Erfolg
    kippen. Gegenbeispiel: ((a, b), rolled_ab, (a', c), rolled_a'c).
    """
    tested, violations = 0, []
    for ia, a in enumerate(ages):
        for b in ages:
            if (a, b) not in grid or grid[(a, b)] <= threshold:
                continue
            for a_hi in ages[ia + 1:]:
                for c in ([b] if same_body else ages):
                    if (a_hi, c) not in grid:
                        continue
                    tested += 1
                    if grid[(a_hi, c)] <= threshold:
                        violations.append(((a, b), grid[(a, b)], (a_hi, c), grid[(a_hi, c)]))
    return tested, violations


def fmt_cell(cell):
    return f"(A{format(cell[0], 'g')}, K{format(cell[1], 'g')})"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--threshold', type=float, default=None,
                        help="Rollrate, ab der eine Policy als erfolgreich gilt (rolled > "
                             "threshold). Default: der in der Payload gespeicherte Wert (0.75).")
    parser.add_argument('--no_metabolicpen', action='store_true',
                        help="Die Baselines ohne metabolische Kosten statt metabolicpen34.")
    parser.add_argument('--same_body', action='store_true',
                        help="Nur Schritte mit c = b testen (Körperalter festgehalten).")
    parser.add_argument('--verbose', action='store_true', help="Jedes Gegenbeispiel ausgeben.")
    args = parser.parse_args()

    verdicts = {}
    for _posture, is_prone, label in POSTURES:
        payloads = get_baseline_experiments(is_prone, not args.no_metabolicpen, is_dcee=True)
        print(f"\n=== {label} ===")
        n_policies = n_bad_policies = n_tested_total = n_viol_total = 0
        for payload in payloads:
            grid_meta = payload['embodiment_grid']
            ages = sorted(float(a) for a in grid_meta['ages'])
            threshold = args.threshold if args.threshold is not None \
                else float(grid_meta.get('success_threshold', 0.75))
            source = grid_meta['source']
            print(f"\nQuelle A{format(source['physio'], 'g')}/K{format(source['morph'], 'g')}  "
                  f"({os.path.basename(payload['group'])}, threshold {threshold})")

            for run, grid in sorted(policy_grids(payload).items()):
                tested, violations = check_policy(grid, ages, threshold, args.same_body)
                n_policies += 1
                n_tested_total += tested
                n_viol_total += len(violations)
                missing = len(ages) ** 2 - len(grid)
                note = f", {missing} Zellen fehlen" if missing else ""
                status = "ok" if not violations else f"{len(violations)} GEGENBEISPIEL(E)"
                if violations:
                    n_bad_policies += 1
                print(f"  {run}: {tested} Schritte getestet{note} -> {status}")
                if violations and args.verbose:
                    for lo, r_lo, hi, r_hi in violations:
                        print(f"      {fmt_cell(lo)} rolled={r_lo:.3f}  ->  "
                              f"{fmt_cell(hi)} rolled={r_hi:.3f}")
                elif violations:
                    # Das deutlichste Gegenbeispiel: größter Abfall der Rollrate.
                    lo, r_lo, hi, r_hi = max(violations, key=lambda v: v[1] - v[3])
                    print(f"      z.B. {fmt_cell(lo)} rolled={r_lo:.3f}  ->  "
                          f"{fmt_cell(hi)} rolled={r_hi:.3f}")

        holds = n_viol_total == 0
        verdicts[label] = holds
        print(f"\n{label}: {n_policies} Policies, {n_tested_total} Schritte getestet, "
              f"{n_viol_total} Gegenbeispiele in {n_bad_policies} Policies")
        print(f"-> 'more strength never lowers success' "
              f"{'BELEGT' if holds else 'WIDERLEGT'} für {label}")

    print("\n=== Fazit ===")
    for label, holds in verdicts.items():
        print(f"  {label}: {'belegt' if holds else 'widerlegt'}")


if __name__ == '__main__':
    main()
