"""Statistik-Helfer für die Thesis-Plots.

Verwendung im Notebook:

    from results.stats_utils import success_ci, draw_ci, format_ci

    ci = success_ci(payload)          # payload = mimolab eval json (dict)
    ax.bar(x, ci.pct, ...)
    draw_ci(ax, x, ci)                # Wilson-Fehlerbalken
    print(format_ci(ci))              # "9/16 = 56.2 % [33.2, 76.9]"

Nur Standardbibliothek, damit es in jeder Umgebung läuft.
"""
from dataclasses import dataclass
from math import sqrt
from statistics import NormalDist


@dataclass(frozen=True)
class ProportionCI:
    k: int              # Erfolge
    n: int              # Versuche (z.B. trainierte Modelle)
    p: float            # k / n
    lo: float           # untere Grenze (Anteil, 0..1)
    hi: float           # obere Grenze (Anteil, 0..1)
    confidence: float = 0.95

    # Prozentwerte für Plots
    @property
    def pct(self):
        return 100.0 * self.p

    @property
    def lo_pct(self):
        return 100.0 * self.lo

    @property
    def hi_pct(self):
        return 100.0 * self.hi

    @property
    def yerr_pct(self):
        """Asymmetrische Fehler [[unten], [oben]] für ax.bar/ax.errorbar(yerr=...)."""
        return [[self.pct - self.lo_pct], [self.hi_pct - self.pct]]

    def complement(self):
        """KI des Gegenanteils (n-k)/n, z.B. 'rechts' wenn self 'links' ist. Wilson ist symmetrisch."""
        return ProportionCI(k=self.n - self.k, n=self.n, p=1 - self.p,
                            lo=1 - self.hi, hi=1 - self.lo, confidence=self.confidence)


def wilson_ci(k, n, confidence=0.95):
    """Wilson-Score-Intervall für einen Binomialanteil k/n."""
    if n <= 0:
        raise ValueError("n muss > 0 sein")
    if not 0 <= k <= n:
        raise ValueError(f"k={k} liegt nicht in [0, n={n}]")
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # Für k=0 bzw. k=n exakt auf 0 bzw. 1 klemmen (Rundungsfehler vermeiden).
    lo = 0.0 if k == 0 else max(0.0, centre - half)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return ProportionCI(k=k, n=n, p=p, lo=lo, hi=hi, confidence=confidence)


def success_ci(payload, confidence=0.95):
    """Wilson-KI der Erfolgsrate aus einem mimolab-Eval-Payload (summary.successful / summary.runs)."""
    s = payload["summary"]
    return wilson_ci(int(s["successful"]), int(s["runs"]), confidence)


def laterality_ci(payload_or_summary, confidence=0.95):
    """Wilson-KI des Anteils 'links' unter den erfolgreichen Modellen mit eindeutiger Seite.

    k = side_left, n = side_left + side_right (side_ambiguous wird nicht gezählt).
    Für 'rechts': laterality_ci(...).complement()
    """
    s = payload_or_summary.get("summary", payload_or_summary)
    if "side_left" not in s:
        raise ValueError("Payload enthält keine Laterality (side_left/side_right).")
    left, right = int(s["side_left"]), int(s["side_right"])
    if left + right == 0:
        return None
    return wilson_ci(left, left + right, confidence)



def draw_ci(ax, x, ci,color="black", capsize=2.5, lw=0.8, **kwargs):
    """Zeichnet den Wilson-Fehlerbalken (in %) an Position x."""
    return ax.errorbar(x, ci.pct, yerr=ci.yerr_pct, fmt="none", ecolor=color,
                       elinewidth=lw, capsize=capsize, capthick=lw, zorder=3, **kwargs)


def format_ci(ci, digits=1):
    """'k/n = p % [lo, hi]' für Konsolen-Ausgabe oder Tabellen."""
    return (f"{ci.k}/{ci.n} = {ci.pct:.{digits}f} % "
            f"[{ci.lo_pct:.{digits}f}, {ci.hi_pct:.{digits}f}]")


def _label_columns(rows, label_header):
    """Bedingungen als Label-Spalten. Tupel ('Supine', 'RA') -> zwei Spalten; die erste wird
    bei Wiederholung leer gelassen und zwischen Blöcken kommt ein \\addlinespace."""
    labels = [name if isinstance(name, tuple) else (name,) for name, _ in rows]
    n_lab = len(labels[0]) if labels else 1
    if label_header is None:
        label_header = ("Condition",) + ("",) * (n_lab - 1)
    elif not isinstance(label_header, tuple):
        label_header = (label_header,)
    out, prev = [], None
    for lab in labels:
        shown, sep = list(lab), False
        if n_lab > 1 and prev is not None:
            if lab[0] == prev:
                shown[0] = ""
            else:
                sep = True
        prev = lab[0]
        out.append((" & ".join(shown), sep))
    return n_lab, " & ".join(label_header), out


def latex_ci_table(rows, caption="", label="", label_header=None):
    """LaTeX-Tabelle für den Anhang.

    rows: Liste von (Bedingung, ProportionCI). Bedingung als str ("Supine, 1 mo") oder Tupel
          (("Supine", "1 mo")) für mehrere Label-Spalten.
    label_header: Überschrift(en) der Label-Spalte(n), str oder Tupel.
    """
    conf = int(round(100 * rows[0][1].confidence)) if rows else 95
    n_lab, head, labels = _label_columns(rows, label_header)
    header = head + rf" & $k/n$ & Success [\%] & {conf}\,\% CI [\%]"
    body = []
    for (lab, sep), (_, ci) in zip(labels, rows):
        if sep:
            body.append(r"\addlinespace")
        body.append(rf"{lab} & {ci.k}/{ci.n} & {ci.pct:.1f} & [{ci.lo_pct:.1f}, {ci.hi_pct:.1f}] \\")
    return _wrap_table("l" * n_lab + "rrr", header, body, caption, label)


def _wrap_table(align, header, body, caption, label, small=False):
    lines = [r"\begin{table}[ht]", r"\centering"]
    if small:
        lines.append(r"\small")
    lines += [rf"\begin{{tabular}}{{{align}}}", r"\toprule", header + r" \\", r"\midrule"]
    lines += body
    lines += [r"\bottomrule", r"\end{tabular}"]
    if caption:
        lines.append(rf"\caption{{{caption}}}")
    if label:
        lines.append(rf"\label{{{label}}}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def format_ci_cell(ci, style="pct", digits=0):
    """Kurzform für Tabellenzellen.
    style='pct' -> '56 [33, 77]'     style='kn' -> '9/16: 56 [33, 77]'
    """
    if ci is None:
        return "--"
    s = f"{ci.pct:.{digits}f} [{ci.lo_pct:.{digits}f}, {ci.hi_pct:.{digits}f}]"
    return f"{ci.k}/{ci.n}: {s}" if style == "kn" else s


def latex_ci_grid(grid, row_labels, col_labels, row_header="", col_header="",
                  caption="", label="", style="pct", digits=0, show_n=True, small=True):
    """Matrix-Tabelle, z.B. CEE (Quelle x Ziel) oder DCEE (Aktuierung x Körper).

    grid:       grid[r][c] = ProportionCI (oder None)
    row_labels: Liste von str oder Tupeln (mehrere Label-Spalten, z.B. (Quelle, Aktuierung))
    row_header: str oder Tupel passend zu row_labels
    show_n:     zusätzliche n-Spalte. Ist n innerhalb einer Zeile nicht konstant, steht dort '--'
                und die Zellen dieser Zeile werden als 'k/n: ...' geschrieben.
    """
    row_labels = [r if isinstance(r, tuple) else (r,) for r in row_labels]
    n_lab = len(row_labels[0])
    row_header = row_header if isinstance(row_header, tuple) else (row_header,) + ("",) * (n_lab - 1)
    align = "l" * n_lab + ("r" if show_n else "") + "c" * len(col_labels)
    header = " & ".join(row_header) + (" & $n$" if show_n else "")
    header += " & " + " & ".join(str(c) for c in col_labels)
    if col_header:
        n_pre = n_lab + (1 if show_n else 0)
        header = (" & " * n_pre + rf"\multicolumn{{{len(col_labels)}}}{{c}}{{{col_header}}} \\" + "\n"
                  + rf"\cmidrule(lr){{{n_pre + 1}-{n_pre + len(col_labels)}}}" + "\n" + header)
    body = []
    prev = None
    for lab, row in zip(row_labels, grid):
        # Wiederholte erste Label-Spalte (z.B. Quelle) nur einmal schreiben.
        shown = list(lab)
        if prev is not None and n_lab > 1 and lab[0] == prev:
            shown[0] = ""
        elif prev is not None and n_lab > 1:
            body.append(r"\addlinespace")
        prev = lab[0]
        ns = {ci.n for ci in row if ci is not None}
        row_style = "kn" if show_n and len(ns) > 1 else style
        cells = [format_ci_cell(ci, row_style, digits) for ci in row]
        n = ns.pop() if len(ns) == 1 else "--"
        body.append(" & ".join(shown) + (f" & {n}" if show_n else "") + " & " + " & ".join(cells) + r" \\")
    return _wrap_table(align, header, body, caption, label, small)


def latex_laterality_table(rows, caption="", label="", digits=1, label_header=None):
    """Laterality-Tabelle: Anteil links mit Wilson-KI.

    rows: Liste von (Bedingung, ProportionCI für 'links' oder None); Bedingung als str oder
          Tupel wie bei latex_ci_table.
    """
    conf = next((int(round(100 * ci.confidence)) for _, ci in rows if ci is not None), 95)
    n_lab, head, labels = _label_columns(rows, label_header)
    header = head + rf" & L/$n$ & L [\%] & {conf}\,\% CI [\%]"
    body = []
    for (name, sep), (_, ci) in zip(labels, rows):
        if sep:
            body.append(r"\addlinespace")
        if ci is None:
            body.append(rf"{name} & 0/0 & -- & -- \\")
            continue
        body.append(rf"{name} & {ci.k}/{ci.n} & {ci.pct:.{digits}f} & "
                    rf"[{ci.lo_pct:.{digits}f}, {ci.hi_pct:.{digits}f}] \\")
    return _wrap_table("l" * n_lab + "rrr", header, body, caption, label)


# ---------------------------------------------------------------------------
# Cochran-Armitage-Trendtest
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrendTest:
    z: float                # standardisierte Teststatistik (> 0: Erfolg steigt mit dem Score)
    p: float                # zweiseitig, Normalapproximation
    p_exact: float          # zweiseitig, exakt (bedingt auf die Gesamtzahl der Erfolge)
    ks: tuple
    ns: tuple
    scores: tuple


def cochran_armitage(ks, ns, scores=None):
    """Cochran-Armitage-Trendtest für Anteile k_i/n_i in geordneten Gruppen.

    ks, ns:  Erfolge und Versuche je Gruppe (Gruppen in der Reihenfolge des Scores)
    scores:  Score je Gruppe, z.B. Alter in Monaten [1, 3, 6, 9]; Standard 0, 1, 2, ...

    Voraussetzung: unabhängige Gruppen (verschiedene Policies je Gruppe). Gibt None zurück,
    wenn alle Gruppen 0 % oder alle 100 % haben (kein Test möglich).
    Die exakte Variante summiert über alle Tabellen mit gleichen n_i und gleicher
    Gesamtzahl Erfolge (multivariat hypergeometrisch), sinnvoll bei kleinen n.
    """
    from math import comb, erfc
    from itertools import product

    ks, ns = [int(k) for k in ks], [int(n) for n in ns]
    if len(ks) != len(ns) or len(ks) < 2:
        raise ValueError("ks und ns brauchen dieselbe Länge >= 2")
    scores = list(range(len(ks))) if scores is None else [float(s) for s in scores]
    N, R = sum(ns), sum(ks)
    if R == 0 or R == N:
        return None
    pbar = R / N
    mean_t = sum(n * t for n, t in zip(ns, scores)) / N

    def stat(kk):
        return sum(t * (k - n * pbar) for t, k, n in zip(scores, kk, ns))

    T = stat(ks)
    var = pbar * (1 - pbar) * sum(n * (t - mean_t) ** 2 for n, t in zip(ns, scores))
    z = T / sqrt(var)
    p = erfc(abs(z) / sqrt(2))

    # Exakt: alle (k_1..k_m) mit 0<=k_i<=n_i und Summe R.
    total = comb(N, R)
    p_exact, eps = 0.0, 1e-9 * (abs(T) + 1)
    for head in product(*(range(n + 1) for n in ns[:-1])):
        last = R - sum(head)
        if not 0 <= last <= ns[-1]:
            continue
        kk = (*head, last)
        if abs(stat(kk)) >= abs(T) - eps:
            w = 1
            for k, n in zip(kk, ns):
                w *= comb(n, k)
            p_exact += w / total
    return TrendTest(z=z, p=p, p_exact=min(1.0, p_exact), ks=tuple(ks), ns=tuple(ns), scores=tuple(scores))


def cochran_armitage_ci(cis, scores=None):
    """Wie cochran_armitage, aber direkt aus einer Liste von ProportionCI."""
    return cochran_armitage([c.k for c in cis], [c.n for c in cis], scores)


def format_trend(res, digits=3):
    if res is None:
        return "kein Test (alle 0 % oder alle 100 %)"
    def fp(p):
        lim = 10 ** -digits
        return f"< {lim:.{digits}f}" if p < lim else f"= {p:.{digits}f}"
    return f"z = {res.z:+.2f}, p {fp(res.p)}, p_exakt {fp(res.p_exact)}"


# ---------------------------------------------------------------------------
# Fisher (unabhängige Gruppen) und McNemar (gepaart, dieselben Policies)
# ---------------------------------------------------------------------------

def format_p(p, digits=3):
    """'p = 0.030' bzw. 'p < 0.001'."""
    if p is None:
        return "p = --"
    lim = 10 ** -digits
    return f"p < {lim:.{digits}f}" if p < lim else f"p = {p:.{digits}f}"


def fisher_exact(k1, n1, k2, n2):
    """Fisher's exakter Test, zweiseitig, für k1/n1 vs. k2/n2 (zwei unabhängige Gruppen).

    2x2-Tabelle [[k1, n1-k1], [k2, n2-k2]]. Zweiseitig wie scipy/R: Summe der
    Wahrscheinlichkeiten aller Tabellen (gleiche Ränder), die höchstens so wahrscheinlich
    sind wie die beobachtete.
    """
    from math import comb
    k1, n1, k2, n2 = int(k1), int(n1), int(k2), int(n2)
    if not (0 <= k1 <= n1 and 0 <= k2 <= n2):
        raise ValueError("k muss in [0, n] liegen")
    K, N = k1 + k2, n1 + n2
    total = comb(N, K)
    prob = lambda x: comb(n1, x) * comb(n2, K - x) / total
    p_obs = prob(k1)
    lo, hi = max(0, K - n2), min(n1, K)
    p = sum(prob(x) for x in range(lo, hi + 1) if prob(x) <= p_obs * (1 + 1e-7))
    return min(1.0, p)


def fisher_ci(a, b):
    """Fisher für zwei ProportionCI (auch Laterality-KIs: k = links, n = links + rechts).
    Gibt None zurück, wenn eine Seite None ist (z.B. keine erfolgreichen Modelle)."""
    if a is None or b is None:
        return None
    return fisher_exact(a.k, a.n, b.k, b.n)


def format_fisher(a, b, digits=3):
    """'3/18 vs 9/16: p = 0.030'"""
    fa = f"{a.k}/{a.n}" if a is not None else "0/0"
    fb = f"{b.k}/{b.n}" if b is not None else "0/0"
    return f"{fa} vs {fb}: {format_p(fisher_ci(a, b), digits)}"


@dataclass(frozen=True)
class McNemarResult:
    lost: int      # in A erfolgreich, in B nicht
    gained: int    # in A nicht erfolgreich, in B schon
    n: int         # Anzahl gepaarter Policies
    p: float       # exakt, zweiseitig


def per_run_success(cell):
    """{run: erfolgreich?} aus einer CEE/DCEE-Zelle oder einem Eval-Payload (Feld 'rows')."""
    return {r["run"]: bool(r["successful"]) for r in cell["rows"]}


def mcnemar_exact(a, b):
    """Exakter McNemar-Test für gepaarte Erfolge (dieselben Policies unter zwei Bedingungen).

    a, b: {run: bool} (z.B. per_run_success(cell)) oder direkt CEE/DCEE-Zellen.
    Nur Policies, die in beiden vorkommen, zählen. Getestet wird, ob 'lost' und 'gained'
    gleich wahrscheinlich sind (Binomialtest mit p = 0.5, zweiseitig).
    """
    from math import comb
    if "rows" in a:
        a = per_run_success(a)
    if "rows" in b:
        b = per_run_success(b)
    runs = sorted(set(a) & set(b))
    lost = sum(a[r] and not b[r] for r in runs)
    gained = sum(b[r] and not a[r] for r in runs)
    m = lost + gained
    if m == 0:
        p = 1.0
    else:
        tail = sum(comb(m, i) for i in range(min(lost, gained) + 1)) / 2 ** m
        p = min(1.0, 2 * tail)
    return McNemarResult(lost=lost, gained=gained, n=len(runs), p=p)


def format_mcnemar(res, digits=3):
    return f"lost {res.lost}, gained {res.gained} (n = {res.n}): {format_p(res.p, digits)}"


def holm(pvalues):
    """Holm-Bonferroni-korrigierte p-Werte (gleiche Reihenfolge wie die Eingabe, None bleibt None)."""
    idx = [i for i, p in enumerate(pvalues) if p is not None]
    order = sorted(idx, key=lambda i: pvalues[i])
    m = len(order)
    adj, running = [None] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adj[i] = running
    return adj


def print_tests(tests, digits=3, correct=True):
    """Gibt eine Testfamilie aus: tests = Liste von (Beschreibung, p). Mit correct=True
    zusätzlich Holm-korrigiert innerhalb dieser Familie."""
    adj = holm([p for _, p in tests]) if correct else [None] * len(tests)
    width = max((len(d) for d, _ in tests), default=0)
    for (desc, p), pa in zip(tests, adj):
        extra = f"   (Holm: {format_p(pa, digits)})" if correct and pa is not None else ""
        print(f"  {desc:<{width}}  {format_p(p, digits)}{extra}")


def fisher_test(label, a, b):
    """(Beschreibung, p) für print_tests: '<label>: 3/18 vs 9/16'."""
    fa = f"{a.k}/{a.n}" if a is not None else "0/0"
    fb = f"{b.k}/{b.n}" if b is not None else "0/0"
    return f"{label}: {fa} vs {fb}", fisher_ci(a, b)


def mcnemar_test(label, a, b):
    """(Beschreibung, p) für print_tests aus zwei gepaarten Zellen/Dicts."""
    r = mcnemar_exact(a, b)
    return f"{label}: lost {r.lost}, gained {r.gained} of {r.n}", r.p
