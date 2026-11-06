"""Kurzbezeichnungen der Missing-Limb-Konfigurationen für Tabellen.

    from results.limb_labels import short_limb_label, LIMB_LEGEND
    short_limb_label('leftleg_rightarm_metabolicpen34')  # -> 'RA + LL'
"""

# Feste Reihenfolge, damit supine ('rightarm_leftleg') und prone ('leftleg_rightarm') gleich heißen.
_ORDER = ["RA", "LA", "RL", "LL"]
_TOKENS = {
    "rightarm": ["RA"],
    "leftarm": ["LA"],
    "rightleg": ["RL"],
    "leftleg": ["LL"],
    "rightside": ["RA", "RL"],
    "leftside": ["LA", "LL"],
}

LIMB_LEGEND = "RA/LA: right/left arm, RL/LL: right/left leg"


def short_limb_label(suffix, none_label="none"):
    """Fehlende Gliedmaßen als Kürzel, z.B. 'RA + LA + LL'. Baseline (age9...) -> none_label."""
    limbs = set()
    for token in suffix.split("_"):
        limbs.update(_TOKENS.get(token, []))
    if not limbs:
        return none_label
    return " + ".join(l for l in _ORDER if l in limbs)
