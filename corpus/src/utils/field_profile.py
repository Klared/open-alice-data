"""Names and paths of the active field: `FIELD=quantum` (default), `photonics` or `nanofabrication`."""

import os

PREFIXES = {
    "quantum": "sweden_quantum",
    "photonics": "nordic_photonics",
    "nanofabrication": "nordic_nanofabrication",
}

FIELD = os.environ.get("FIELD") or "quantum"
if FIELD not in PREFIXES:
    raise SystemExit(f"Unknown FIELD={FIELD!r}; choose one of {', '.join(PREFIXES)}")

# Quantum keeps the topic snapshot its corpus was built from.
SNAPSHOT_STEM = (
    "data/openalex_topics_snapshot"
    if FIELD == "quantum"
    else "data/nordic_topics_snapshot"
)


def config_path(name):
    return f"config/{PREFIXES[FIELD]}_{name}.json"


def data_path(name):
    return f"data/{PREFIXES[FIELD]}_{name}"
