"""Names and routing rules for topic candidate groups; the values follow the active field."""

import json
from pathlib import Path

from utils.field_profile import FIELD, config_path

EXPLICIT_QUANTUM = f"explicit_{FIELD}"
INTRINSICALLY_QUANTUM = f"intrinsically_{FIELD}"
BROAD_RELATED = "broad_related"

TOPIC_GROUPS = {
    EXPLICIT_QUANTUM,
    INTRINSICALLY_QUANTUM,
    BROAD_RELATED,
}

_CONFIG = Path(__file__).resolve().parents[2] / config_path("discovery_terms")
_DIRECT_TERMS = {
    term.casefold()
    for term in json.loads(_CONFIG.read_text(encoding="utf-8"))["term_groups"]["direct"]
}


def _pipe_values(value):
    return {
        item.strip().casefold() for item in (value or "").split("|") if item.strip()
    }


def candidate_group(candidate):
    """Return the inclusion group for one topic-inventory row.

    Conditional taxonomy domains retain the broad paper-level confirmation gate.
    Otherwise a direct term of the field (``quantum``) in the topic name is explicit,
    another configured name match is intrinsic to the field, and keyword-only discovery
    is broad related.
    """
    if candidate.get("taxonomy_gate") == "conditional":
        return BROAD_RELATED
    matched_name_terms = _pipe_values(candidate.get("matched_name_terms"))
    if matched_name_terms & _DIRECT_TERMS:
        return EXPLICIT_QUANTUM
    if matched_name_terms:
        return INTRINSICALLY_QUANTUM
    return BROAD_RELATED
