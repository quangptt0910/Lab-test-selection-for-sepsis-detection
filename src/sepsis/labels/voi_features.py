"""VoI model inputs (M6-2, ADR-0011): the feature row at each decision row t in each panel's
*without* view.

The without view of panel P hides P's values recorded in its look-back window (t - L_P, t] and
after t; everything else is as recorded, unmasked (ADR-0010 §3), or with each draw hidden at the
targets' `base_masking_p` (ADR-0010 amendment, base masking). A VoI target of (t, P) assumes
exactly this state, and the VoI policy reaches it in replay when P has no value in its window, so
the VoI model of P learns from these rows. For draw targets (ADR-0012) each panel gets a row at
its own draws only, and the drop view at t equals the as-recorded row: the draw is never an input.

The rows read only rows <= t of the record (each decision row gets a copy of rows 0 .. t), so they
are view features, not labels. They live beside the targets because building them needs the
record, which `sepsis.features` and `sepsis.action` may never read. Pure; I/O is in
`sepsis.labels.build_voi_features`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from sepsis.data.panels import PANEL_NAMES, validate_panels
from sepsis.data.view import validate_reveal_rows, view_table
from sepsis.features.builder import build_features
from sepsis.labels.voi import DECISION_KEYS, counterfactual_reveal_rows, make_copies

ROW_KEYS = [*DECISION_KEYS, "panel"]


def decision_feature_rows(
    record: pd.DataFrame,
    decisions: pd.DataFrame,
    *,
    panels_config: Mapping[str, Any],
    features_config: Mapping[str, Any],
    base_masking_p: float = 0.0,
    masking_seed: int = 0,
    scope: str = "window",
) -> pd.DataFrame:
    """`patient_id, t, panel` and the feature columns: one row per decision row and panel, the
    feature row at t of that panel's without view. `record` is cleaned, whole records.

    `base_masking_p` and `masking_seed` must be the targets' (`VoiConfig`): the mask is keyed by
    the real patient and hour, so the row at t is the state the target of (t, P) assumes.

    With a `panel` column in `decisions` (draw targets, ADR-0012) each panel gets rows at its own
    decision rows only; `scope` is the targets' (`VoiConfig.scope`). With the draw scope the
    without view hides only row t, which the view at t cannot show yet, so the row at t is the
    as-recorded feature row."""
    validate_panels(dict(panels_config))
    per_panel = "panel" in decisions.columns
    shared = None
    if len(decisions) and not per_panel:
        shared = make_copies(record, decisions[DECISION_KEYS], horizon=0)  # rows 0 .. t
    parts = []
    for panel in PANEL_NAMES:
        if per_panel:
            mine = decisions.loc[decisions["panel"] == panel, DECISION_KEYS]
            if mine.empty:
                continue
            copies = make_copies(record, mine, horizon=0)
        elif shared is None:
            break
        else:
            copies = shared
        last = copies.record["hour"].to_numpy() == copies.t
        reveal = counterfactual_reveal_rows(
            copies,
            panels_config,
            panel,
            with_request=False,
            base_masking_p=base_masking_p,
            masking_seed=masking_seed,
            scope=scope,
        )
        validate_reveal_rows(copies.record, reveal, panels_config)
        built = build_features(
            view_table(copies.record, reveal), features_config, panels_config=panels_config
        )
        at_t = built[last].drop(columns=["patient_id", "hour"]).reset_index(drop=True)
        keys = pd.DataFrame(
            {"patient_id": copies.source[last], "t": copies.t[last], "panel": panel}
        )
        parts.append(pd.concat([keys, at_t], axis=1))
    if not parts:
        return pd.DataFrame({c: pd.Series(dtype=object if c != "t" else int) for c in ROW_KEYS})
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(ROW_KEYS, kind="stable").reset_index(drop=True)
