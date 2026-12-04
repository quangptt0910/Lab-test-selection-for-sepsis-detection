# Experiment log

Append-only. One row per run of the `run-experiment` skill. A changed result gets a new id.

Setups are defined in ADR-0004. `eval` is `dev` for every development run and `test` only for the final evaluation.

| id | date | sha | config | eval | A→B utility (pessimistic) | B→A utility (pessimistic) | mix→A utility (optimistic) | mix→B utility (optimistic) | AUROC (mean of 4) | labs/pt-day | note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| b0-001 | 2026-11-19 | 0f8fe74 | configs/b0_rules.yaml | dev | 0.055 | 0.078 | 0.096 | 0.055 | 0.654 | — |  |
| b1-001 | 2026-11-19 | 13837f8 | configs/b1_logistic.yaml | dev | 0.224 | 0.293 | 0.332 | 0.268 | 0.752 | — |  |
| b2-001 | 2026-11-19 | 13837f8 | configs/b2_lightgbm.yaml | dev | 0.309 | 0.314 | 0.426 | 0.363 | 0.807 | — |  |
| b2-002 | 2026-11-19 | 13837f8 | configs/b2_002_bagging.yaml | dev | 0.305 | 0.311 | 0.425 | 0.352 | 0.809 | — |  |
| b2-003 | 2026-11-19 | 13837f8 | configs/b2_003_slower.yaml | dev | 0.312 | 0.326 | 0.425 | 0.364 | 0.811 | — |  |
| b2-004 | 2026-11-19 | 13837f8 | configs/b2_004_leaves15.yaml | dev | 0.309 | 0.328 | 0.423 | 0.355 | 0.808 | — |  |
| b2-005 | 2026-11-19 | 13837f8 | configs/b2_005_minchild500.yaml | dev | 0.308 | 0.308 | 0.424 | 0.355 | 0.807 | — |  |
| b2-006 | 2026-11-19 | 13837f8 | configs/b2_006_no_hours_since.yaml | dev | 0.286 | 0.336 | 0.413 | 0.333 | 0.800 | — |  |
| b3-001 | 2026-11-22 | 725518f | configs/b3_001_sig_vitals.yaml | dev | 0.304 | 0.350 | 0.424 | 0.361 | 0.808 | — | b2-001 + sig_vitals + sig_vitals_cumsum (M4-1) |
| b3-002 | 2026-11-22 | 725518f | configs/b3_002_sig_psofa.yaml | dev | 0.310 | 0.339 | 0.425 | 0.370 | 0.810 | — | b3-001 + sig_partial_sofa (M4-1) |
| b2-011 | 2026-11-22 | 725518f | configs/b2_011_seed1.yaml | dev | 0.308 | 0.283 | 0.422 | 0.369 | 0.805 | — | b2-001 with seed 1 (seed repeat, M4-1) |
| b2-012 | 2026-11-22 | 725518f | configs/b2_012_seed2.yaml | dev | 0.303 | 0.309 | 0.419 | 0.361 | 0.807 | — | b2-001 with seed 2 (seed repeat, M4-1) |
| b3-011 | 2026-11-22 | 725518f | configs/b3_011_seed1.yaml | dev | 0.303 | 0.304 | 0.419 | 0.375 | 0.809 | — | b3-002 with seed 1 (seed repeat, M4-1) |
| b3-012 | 2026-11-22 | 725518f | configs/b3_012_seed2.yaml | dev | 0.305 | 0.323 | 0.418 | 0.369 | 0.811 | — | b3-002 with seed 2 (seed repeat, M4-1) |
| r-none-001 | 2026-11-28 | 13a22af | configs/replay_b2.yaml | dev | 0.268 | 0.166 | 0.337 | 0.262 | 0.761 | 0.0 | M5-2 baseline policies; source b2-001; labs/pt-day A→B 0.0, B→A 0.0, mix→A 0.0, mix→B 0.0; unavailable rate A→B —, B→A —, mix→A —, mix→B — |
| r-all-001 | 2026-11-28 | 13a22af | configs/replay_b2.yaml | dev | 0.309 | 0.314 | 0.426 | 0.363 | 0.807 | 168.0 | M5-2 baseline policies; source b2-001; labs/pt-day A→B 168.0, B→A 168.0, mix→A 168.0, mix→B 168.0; unavailable rate A→B 0.642, B→A 0.525, mix→A 0.525, mix→B 0.642 |
| r-asrec-001 | 2026-11-28 | 13a22af | configs/replay_b2.yaml | dev | 0.309 | 0.314 | 0.426 | 0.363 | 0.807 | 11.6 | M5-2 baseline policies; source b2-001; labs/pt-day A→B 9.1, B→A 14.1, mix→A 14.1, mix→B 9.1; unavailable rate A→B 0.000, B→A 0.000, mix→A 0.000, mix→B 0.000 |
| r-voi-001 | 2026-11-29 | 66d67cb | configs/replay_voi.yaml | dev | 0.274 | 0.319 | 0.396 | 0.315 | 0.785 | 10.8 | M6-2 screening at lambda 0, not a keep decision; M6-3 sweeps lambda; source b2-001; labs/pt-day A→B 11.5, B→A 11.5, mix→A 9.9, mix→B 10.2; unavailable rate A→B 0.729, B→A 0.642, mix→A 0.591, mix→B 0.713 |
| r-voi-002 | 2026-12-02 | d93cc70 | configs/replay_voi_002.yaml | dev | 0.270 | 0.320 | 0.385 | 0.296 | 0.779 | 8.0 | replay of VoI screen arm 006 (sign split on soft0.03_h12) at lambda 0; compare with r-voi-001, not a keep decision; source b2-001; labs/pt-day A→B 9.0, B→A 8.5, mix→A 7.2, mix→B 7.2; unavailable rate A→B 0.690, B→A 0.533, mix→A 0.520, mix→B 0.704 |
| r-voi-004 | 2026-12-03 | 0cdf669 | configs/replay_voi_004.yaml | dev | 0.267 | 0.173 | 0.349 | 0.269 | 0.762 | 0.4 | M6-3 lambda sweep, arm 006 on configs/voi.yaml, lambda = training-side q 0.5 quantile of max VoI/cost; not a keep decision; source b2-001; labs/pt-day A→B 0.5, B→A 0.2, mix→A 0.7, mix→B 0.4; unavailable rate A→B 0.299, B→A 0.148, mix→A 0.174, mix→B 0.315 |
| r-voi-005 | 2026-12-03 | ec36df5 | configs/replay_voi_005.yaml | dev | 0.270 | 0.290 | 0.384 | 0.294 | 0.774 | 4.2 | M6-3 lambda sweep, arm 006 on configs/voi.yaml, fixed lambda 0.0005 (grid set after r-voi-004); not a keep decision; source b2-001; labs/pt-day A→B 4.9, B→A 4.1, mix→A 4.5, mix→B 3.2; unavailable rate A→B 0.555, B→A 0.341, mix→A 0.374, mix→B 0.513 |
| r-voi-006 | 2026-12-03 | b373f1d | configs/replay_voi_006.yaml | dev | 0.270 | 0.241 | 0.383 | 0.295 | 0.770 | 2.9 | M6-3 lambda sweep, arm 006 on configs/voi.yaml, fixed lambda 0.001 (grid set after r-voi-004); not a keep decision; source b2-001; labs/pt-day A→B 4.0, B→A 2.2, mix→A 3.3, mix→B 2.0; unavailable rate A→B 0.507, B→A 0.257, mix→A 0.313, mix→B 0.430 |
| r-voi-007 | 2026-12-03 | 9dd8403 | configs/replay_voi_007.yaml | dev | 0.270 | 0.190 | 0.366 | 0.274 | 0.765 | 1.6 | M6-3 lambda sweep, arm 006 on configs/voi.yaml, fixed lambda 0.002 (grid set after r-voi-004); not a keep decision; source b2-001; labs/pt-day A→B 2.8, B→A 0.8, mix→A 1.8, mix→B 1.0; unavailable rate A→B 0.423, B→A 0.183, mix→A 0.252, mix→B 0.363 |
| r-red-001 | 2026-12-03 | d8b6228 | configs/replay_red_001.yaml | dev | 0.274 | 0.318 | 0.414 | 0.346 | 0.795 | 5.9 | M6-3 reduction, arm red-002 (sign_split soft0.03_h12, draw targets), drop share 0.5, seed 0; source b2-001; labs/pt-day A→B 5.2, B→A 8.5, mix→A 6.2, mix→B 3.8; unavailable rate A→B 0.000, B→A 0.000, mix→A 0.000, mix→B 0.000 |
| r-rnd-001 | 2026-12-03 | d8b6228 | configs/replay_red_001.yaml | dev | 0.280 | 0.327 | 0.416 | 0.325 | 0.792 | 5.8 | M6-3 reduction, arm red-002 (sign_split soft0.03_h12, draw targets), drop share 0.5, seed 0; source b2-001; labs/pt-day A→B 4.6, B→A 7.0, mix→A 7.0, mix→B 4.6; unavailable rate A→B 0.000, B→A 0.000, mix→A 0.000, mix→B 0.000 |
| r-keep-001 | 2026-12-03 | d8b6228 | configs/replay_red_001.yaml | dev | 0.309 | 0.314 | 0.426 | 0.363 | 0.807 | 11.6 | M6-3 reduction, arm red-002 (sign_split soft0.03_h12, draw targets), drop share 0.5, seed 0; source b2-001; labs/pt-day A→B 9.1, B→A 14.1, mix→A 14.1, mix→B 9.1; unavailable rate A→B 0.000, B→A 0.000, mix→A 0.000, mix→B 0.000 |
| r-red-002 | 2026-12-04 | 6414900 | configs/replay_red_002.yaml | dev | 0.275 | 0.319 | 0.416 | 0.350 | 0.795 | 5.9 | M6-3 reduction, arm red-002 (sign_split soft0.03_h12, draw targets), drop share 0.5, seed 1; source b2-001; labs/pt-day A→B 5.3, B→A 8.4, mix→A 6.1, mix→B 3.8; unavailable rate A→B 0.000, B→A 0.000, mix→A 0.000, mix→B 0.000 |
| r-rnd-002 | 2026-12-04 | 6414900 | configs/replay_red_002.yaml | dev | 0.279 | 0.324 | 0.419 | 0.339 | 0.794 | 5.8 | M6-3 reduction, arm red-002 (sign_split soft0.03_h12, draw targets), drop share 0.5, seed 1; source b2-001; labs/pt-day A→B 4.5, B→A 7.0, mix→A 7.0, mix→B 4.5; unavailable rate A→B 0.000, B→A 0.000, mix→A 0.000, mix→B 0.000 |
