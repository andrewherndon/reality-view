# Reality View (chase cam) — research tests

Tesla-style "Reality View" for the Mustang head unit: a virtual chase camera above and behind the car,
built from car cameras. Plan (from `research/REPORT.md`): a Surface-side geometry render (bowl + depth +
Mustang mesh) as the always-on fallback, a one-step refiner (Difix/Fixer) for realism, in the cloud
first, then possibly distilled onto the Surface; route memory (prior splats) later.

- **Results: `RESULTS.md`** — one section per test, pass/fail and what it decides.
- `tests/tN/` — scripts and raw output for each test.
- `photos/` — Z Flip 7 ultrawide (0.5×) photos standing in for the car cameras until hardware arrives.

Hardware now: Surface Pro 11 (X1P-64-100, Adreno X1-85, Arch Linux ARM, `ssh andre@<surface-ip>`)
and an M-series Mac. No car cameras, no 5G router yet (T1/T2 skipped).

Test order: T0 Surface GPU → T3 calibration → T4 bowl render → T5 learned depth → T6 Difix realism gap →
T7 refiner speed. Later: T8 CARLA, T9 public-data training, T10–T12 need the real rig.
