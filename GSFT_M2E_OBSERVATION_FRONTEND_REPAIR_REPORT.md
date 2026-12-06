# GSFT M2E — Observation frontend repair and paired replay

**Status:** replay and analysis complete

**Decision:** palm-roll initialization remains a promising development rule; the tracker is still not ready for deployment

**Evaluation data:** eight subject-07 sequences, four camera streams per sequence
**Protected data:** subjects 08–09 were not used

## Executive result

With fresh, frozen-CNN coordinates and an inference-time hand-side mapping, palm-roll initialization reduced mean absolute MPJPE from **450.15 mm to 392.21 mm** over **1,762 paired scored frames**. Mean root-relative MPJPE fell from **89.95 mm to 68.13 mm**. All eight sequence groups improved on both metrics. A sequence-cluster bootstrap interval for the absolute-error gain was **43.07–72.96 mm**.

This is useful evidence that the palm-roll initialization helps under this repaired observation path. It is not an independent confirmation: the hand-side rule was selected after visually reviewing this same subject-07 cohort. And the resulting errors remain extremely large: treatment P95 was **830.25 mm**, maximum **1,138.16 mm**, and the CPU geometric update median was about **520 ms**.

## Protocol

- Replayed the eight subject-07 development sequences through four camera views: **32 sequence-camera streams** and **2,352 scheduled RGB frames**.
- Re-ran the frozen MediaPipe detector only on these existing images. Every candidate was retained. The frozen A0 candidate selection was used; DexYCB labels did not choose candidates during inference.
- Ran the frozen epoch-5 MobileNetV3-Small checkpoint on the exact selected A0 crops. The checkpoint SHA-256 was `e6edd4fee273be0d1df56659c819596f8d628637fcd26b5c1f0e013940a946ac`.
- Exported all 21 CNN coordinates without GT-visibility filtering. The visibility head and confidence weighting were not used in the MANO fit.
- Used the fixed M2D W1 geometric solver, image-derived initialization, fixed zero MANO shape coefficients, and the frozen positive-Z half-gain update. Compared C0 with the same initialization plus the palm-roll transform. No solver sweep or model training was run.
- Used DexYCB annotations, calibration, and side labels for offline evaluation. The rule supplied to inference was `MANO side = opposite(MediaPipe handedness)` for unmirrored RGB. The visual audit that motivated this mapping examined this same development cohort, so the result is exploratory and has selection leakage for the side rule.

## Data coverage and integrity checks

| Check | Result |
|---|---:|
| Scheduled RGB frames | 2,352 |
| A0 candidate selected | 1,503 (63.9%) |
| Fresh CNN outputs on selected frames | 1,503 |
| Initialized streams | 30 / 32 |
| Streams without a usable initial observation | 2 |
| Paired GT-valid scored frames | 1,762 |
| Scored frames without a usable observation | 300 |
| Frames selected in prior saved frontend output | 1,462 |
| Additional selected frames recovered by fresh inference | 41 |

The two uninitialized streams were `20200928_154023_932122060857` and `20200928_154054_932122060857`. They remain failures in the report; they were not silently removed from the coverage denominator. Paired 3D metrics are necessarily computed only where both replay states and valid GT pose are available.

**Detector parity:** new versus cached detector outputs matched on all 2,352 frames: zero candidate-count mismatches, zero A0 handedness mismatches, and maximum score difference `1.11e-16`.

**CNN parity:** on the 30,695 joint rows shared with the earlier saved predictions, maximum coordinate difference was `5.68e-14` px and maximum entropy-score difference `9.71e-17`. Fresh inference added 41 selected frames previously missing from the saved predictions.

**Replay parity:** duplicate seed-fit parity had maximum state difference `0.0`. Full frame-by-frame parity was verified on one designated stream (64 scored rows; maximum state difference `0.0` for both C0 and palm-roll). Do not interpret that as a full-frame parity test on all 32 streams.

## Paired 3D and image-space results

| Metric | C0 | Palm-roll | Change |
|---|---:|---:|---:|
| Absolute MPJPE mean | 450.15 mm | **392.21 mm** | −57.94 mm (−12.9%) |
| Absolute MPJPE median | 463.14 mm | **341.23 mm** | −121.91 mm |
| Absolute MPJPE P95 | 883.34 mm | **830.25 mm** | −53.09 mm |
| Absolute MPJPE maximum | 1,210.64 mm | **1,138.16 mm** | −72.48 mm |
| Frames above 500 mm | 766 / 1,762 (43.5%) | **600 / 1,762 (34.1%)** | −166 frames |
| Frames above 1,000 mm | 35 / 1,762 (2.0%) | **11 / 1,762 (0.6%)** | −24 frames |
| Root-relative MPJPE mean | 89.95 mm | **68.13 mm** | −21.82 mm (−24.3%) |
| Root-relative MPJPE P95 | 184.41 mm | **146.14 mm** | −38.27 mm |
| Reprojection to DexYCB 2D mean | 61.05 px | **51.22 px** | −9.83 px |
| Reprojection to CNN observations mean | 48.08 px | **39.25 px** | −8.83 px |

The sequence-bootstrap 95% interval for the pooled absolute MPJPE gain (C0 minus palm-roll) was **43.07 to 72.96 mm**. Equal-sequence-weighted gain was **58.21 mm**. All **8/8** sequence groups improved in absolute MPJPE and all **8/8** improved in both absolute and root-relative MPJPE.

### Sequence means

| Subject-07 sequence | C0 absolute / root-relative | Palm absolute / root-relative | Absolute / root-relative gain |
|---|---:|---:|---:|
| 20200928_143531 | 428.69 / 92.20 mm | 362.22 / 76.00 mm | 66.46 / 16.20 mm |
| 20200928_143854 | 484.08 / 86.78 mm | 452.34 / 69.70 mm | 31.74 / 17.08 mm |
| 20200928_144157 | 603.05 / 90.66 mm | 521.47 / 60.00 mm | 81.57 / 30.66 mm |
| 20200928_154023 | 451.42 / 101.65 mm | 353.68 / 91.19 mm | 97.74 / 10.46 mm |
| 20200928_154054 | 433.17 / 83.81 mm | 386.47 / 81.22 mm | 46.70 / 2.59 mm |
| 20200928_154157 | 350.00 / 91.53 mm | 295.80 / 60.90 mm | 54.21 / 30.63 mm |
| 20200928_155144 | 439.95 / 91.28 mm | 375.87 / 55.41 mm | 64.08 / 35.86 mm |
| 20200928_155840 | 419.76 / 82.22 mm | 396.61 / 57.08 mm | 23.15 / 25.14 mm |

### Camera breakdown

| Camera | C0 absolute mean | Palm-roll absolute mean | Difference |
|---|---:|---:|---:|
| 836212060125 | 612.2 mm | 493.0 mm | −119.2 mm |
| 840412060917 | 317.0 mm | 319.3 mm | +2.3 mm (slight regression) |
| 932122060857 | 383.2 mm | 337.0 mm | −46.2 mm |
| 932122061900 | 459.8 mm | 398.3 mm | −61.5 mm |

## Hand-side audit and observation gaps

Among the 1,503 selected frames, the raw MediaPipe side matched DexYCB's offline side label on **195 (13.0%)**; the opposite-side inference mapping matched on **1,308 (87.0%)**. This supports checking the mirrored/unmirrored handedness convention, but it does not independently validate the mapping because the same cohort informed its selection. The remaining mismatch frames show that a single deterministic inversion is not universally correct.

There were 300 scored frames without a usable observation. Mean absolute error on gap frames was **560.91 mm (C0)** and **535.12 mm (palm-roll)**; on observed frames it was **427.43 mm** and **362.89 mm** respectively. Palm-roll helped on both strata, but the absolute error remained high and gaps remained a weakness.

## Runtime

CPU geometric-fit median across stream medians was **519.60 ms**; the 95th percentile of stream medians was **760.61 ms**. This is about 1.9 updates/s at the median, far below a live CPU target. CNN batch extraction was completed on CPU; per-stream batch times ranged from about 0.13 to 3.47 seconds and should not be confused with capture-to-display latency.

## Interpretation and decision

1. Fresh detector output reproduces the cached detector path exactly; the side-convention repair changes which MANO side is used, not which A0 candidate was selected.
2. Fresh CNN inference reproduces saved coordinates on the shared rows and restores 41 missing selected-frame predictions. GT-visibility filtering was removed from inference inputs.
3. Palm-roll initialization again improves mean 3D error across all eight sequence groups, including root-relative error. This is encouraging development evidence.
4. The eight sequences also informed the side mapping audit, so the bootstrap interval does not account for that design choice. Treat the result as an exploratory corrected replay, not independent confirmation.
5. The P95 and maximum errors remain far too high, and the geometric update remains roughly half a second. No live tracking capability is established.

The M2E numbers should not be compared directly with the earlier M2D report's 387.19-to-307.93 mm result. M2D used GT-visibility-filtered coordinates and had detector/DexYCB side disagreement in 28 of 30 initialized streams. M2E changes both observation eligibility and the side mapping; the difference between reports does not by itself imply a regression or improvement over M2D.

**Decision:** retain palm-roll as a development candidate and preserve M2E outputs. Do not call the hand-side rule validated, do not open subjects 08–09, and do not claim real-time tracking. Next, validate the frozen side mapping and palm-roll rule on a subject-07 sequence group that was not used for the side audit, with no changes after the mapping is frozen. Then isolate the extreme global-state errors before further updater training or CPU optimization.

## Output files

The replay and artifacts are in `04_reports/GSFT_M2E_OBSERVATION_FRONTEND_REPAIR_v1/`:

- `detector_parity.json`
- `side_audit_contact_sheet.png` and `side_audit_examples.json`
- `observation_export_summary.json` and `observation_chunks/`
- `replay/summary_m2e.json`
- `replay/per_sequence_m2e.csv`
- `replay/per_frame_*.csv`
- `replay/states_*.npz`
- `replay/full_stream_parity.json`
- replay scripts and logs under `replay/`

The summary JSON and per-sequence table are the aggregate sources for this report. Detailed frame/state artifacts preserve the paired trajectories.
