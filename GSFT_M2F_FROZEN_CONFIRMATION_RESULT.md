# GSFT M2F: frozen palm-roll confirmation on subject 07

**Reported result:** 2026-12-07. The numerical outcome below was supplied in the project result update; the scored CSVs and state files were not available in this local checkout for an independent rescore. The local pre-outcome selection manifest and runner were inspected, including verification that the manifest SHA-256 matches the value pinned in the runner.

## Question and design

M2E found that RGB palm-roll initialization improved a camera-only MANO replay, but the hand-side mapping had been selected after inspecting the same cohort. M2F froze that mapping and the palm-roll rule, then used eight different subject-07 sequences. It tests transfer across sequences within the development subject. It is not an unseen-subject test.

The selection manifest reports 100 subject-07 sequence folders, excludes the 16 M2B/M2C and M2D/M2E sequences plus visual side-audit examples, and identifies 84 eligible sequences. It selects the first eight qualifying sequences in lexical order, requiring all four fixed cameras and contiguous RGB frame names from zero. The selected IDs are `20200928_143328`, `143425`, `143500`, `143606`, `143637`, `143703`, `143727`, and `143806` (each with the `20200928_` prefix). The manifest reports no overlap with prior cohorts or the M2E side audit. Its SHA-256 is `5942D84EB5B0AE9DEC64AFAF3FC5AC6182FD80DDA08392C885A2E643B48AAB91`; the local runner pins that exact hash and the frozen CNN checkpoint hash `e6edd4fee273be0d1df56659c819596f8d628637fcd26b5c1f0e013940a946ac`.

The reported CPU run scheduled 32 streams and 2,352 frames. MediaPipe detector and frozen CNN inference produced 1,607 selected-candidate/CNN frames. Thirty streams initialized; two lacked a usable initial observation. The paired, GT-valid score contains 1,766 frames. The CNN checkpoint, A0 candidate policy, `opposite(MediaPipe handedness)` MANO-side rule, fixed zero shape, W1 solver, and +0.5 gain on positive camera-Z increments stayed frozen. Baseline and palm-roll treatment shared image-derived seeds except for the initialization transform. GT was used for scoring only; GT visibility and CNN confidence did not alter fitting. Subjects 08–09 remained sealed.

## Reported paired results

| Metric | C0 | Palm roll | Difference |
| --- | ---: | ---: | ---: |
| Absolute MPJPE mean | 376.81 mm | **273.41 mm** | −103.40 mm (−27.4%) |
| Root-relative MPJPE mean | 77.96 mm | **52.14 mm** | −25.82 mm |
| Absolute MPJPE P95 | 842.34 mm | **718.56 mm** | −123.78 mm |
| Absolute MPJPE maximum | 1,246.65 mm | **1,012.13 mm** | −234.52 mm |
| Frames above 500 mm | 564 | **315** | −249 |
| Frames above 1,000 mm | 42 | **5** | −37 |
| GT reprojection mean | 53.65 px | **37.87 px** | −15.78 px |

All eight sequence means improved on absolute and root-relative MPJPE, and gains were positive in all four camera views. The reported sequence-cluster bootstrap 95% interval for the pooled absolute-MPJPE gain was **72.12–139.78 mm**. These comparisons are within M2F's paired frames; raw M2F and M2E aggregate levels should not be interpreted as a controlled between-cohort improvement.

The geometric fit reportedly took **489.54 ms median** and **757.97 ms P95**, about two updates/s at the median before the rest of the capture-to-display pipeline. The P95 remains 718.56 mm, maximum 1,012.13 mm, and 315 scored treatment frames exceed 500 mm. Improvement during observation gaps does not establish dependable reacquisition or hand identity.

## Decision

M2F supports the fixed palm-roll rule as the **current subject-07 development solver baseline** under this camera-only, fixed-shape protocol. It resolves the specific M2E concern that the side rule was chosen on the same sequence cohort, while retaining the limits of one development subject and the frozen CNN checkpoint's earlier selection history. It does not validate unseen-subject generalization, two-hand tracking, a reliable autonomous tracker, or live CPU inference.

Keep subjects 08–09 sealed until the entire system and evaluation protocol are frozen. The next engineering work is to explain and reduce the remaining global-state error tail and replace or sharply reduce the roughly half-second geometric fit. Measure the full capture-to-display pipeline on the target CPU before claiming a live rate.
