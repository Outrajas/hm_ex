# M2D: frozen palm-roll confirmation on separate subject-07 sequences

> **Execution note (2026-12-05):** the completed M2D run did not satisfy this protocol: it reused GT-visibility-filtered cached CNN coordinates, lacked exact raw A0 crop/affine inputs for fresh inference, and had detector/DexYCB side disagreement in 28/30 initialized streams. Its paired gain is diagnostic. See `M2E_OBSERVATION_FRONTEND_REPAIR_PROTOCOL.md` for the required repair before repeating the confirmation.

## Question and status

Does the fixed, RGB-derived palm-roll initialization improve no-GT-seed tracking on eight subject-07 development sequences **not used to choose the rule**? This is an independent check of the rule within subject 07. The sequences were involved in CNN checkpoint selection, so this is not an untouched model or subject-generalization test.

## Freeze before opening results

- Code hash and checkpoint hash for the V7.0A MobileNetV3-Small frontend; crop normalization and image size; A0 association and side policy; the exact `manopth` side/pose/shape decoder; zero-beta shape setting; the image-derived depth rule; V4 geometric solver; positive-Z half-gain; valid-joint masks; scoring code; and all thresholds.
- Palm-roll formula, wrist/MCP landmark indices, sign and camera convention, angle clipping, palm recentering, and failure behavior. No parameter tuning on the eight confirmation sequences.
- Subjects 08–09 remain sealed. GT hand side and state are available **only to offline scoring**; inference uses the selected candidate side and the predeclared fallback/abstention rule.

## Matched replay

1. Run fresh inference from original RGB through the frozen CNN on the eight separate sequences. Record every scheduled source frame, selected crop/candidate, 2D landmarks, confidence, side, and a checksum of the observation packet. A0 selection and the CNN should be identical for both arms.
2. At each stream's first usable image observation, create one common image-derived state before the orientation intervention. Baseline leaves palm roll at zero; treatment applies only the frozen palm-roll transform and associated palm recentering. Keep depth, shape, selected side and all later solver settings equal.
3. Recursively replay both arms from those seeds. Save full state and MANO joint arrays per frame, not only summary CSVs. Count initialization misses, no-observation frames, stale carries and reacquisition events.
4. Run a gain-one/determinism check against a reference **with the same image-derived seed and observations**. Do not use GT-seeded V7.1 parity as evidence that this no-GT-seed baseline reproduces; its initialization protocol differs.
5. Assert baseline parity at the state and scored-joint level before comparing treatment. Report maximum per-frame difference and any excluded streams. Stop interpretation if parity fails.

## Prespecified reporting

- Primary paired result: mean absolute MPJPE on frames where both arms have a state and GT-valid joints, with eight-sequence cluster bootstrap interval and per-sequence paired changes. Always report the full scheduled-frame denominator and each arm's coverage; do not hide misses by conditioning alone.
- Secondary: absolute P95/max, fraction above 500 and 1,000 mm, root-relative mean/P95, translation XYZ signed/absolute, GT and CNN reprojection, observation-gap drift, and first-frame versus rollout-age bins.
- Stratify by candidate-side agreement with DexYCB metadata **for evaluation only**; report side-matched and side-mismatched frames and streams separately. Do not use that metadata to choose the MANO side or initializer.
- Report CPU median/P95 for fresh CNN inference, initialization, geometric update, MANO decoding and overlay separately. Cached A0 candidate input means this is still not a complete camera-to-display timing benchmark.
- Keep root-rotation error outside cross-run headline comparisons until the M2B/M2C scoring-convention discrepancy is resolved; publish the formula and root coordinate convention.

## Decision

Confirm the palm-roll rule as a development component only if baseline parity passes, the sequence-cluster interval for absolute MPJPE change is below zero, at least six of eight sequence means improve, coverage does not fall, and the severe-error tail is not materially worse. Report all outcomes even if this gate fails. Confirmation does not promote the 0.49-second geometric solver to a CPU live path; fast update and autonomous recovery remain separate gates.
