# M2B: RGB-only MANO initialization and recovery pilot

## Question

Can the frozen detection/landmark frontend and a bounded geometric initializer produce a usable camera-space MANO state **without any GT seed**? This isolates the missing first-frame/reacquisition step before changing the updater or training on the full DexYCB corpus.

## Inputs and frozen components

- Use development DexYCB RGB streams, calibration intrinsics and GT annotations for **offline scoring only**. Exclude sealed subjects 08–09.
- Freeze A0 single-target association, the V7.0A MobileNetV3-Small 2D frontend, image normalization, joint order, the V7.3C positive-Z half-gain C0 update, and the exact V7.1 `manopth` decoder.
- Do not supply GT crop, GT state, GT shape, GT translation, future frames, or MediaPipe hand-local world landmarks to the initializer. Use a fixed population-mean beta for the primary result. An oracle-beta row may be reported separately as a diagnostic.
- Use the matched 640×480 camera intrinsics and source-frame IDs. Log all missed detections and rejected candidates.

## Candidate initializer

1. On the first valid A0-selected observation, infer a coarse metric depth from calibrated focal length, observed palm width and a **predeclared** population hand-size prior. This is an explicit prior, not evidence that monocular RGB determines absolute scale.
2. Generate a small fixed bank of right/left-compatible root orientations and neutral/partly-flexed MANO poses. Fit each seed to the observed 2D landmarks with a bounded iteration and time budget; choose by observation-weighted reprojection plus a frozen anatomical prior.
3. Publish state validity, candidate score and source-frame timestamp. During no-observation intervals, propagate or abstain with a fixed age limit. After stale loss, rerun the same initializer from a new A0 candidate.
4. Do not tune the seed bank or weights on the evaluation streams after viewing results. If a pilot is needed to set them, split fit and confirmation sequences first.

## Controls

- GT-seeded C0 half-gain: upper-bound reference under the prior V7.3C protocol, clearly labeled oracle initialization.
- Hold-last from the same no-GT initial state: tests whether the updater helps once initialization is imperfect.
- Initializer-only: first state carried without recursive C0 corrections.
- Optional oracle-beta diagnostic: quantifies shape-prior impact and is never folded into the primary claim.

## Outputs and scoring

- Per-frame packet with RGB frame ID, candidate and state validity, state64, projected joints, MANO mesh reference, initialization/recovery event, and wall-clock stage timings.
- Absolute and root-relative MPJPE mean/P95/max on all eligible frames, plus failure/abstention coverage. Report error on the **first initialized frame** and at rollout ages 1–5, 6–15, 16–30 and 31+.
- Translation XYZ signed and absolute errors, root rotation, 2D reprojection to both detected and GT joints, and mesh video with failures visible.
- Recovery delay and error following genuine observation gaps; if none exist, state that explicitly. Do not relabel synthetic dropouts as natural recoveries.
- CPU median/P95 for locator, CNN, initialization, recursive update, MANO and drawing. Initializer cost may be higher than normal updates but must be measured separately from steady-state latency.

## Decision gate

Proceed to a recorded-camera demo only if the no-GT-seed run produces visibly aligned MANO overlays on more than one development sequence, reports coverage and catastrophic failures honestly, and improves over its own initializer-only/hold-last controls. The GT-seeded C0 result is a reference, not a requirement that the first pilot immediately match 143.05 mm. Freeze the initializer before one independent confirmation. If coarse depth or orientation is the limiting error, target that failure before broad updater retraining.

## Webcam use

The existing 2,054-frame session can test packet continuity and visual overlay, but has no calibrated camera-space depth GT. Its `gsft.rgb.observation.v1` packets contain candidate 2D landmarks and recorded timestamps. Do not score absolute 3D MPJPE from that session.
