# M2F: frozen side mapping and palm-roll confirmation

## Status and question

M2E repaired the observation path and found a 450.15 → 392.21 mm paired absolute MPJPE improvement on eight subject-07 sequences. That result is exploratory because the same sequences informed the `opposite(MediaPipe handedness)` MANO-side mapping. M2F asks whether the **already fixed** side mapping and palm-roll initializer help on subject-07 sequences that informed neither the M2C palm-roll result nor the M2E side audit. Subjects 08–09 stay sealed.

## Gate 0: inventory without outcome inspection

1. Inspect subject-07 sequence metadata and frame availability only. Exclude the M2B/M2C set (`143249`, `143358`, `144808`, `145308`, `154458`, `154739`, `155937`, `160054`), the M2D/M2E set (`143531`, `143854`, `144157`, `154023`, `154054`, `154157`, `155144`, `155840`), and any additional sequence used in the M2E visual side audit. Record complete sequence IDs, selected camera views, frame counts, overlap checks, and a manifest hash before reading outcomes.
2. Use the same four camera IDs as M2E. Select a fixed group of complete sequences by a documented metadata-only rule. Do not choose sequences based on detector success, handedness agreement, appearance, or error.
3. The V6.9A prepared selection contains only the first eight subject-07 sequences; the local DexYCB inventory is not currently mounted here. Therefore eligible sequences are **unverified**, not assumed. If none can be established, stop and report that M2F cannot provide an untouched subject-07 confirmation from the available data.

## Frozen inference contract

- Original, unmirrored RGB frames; frozen MediaPipe detector and A0 candidate selection.
- `MANO side = opposite(MediaPipe handedness)` exactly as used in M2E; no per-sequence or per-frame GT-side override. Log raw side and mapped side separately. Wrong-side frames remain in coverage and failure counts.
- Epoch-5 MobileNetV3-Small checkpoint SHA-256 `e6edd4fee273be0d1df56659c819596f8d628637fcd26b5c1f0e013940a946ac`; save all 21 raw coordinates and confidence/visibility outputs, but use the same unweighted coordinate input as M2E. No GT-visibility filtering before fitting.
- Identical image-derived initial state for C0 and treatment except the fixed RGB palm-roll initialization transform. Fixed zero shape, W1 geometric solver, positive camera-Z half-gain, camera calibration, crop transforms, and solver settings. No thresholds, mapping, loss weights, or gain may change after the sequence manifest is frozen.
- DexYCB GT pose, side metadata, and valid-joint masks are evaluation-only. Fixed camera calibration may be used for the declared camera projection. GT pose/side/visibility may not select candidates, sides, crops, or fitting inputs.

## Integrity checks

Record frame ID, source image hash, candidate index, raw and mapped side, crop affine, CNN output, state and score status for every scheduled frame. Verify checkpoint/config hashes and complete frontend output for every selected crop. Check baseline state parity against an independently saved equivalent replay wherever comparable; report the exact extent of frame-level parity (number of streams and frames), rather than extending a one-stream check to all streams. Start C0 and palm-roll from matched pre-intervention seeds and use identical observations thereafter.

## Predeclared readout and decision

Primary comparison: paired pooled absolute MPJPE (C0 minus palm roll) on both-valid GT-scored frames, with a sequence-cluster interval and a per-sequence table. Report the total scheduled frames, selected observations, initialized streams, eligible/scored frames, and all exclusions alongside it. Also report root-relative mean/P95, absolute P95/max, counts above 500 and 1,000 mm, GT reprojection, side-match and side-mismatch strata, missing-observation behavior, and per-stage CPU timing. Report the 95th percentile of individual update times if available; do not substitute the 95th percentile of per-stream medians.

A gain on untouched sequences would confirm the rule only as a subject-07 development result under this fixed protocol. A regression or fragile sequence distribution keeps it experimental. Either way, the roughly 0.52 s geometric fit and current severe-error tail prevent a live CPU tracking claim. Investigate the global placement/orientation failures and replace or radically reduce the per-frame solver before attempting the recorded end-to-end CPU performance gate. Do not use this result to tune the rule and then call the same cohort a confirmation.
