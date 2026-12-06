# M2E: repair the observation frontend before palm-roll confirmation

## Why M2D did not confirm the rule

M2D's paired cached-input replay improved pooled absolute MPJPE 387.19 → 307.93 mm on 1,751 scored frames, but it reused CNN coordinates filtered by GT visibility, did not run fresh CNN inference, and had detector-side disagreement with DexYCB metadata in 28/30 initialized streams. Two streams never initialized. These findings block a deployable observation-pipeline claim; they do not erase the conditional paired gain.

The pooled-frame gain is **79.26 mm (20.5%)**. The report's **75.93 mm** is the equally weighted mean of eight sequence-level gains. Do not describe 75.93/387.19 as a pooled percentage.

## Stage 1 — side semantics audit (small, read-only)

1. Select a fixed handful of raw RGB frames spanning detector-reported Left/Right, both DexYCB sides, and at least two camera views. Include the two matching streams and several mismatching streams.
2. Trace every horizontal flip and coordinate transform from original RGB to MediaPipe inference, A0 selection, CNN crop, MANO side choice, and scoring. Record the raw detector label, image orientation, DexYCB side metadata, and visual hand side for each selected example.
3. Determine whether the 28/30 discrepancy is a systematic convention error, a hand-selection error, or an annotation/metadata interpretation issue. A global label flip is allowed only if the transform chain and image evidence support it; freeze the rule before outcome scoring.
4. Keep detector-side and GT-side columns distinct. GT side may be used for evaluation and debugging, never to select the inference-side MANO asset in the confirmation run.

**Gate:** a documented side convention and a deterministic, testable mapping from detector output to MANO side on raw frames. If side remains ambiguous, report abstention rather than silently choosing GT side.

## Stage 2 — raw frontend export and fresh inference

1. Reconstruct A0-selected crops from original RGB by rerunning the frozen detector/A0 path, or export exact raw selected landmarks, boxes and affine transforms from the original frozen detector pass if available. Record frame IDs, source image hashes, crop transforms, candidate indices and side labels.
2. Run the frozen V7.0A MobileNetV3-Small CNN on every selected crop. Save **all 21 raw landmark outputs and visibility/confidence outputs** before any GT visibility filtering. Missing or invalid predictions must be explicit.
3. Verify crop and CNN parity on a small reference subset against the frozen checkpoint and stored predictions where a fair comparison is possible. GT visibility may be applied only inside scoring masks; it must not control inference inputs.
4. Count detector misses, candidate misses, missing CNN outputs and low-confidence joints separately. The previous 41 selected frames without saved predictions must be accounted for.

**Gate:** a versioned, complete observation packet per selected frame, containing only runtime-available values, with a logged source frame and crop affine. No oracle visibility fields enter the replay.

## Stage 3 — exact paired rerun

Run the frozen no-roll C0 and palm-roll arms from the same image-derived pre-intervention state, same A0/CNN observations, same side rule, same shape/depth rule, and same positive-Z half-gain update. Require frame-level gain-one/baseline state parity before interpreting the treatment. Use all eight separate subject-07 development sequences, preserve scheduled-frame coverage and report side-matched/mismatched strata. No tuning of palm roll, detector thresholds, crop rules or update settings on these results. Subjects 08–09 remain sealed.

Primary paired readout: pooled absolute MPJPE on both-valid scored frames **with the full scheduled-frame and coverage denominators alongside it**, plus eight-sequence cluster interval and per-sequence changes. Also report root-relative mean/P95, absolute P95/max, failures above 500/1,000 mm, missing-observation behavior and CPU per-stage timing. This is still a development confirmation of the rule, not a live CPU tracker, because the geometric solver takes about 0.5 seconds/update.
