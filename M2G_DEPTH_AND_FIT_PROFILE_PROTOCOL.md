# M2G: saved-state depth audit and frozen-fit CPU profile

## Purpose and boundary

M2F confirmed the frozen palm-roll rule across eight new subject-07 sequences, but its treatment still has 315/1,766 paired frames above 500 mm and a 489.54 ms median fit call. A read-only tail audit found that 263/315 high-error frames had selected observations. All five >1,000 mm frames belong to `20200928_143606 / 932122060857`; its first scored state already has about +761 mm signed Z error. M2G asks **where that error begins and why observations fail to remove it**, and **where frozen fit-call time is spent**. This is diagnosis and profiling, not a new model or hyperparameter sweep.

Use the saved M2F states, per-frame CSV, selected-candidate and CNN packets, original RGB frames, calibration, and frozen code/configuration. Do not run new detector/CNN inference or retrain. Subjects 08–09 remain sealed. Preserve the M2F metrics and selection as the frozen reference.

## Part A — reconstruct the worst stream

1. Verify source-frame IDs, initialization frame, side mapping, crop affine, camera intrinsics, fixed zero shape, and state units. State/GT translations must be compared in the same camera frame and units. Record all transforms and any image mirroring explicitly.
2. For `20200928_143606 / 932122060857`, inspect initialization, first scored frame, offsets 10–11, 13–23, and the peak at offset 17. Use the saved C0 and palm-roll states and the existing M2F observation packets. Include the source image, selected 2D points, GT projected joints, estimated projected joints, and projected MANO mesh in a frame-matched contact sheet or short video. Label source frame and rollout offset separately.
3. Decode with M2F's **mapped MANO side and zero shape coefficients**. The earlier M1 replay helper used sequence calibration shape; do not silently apply that shape to M2F states. Check decoded-joint parity against M2F scoring joints before interpreting the overlay.
4. At initialization and each inspected frame, tabulate signed estimated-minus-GT translation X/Y/Z, translation norm, SO(3) geodesic root-rotation error, normalized pose-PCA error, absolute and root-relative MPJPE, GT reprojection, observation reprojection, observation status, and the signed state update. Separate prior, post-update, and GT values where saved. State which GT validity and joint masks were used.
5. Determine whether the first scored +Z residual arose from the image-derived depth seed, a side/coordinate transform, the first fit call, or an earlier recursive update. Use saved states to identify the earliest point at which the error appears. If required pre-state data are absent, mark the origin unresolved rather than infer it from later frames.
6. Contrast the severe-depth stream with the two gap-heavy >500 mm streams. Count high-error frames with and without observations and show the same small set of state/overlay diagnostics around their gaps. The result should distinguish initial placement error, ineffective observed updates, and stale-state growth without assuming a single cause.

**Deliverable:** a compact frame/stream manifest, decoded-joint parity table, frame-matched visual diagnostic, chronological state-error table, and a short conclusion listing supported and unresolved causes. No treatment is chosen from these frames.

## Part B — profile the unchanged geometric fit

1. Before timing, freeze a small list of saved M2F fit inputs covering ordinary low-error frames, the severe-depth stream, and observation-gap recovery frames. Record their sequence, camera, frame and input packet hashes. Use the same CPU, PyTorch thread count, MANO assets, W1 solver settings and positive-Z half-gain wrapper as M2F.
2. Warm up the code, then time individual calls with a monotonic clock. Distinguish initializer calls, recursive calls, and repeated/duplicate calls. Report count, median, P95 and maximum over **individual fit calls**; separately report per-stream median summaries. Do not label the latter as per-call P95.
3. Instrument internal stages without changing the numerical algorithm: MANO decoding/forward pass, projection and residual construction, Jacobian or gradient evaluation, linear solve/optimizer step, and any repeated iterations or line search. Include setup/dispatch and unassigned time so stage totals reconcile with whole-call timing. Report iteration count and any early exit or failed fit.
4. Check output parity against the frozen uninstrumented call on the exact same inputs, comparing state vector and decoded joints. Predeclare numerical tolerances appropriate to the stored precision, record all violations, and withhold speed conclusions if instrumentation changes outputs or iteration behavior.
5. Profile only; do not change solver iterations, precision, thresholds, thread count or model architecture in this run. Candidate accelerations can be proposed afterward with predicted benefit and an accuracy/parity gate.

**Deliverable:** input manifest and hashes, fit-call timing CSV, internal-stage timing breakdown, output-parity table and a ranked list of measured bottlenecks. End-to-end camera-to-display latency remains a separate future measurement.

## Decision rule

Advance to a single targeted fix only when the saved-state evidence identifies a specific failure mechanism or the profile identifies a dominant stage. Any fix must be compared with the unchanged M2F baseline on the same frames and then on a separate development cohort, including absolute/root-relative MPJPE, P95/max, observation coverage, and per-call CPU latency. Keep the positive-Z half-gain and palm-roll development baseline intact until a successor passes both accuracy and speed gates.
