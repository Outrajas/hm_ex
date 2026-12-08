# GSFT: CPU hand tracking to live MANO rendering

For the current execution order and the distinction between the first visual webcam demo and the validated GSFT tracker, use [GSFT_PROJECT_DIRECTION.md](GSFT_PROJECT_DIRECTION.md).

## Final goal

From an ordinary RGB camera, detect and reacquire a hand, estimate a temporally stable camera-space 3D MANO state, render its mesh over the current video, and publish the state/mesh through a small local API. Run the whole pipeline on CPU at a useful live rate. Accuracy and speed must be measured together on the same hardware, frames, masks, initialization, and latency definition.

```text
camera frame + timestamp
  -> hand detection / reacquisition
  -> crop + image normalization
  -> 2D landmarks + confidence (frozen CNN initially)
  -> recursive GSFT update (T3, R6, MANO pose45, shape10)
  -> canonical MANO joints + 778-vertex mesh
  -> frame-matched overlay + local state/mesh API
  -> timestamped display and benchmark log
```

Use one canonical GSFT state. The current `main.py` studio consumes a different 21-angle `HandState`, and its FK-fitted surface is not the same as direct MANO pose decoding. Keep the studio as a display reference while building and checking a native GSFT-to-MANO render path. Never silently convert pose45 to 21 angles.

**Pose representation contract:** the verified replay feeds the 45 pose entries to `manopth.ManoLayer(use_pca=True,ncomps=45,flat_hand_mean=False,root_rot_mode='rot6d')`. The installed MANO layer multiplies those 45 inputs by its PCA components to obtain local axis angles, so the inputs are **PCA coefficients**, even with all 45 components retained. The older `00_spec/gsft_state.py` docstring calls the inputs local axis-angle values; correct that description before training or connecting a new updater. Do not reinterpret stored weights or states.

## What is established now

| Component | Evidence | Remaining gap |
| --- | --- | --- |
| Studio and MANO display | `hm_ex/main.py` runs synthetic/manual state and renders a surface | Its FPS omits live perception and model inference |
| Webcam prototype | `hm_ex/live_webcam_test.py` decouples camera worker and render loop | Old LCF/contour estimates; default fast view is an analytical glove; no accuracy evidence |
| Frozen 2D CNN | V7.0A uses a MobileNetV3-Small heatmap/visibility frontend; about 14.72 ms per crop in the V7.4 CPU pilot | Detector, capture and I/O excluded; crop selection fails on some frames |
| C0 geometric update | 143.05 mm absolute MPJPE on eight subject-07 confirmation sequences | About 0.56–0.60 s/update on CPU; GT-seeded, fixed-shape |
| V7.4 learned update | 0.92 ms median / 1.45 ms P95 update time | 245.70 mm absolute MPJPE; loses to C0 on all eight development sequences |
| V7.4B diagnosis | Recursive translation and root rotation diverge; one-step GT-prior state stays close | Need controlled prior perturbations before retraining |
| M1 saved-state replay (2026-12-01) | 67 C0 half-gain frames from one subject-07 right-hand stream decoded with the V7.1 `manopth.ManoLayer`; seed frames 7–9 have zero state, vertex and decoded-joint differences | Diagnostic saved-state replay only; no live inference, no post-seed parity against an independent scoring output, nominal 30 FPS, no confidence |
| Existing recorded webcam session | 2,054 timestamped frames across guided segments with MediaPipe observations and source AVIs | Observation only; no camera-space MANO state or autonomous GSFT initialization; original capture cadence about 10.4 observations/s |
| M2 lifecycle replay (2026-12-01) | Frozen A0/A1/A2 selected identical indices on all 2,054 natural frames; A0 retained as single-target reference | No natural internal long gaps, verified physical identity, two-track output, or metric 3D; synthetic dropout only checks policy behavior |
| M2B no-GT-seed CPU pilot (2026-12-02) | Corrected 1,805-scored-frame result: C0 half-gain 390.42 mm absolute MPJPE versus C0 463.17, H0 565.19; all eight sequence means improve with half-gain | Original aggregate invalid due CSV misalignment; 31/32 streams initialize, 549 ms median fit, 1,190.51 mm max error; no dependable tracker |
| M2C initialization audit and side-explicit rerun (2026-12-03) | Oracle root-rotation substitution shows sustained benefit; corrected palm-roll replay improves 390.42 → 318.07 mm absolute MPJPE on 1,805 frames, all eight sequence means better; baseline state parity passes all 31 streams | Root-relative mean improves in only five of eight sequences, maximum rises to 1,208.35 mm, solver median 487.85 ms, and root-rotation scoring differs from M2B despite state parity. No independent confirmation. |
| M2D separate-sequence cached-input replay (2026-12-05) | 30/32 streams initialize; exact repeated seed-fit parity; pooled absolute MPJPE 387.19 → 307.93 mm on 1,751 paired GT-valid frames; all eight sequence means improve | Strict confirmation failed: no fresh CNN inference, GT-visibility-filtered cached coordinates, 41 selected frames without predictions, detector/DexYCB side mismatch in 28/30 streams, and 513 ms median solver fit. |
| M2E repaired-frontend replay (2026-12-06) | Fresh frozen detector and MobileNetV3-Small inference on 2,352 scheduled frames; all 1,503 A0 selections have raw 21-point CNN output. On 1,762 paired scored frames, palm roll changes absolute MPJPE 450.15 → 392.21 mm and root-relative 89.95 → 68.13 mm; all eight sequence means improve on both | Opposite-side mapping was chosen after inspecting this same cohort, so the result is exploratory. Only 30/32 streams initialize, 600 treatment frames exceed 500 mm, and solver fit is 519.60 ms median across stream medians. |
| M2F frozen separate-sequence confirmation (2026-12-07) | Metadata-only manifest selected eight unused subject-07 sequences; rule and side mapping were frozen before the paired replay. Reported absolute MPJPE 376.81 → 273.41 mm and root-relative 77.96 → 52.14 mm on 1,766 paired frames; both means improve on all eight sequences | Development-subject confirmation only. 30/32 streams initialize, treatment P95 remains 718.56 mm, maximum 1,012.13 mm, and per-update CPU geometric fit is 489.54 ms median / 757.97 ms P95. |

The earlier ~23 mm result was on training examples, not an autonomous or held-out tracker. Subjects 08–09 are sealed until a full configuration is frozen.

## Comparison target

Compare against **MediaPipe Hand Landmarker as a complete hand-detection and landmark pipeline**. The existing V7.0A GSFT frontend already uses **MobileNetV3-Small**; MobileNet is a CPU-oriented backbone family, not a single current best 3D MANO tracker. Compare 2D keypoints, hand detection/reacquisition, throughput and latency directly. Compare 3D errors only where output coordinates and alignment are genuinely equivalent. MediaPipe world landmarks alone do not establish camera-space root translation or MANO-mesh accuracy.

## Milestones, in dependency order

### M0 — Lock the experiment contract

- Specify input resolution, camera calibration, joint order, handedness, units, valid-joint mask, visibility, MANO version, shape protocol, and CPU hardware/thread count.
- Resolve the `pose45` documentation mismatch and pin the decoder flags in every checkpoint and packet schema.
- Report absolute and root-relative MPJPE (mean/P95/max), 2D pixel error, detection recall, recovery time, failure duration, jitter at rest, and drift during gaps.
- Log capture, detection, crop, landmark, updater, MANO, drawing, and display timestamps. Report fresh estimate rate separately from display FPS and camera-to-display age.
- Freeze a recorded-video development set and a simple hands-off demo script; keep subjects 08–09 sealed.

**Exit:** one repeatable command produces metrics and synchronized video for C0, learned updater, and MediaPipe on identical eligible frames.

### M1 — Build the GSFT render and replay bridge

**Status: diagnostic replay complete on one stream.** The V7.3C C0 half-gain runner produced video, geometry and `gsft.mano.frame.v1` packets for frames 7–73. Exact seed parity passed on frames 7–9. The saved packet's timestamp is nominal and confidence is null. Retain a small post-seed comparison against the V7.1 scoring output as an extra integrity check when those arrays are available.

- Decode saved 64D GSFT states with the exact MANO parameters used for scoring.
- Render saved states over their corresponding RGB frames, preserving camera intrinsics and timestamps.
- Compare rendered 21 joints with the scored joints numerically; verify axes, chirality, mm/m, and overlay alignment using known GT states.
- Expose a versioned packet: frame ID/time, state64, joints21, mesh vertices/faces or mesh reference, confidence, and validity.

**Exit:** a frame-accurate replay video and a numerical parity check; no inference is needed for this step.

### M2 — Fix observation and initialization

**Available input:** `datasets/webcam_observations/session_20261118_155330` has 2,054 saved camera frames, true monotonic observation timestamps and a separate two-hand MediaPipe rerun. Its measured MediaPipe inference was 36.95 ms median / 88.87 ms P95 and original observation cadence about 10.4/s on the recorded CPU. These are the correct initial recorded-video inputs; the saved-state replay's nominal 30 FPS is not a latency benchmark.

**Input bridge completed:** `webcam_observation_packets.py` converted all 2,054 frames across 15 saved segments to `gsft.rgb.observation.v1` packets in `outputs/webcam_m2_observation_packets.jsonl`. Each packet carries a source AVI/frame index, recorded monotonic timestamp, image size, and 0–2 image-space candidates. Distribution: 8 frames with no candidate, 1,728 with one, 318 with two. Guided expected-side labels and MediaPipe hand-local world landmarks are excluded from the runtime input packet. This is ready for initialization and association experiments; it does not estimate MANO state.

**Lifecycle replay completed:** the frozen A0, A1 and A2 policies made identical selections on all 2,054 natural frames. The expected side label was available in 1,746/1,747 single-hand prompt frames, but the prompt is only an offline proxy for physical identity. There were no natural internal detection gaps. A0 recovered immediately after artificial 10/52-frame gaps, A2 required one confirmation frame, and A1 stayed LOST; these trials preserved the original returning candidates and do not validate real-world reacquisition. Retain A0 for the next single-target test. See `M2B_RGB_MANO_INITIALIZATION_PROTOCOL.md` for the next bounded 3D experiment.

**M2B pilot completed, gate failed:** on 1,805 scored frames per condition, the corrected no-GT-seed C0 half-gain mean absolute MPJPE is 390.42 mm, P95 846.29 mm, max 1,190.51 mm. Pooled-frame reduction versus C0 is 72.75 mm; equal-sequence-weighted reduction is 73.88 mm. A0/CNN observation availability is 1,810/2,336 frames and one stream never initializes. The original aggregate report is invalid because per-frame CSV fields were misaligned; use `outputs/M2B_CORRECTED_REPORT.md` and the corrected Drive CSV. Exploratory first scored rollout-age 0–4 frames show about 152° mean root rotation error even with half-gain. Investigate initial root orientation and metric depth before promoting this path. The geometric solver remains about 549 ms/update.

**M2C audit and side-explicit rerun completed:** a GT root-rotation substitution shows large sustained downstream benefit. The initial M2C run had five side-mismatched streams whose baseline did not reproduce M2B. The corrected side-explicit rerun now reproduces saved M2B states exactly on all 31 streams and improves pooled mean absolute MPJPE 390.42 → 318.07 mm with RGB-derived palm roll. All eight sequence means improve, but root-relative means improve in only five, maximum error rises to 1,208.35 mm, and solver latency remains 487.85 ms median. The new root-rotation *metric* differs from M2B on all scored rows despite exact state/MPJPE parity; see `outputs/M2C_SIDE_EXPLICIT_REVIEW.md`. The former mismatch audit is preserved in `outputs/M2C_BASELINE_PARITY_AUDIT.md` as historical provenance. No independent confirmation or autonomous two-hand/side result is established.

**Side-stratified check:** among 1,508 frames in streams where the selected side matches DexYCB metadata, palm roll changes mean absolute MPJPE 349.61 → 272.45 mm and root-relative mean 67.45 → 52.27 mm. In 297 frames across five side-mismatched streams, absolute mean changes 597.61 → 549.70 mm but root-relative mean worsens 85.04 → 102.14 mm. The side label is an offline evaluation comparison, not a verified physical-identity trace. Freeze the rule and follow `M2D_PALM_ROLL_CONFIRMATION_PROTOCOL.md` for the separate-sequence test.

**M2D diagnostic completed; strict confirmation failed:** the separate-sequence cached-input replay improves pooled absolute MPJPE 387.19 → 307.93 mm, P95 801.61 → 658.84 mm, and all eight sequence means. Its 75.93 mm sequence-average gain differs from the 79.26 mm pooled-frame gain (20.5%). The B4 export lacks exact raw A0 crop landmarks/affines, so fresh frozen-CNN inference was not run; saved coordinates were filtered by GT visibility. Detector side disagreed with DexYCB metadata in 28/30 initialized streams; two streams did not initialize. Of 2,352 scheduled frames, only 1,751 were paired and GT-valid for 3D scoring. Maximum error is still about 1.03 m and solver median about 513 ms. Treat the gain as conditional diagnostic evidence. Follow `M2E_OBSERVATION_FRONTEND_REPAIR_PROTOCOL.md` before attempting confirmation again.

**M2E frontend repair completed; its separate-sequence check follows in M2F:** fresh frozen detector/A0 inference reproduced the cached detector on all 2,352 frames, and the frozen epoch-5 CNN reproduced shared saved predictions to numerical precision while filling 41 missing selected-frame outputs. All 21 raw CNN coordinates entered fitting without GT visibility filtering. A0 selected 1,503 frames (63.9%); 30/32 streams initialized and 1,762 paired GT-valid frames were scored. Palm roll improved pooled mean absolute MPJPE 450.15 → 392.21 mm, root-relative 89.95 → 68.13 mm, and both sequence means on 8/8 sequences. Treatment P95 is 830.25 mm, maximum 1,138.16 mm, with 600 frames above 500 mm. The `opposite(MediaPipe handedness)` MANO-side mapping matched DexYCB metadata on 1,308/1,503 selected frames, but it was selected after visual inspection of this cohort and remains unvalidated elsewhere. Full frame parity was checked on one designated stream, not all streams. Geometric fit remains 519.60 ms median across stream medians. Do not compare M2E's level directly with M2D because both side mapping and observation inputs changed.

**M2F frozen rule confirmed across subject-07 sequences:** the pre-outcome metadata manifest selected eight unused sequences across the same four cameras, with no overlap with the two previous cohorts or M2E side audit. The local manifest SHA-256 matches the value pinned in the runner. Fresh detector/CNN inference covered 2,352 scheduled frames, with 1,607 selected-candidate/CNN frames; 30/32 streams initialized and 1,766 paired GT-valid frames were scored. The frozen C0 → palm-roll change was 376.81 → 273.41 mm absolute MPJPE and 77.96 → 52.14 mm root-relative MPJPE. All eight sequence means improved on both; the reported sequence-cluster interval for the pooled absolute gain was 72.12–139.78 mm. A separate read-only check recomputed the means and exceedance counts from the Drive CSV but did not recompute that interval. The treatment still had P95 718.56 mm, maximum 1,012.13 mm, and 315 frames above 500 mm. Per-call CPU fit latency was 489.54 ms median / 757.97 ms P95; the P95 of per-stream medians was 497.97 ms. Retain palm roll as the current **development solver baseline**, not a live or unseen-subject tracker. See `GSFT_M2F_FROZEN_CONFIRMATION_RESULT.md`.

**M2F tail audit:** 263/315 treatment frames above 500 mm had observations, so gaps do not explain most of this tail. All five >1,000 mm frames came from `20200928_143606 / 932122060857`; its first scored state was already 790 mm wrong with a reported +761 mm signed Z residual. Observed updates at offsets 13–23 left a roughly +810 mm Z residual and about 995 mm mean absolute error. Other high-error streams had many gaps. Follow `M2G_DEPTH_AND_FIT_PROFILE_PROTOCOL.md` to inspect saved states, frame-matched MANO overlays, and unchanged fit-call internals before a new update or optimization.

- Integrate an image-based hand locator that can initialize and reacquire without GT seeds. Keep it swappable: existing A0 first, then MediaPipe or a compact detector as comparison.
- Use latest-frame queues with bounded age, explicit no-hand state, and a crop policy that does not perpetuate a wrong prior indefinitely.
- Audit missed frames, false positives, left/right errors, occlusion, and the 52-frame gap type seen in V7.3C.

**Exit:** recorded video starts from camera only and recovers after hand exit/reentry; detection and tracking failures are counted.

### M3 — Make the update both accurate and fast

- Run the V7.4B prior-state perturbation diagnostic, changing translation, root rotation, and articulation separately with the same observations.
- Train/update only after the amplification mechanism is identified. Use recursive rollouts from the model's own states, with observation gaps and crop errors represented during training.
- Start with a small, frozen pilot subset. Compare the candidate with the fast V7.4 updater, C0 half-gain, hold-last, and a MobileNetV3-size direct baseline under the same protocol.
- Consider a bounded hybrid only if measured: fast learned updates on normal frames, with a separately budgeted correction/recovery path. No per-frame 0.6 s solver in the live path.

**Exit:** candidate is near C0's accuracy on the matched development protocol, improves failure tails, and fits the CPU update budget. A fast but less accurate model is retained as an ablation, not promoted.

### M4 — Recorded end-to-end CPU demo

- Run camera-like recorded frames through detection, crop, CNN, updater, MANO and overlay; no GT seed or GT crop.
- Benchmark on the actual target CPU with warmup, fixed threads and batch size 1. Include capture/decode and drawing.
- Initial demonstration target: **at least 20 fresh estimates/s**, **P95 capture-to-display age under 100 ms**, bounded queue growth, and visibly stable overlay on a declared demo set. These are engineering targets, not achieved measurements.
- Publish both successful and failure clips, and the per-stage timing and error distributions.

**Exit:** reproducible recorded-video demo meeting the declared latency target without hiding dropped or stale estimates.

### M5 — Live camera and local API

- Replace replay source with the camera using the same packets and timing code.
- Keep capture/perception/display asynchronous but pair each pose with its source frame; show state age and validity in the UI.
- Provide a local API with latest state, timestamp, validity, joints and optional mesh; clients must be able to tell when a pose is stale.
- Measure real end-to-end latency, fresh estimate rate, sustained CPU use, recovery, and session stability on several short sessions.

**Exit:** hands-off CPU demo with logged, repeatable measurements, not just a smooth display loop.

### M6 — Freeze, test, then scale

- Freeze checkpoint, cropper, initializer, update rule, thresholds, runtime settings and evaluation script.
- Evaluate subjects 08–09 once under the sealed protocol; report accuracy, coverage and failures, including all misses.
- Use the full DexYCB corpus only after the small pilot demonstrates that the architecture and training procedure solve the identified failure. Then train larger and compare the frozen successor on an untouched split.

## Iteration rule

Each cycle changes one hypothesis, states the expected gain, uses the same CPU and matched data, and archives checkpoint, code hash, metrics, latency log and rendered clips. Advance only when both the accuracy and runtime gates pass. Keep failed candidates for analysis without replacing the last working baseline.

## Immediate work queue

1. Completed: reuse the M1 packet schema and exact MANO decoder for saved-state MANO replay.
2. M2G saved-state audit, fit profile, and decoder-side recheck are complete. The original parity mismatch was a decoder bug: saved M2F states use one side fixed at initialization, while the M2G check changed side per frame and defaulted blank labels to right. Re-decoding with archived `side_id` matches M2F on all 486 rows to floating-point precision; no state or solver rerun was needed. The initial worst-stream state already has +761.49 mm signed-Z error; the unchanged fit has 578 ms median CPU latency, with Jacobian construction dominating. See `GSFT_M2G_FINAL_REPORT.md` and the linked Drive recheck artifacts. Keep GT side metadata out of inference and subjects 08–09 sealed.
3. Follow `LIVE_WEBCAM_DEMO_PLAN.md`: first build the frame-matched live capture/2D visual shell and state-age API, then integrate an honestly labeled MANO visual baseline. Instrument source-frame IDs and real monotonic timestamps using `pipeline_metrics.py`; measure fresh pose rate and age, not studio FPS or nominal AVI FPS.
4. Run the controlled V7.4B prior perturbation study before another training run.

## Sources

- Local: `hm_ex/main.py`, `live_webcam_test.py`, `00_spec/gsft_state.py`, `02_state/mano_surface.py`, `PHASE7_WEBCAM_FAILURES.md`.
- V7.3C, V7.4 and V7.4B reports supplied in this conversation.
- MediaPipe Hand Landmarker official documentation: https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker
- MobileNetV3 paper: https://arxiv.org/abs/1905.02244
- DexYCB paper: https://arxiv.org/abs/2104.04631
