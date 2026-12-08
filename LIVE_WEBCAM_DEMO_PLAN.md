# GSFT live webcam demo: earliest credible path

The project-wide priorities and research gates are in [GSFT_PROJECT_DIRECTION.md](GSFT_PROJECT_DIRECTION.md).

**Planning estimate (2026-12-08):** With uninterrupted access to the target CPU, webcam, frozen frontend checkpoint and licensed MANO assets, a controlled **single-hand visual webcam demo** is plausible in **5–8 focused workdays**. A camera window with 2D landmarks and honest state-age display can likely be assembled in **2–3 days**. These are estimates, not achieved results or guaranteed dates. A smooth, accurate, model-governed GSFT tracker has **no defensible completion date yet** because the frozen geometric fit takes roughly 0.5–0.6 seconds per call and the fast learned updater failed the accuracy comparison.

## What the first demo may claim

The first presentable milestone is a live, frame-matched, single-hand visual prototype on one declared webcam and CPU. It should show the source RGB frame, detector/2D landmarks, an estimated MANO overlay only when valid, and a small status label with source-frame age and whether the pose is fresh, held, or unavailable. The local API should expose frame ID, monotonic capture timestamp, state timestamp, pose age, validity, mapped side, state64, joints and optional mesh reference. Every overlay and packet must identify its source frame.

The demo can use a **fast 2D-driven visual baseline** while the GSFT update remains an experimental, separately labeled path. The current `live_webcam_test.py` supplies useful asynchronous capture and rendering ideas, but uses a contour/Sobel LCF pipeline and a different 21-angle state; its high studio FPS is not a fresh GSFT estimate rate. The saved-state MANO replay proves the decoder interface, not live camera inference. Do not present a 2D-driven baseline or a held 2 Hz GSFT state as a validated GSFT tracker.

## Shortest build sequence

| Time estimate | Deliverable | Exit check |
| --- | --- | --- |
| Days 1–2 | Timestamped webcam capture, MediaPipe candidate stream, frozen A0 single-target selection, frame IDs, no-hand status and 2D overlay | Source frame and overlay are matched; capture, detector and display times are logged; no stale pose is labeled fresh. |
| Days 3–4 | Frozen MobileNetV3 crop path, explicit unmirrored handedness mapping, camera intrinsics estimate/calibration, fixed-shape MANO decoder packet, visual fallback when depth/initialization is invalid | One recorded clip and one live session show coherent handedness and overlays; every packet carries source-frame ID, validity and age. |
| Days 5–8 | Controlled single-hand demo, local read-only state/mesh API, latest-frame queue, overlay validity/fade behavior, latency log and failure clips | Demonstration runs hands-off for several minutes; fresh estimate rate and P95 camera-to-display age are measured on the target CPU, including capture, detection, CNN, update/visual fallback, MANO and drawing. |

These steps prioritize a visible, honest prototype. Generic-webcam camera-space depth is not solved by DexYCB calibration; either calibrate the webcam/hand scale for the declared demo setup or label depth as approximate. Limit the first presentation to one hand, modest motion, and controlled lighting. Record failures as well as successful clips.

## Why the full pipeline needs a separate gate

M2F's camera-only subject-07 palm-roll baseline reached 273.41 mm absolute MPJPE on paired frames, with 718.56 mm P95 and 1,012.13 mm maximum. M2G locates the worst stream's +761.49 mm signed Z error in its first initialized state. The unchanged fit took 578 ms median across eight targeted CPU calls, and Jacobian construction accounted for about 94% of sampled stage time. The previous learned updater was fast (0.92 ms median) but much less accurate than the GT-seeded C0 comparison. The corrected M2G decoder now reproduces M2F metrics on 486/486 saved-state rows; this fixes evaluation semantics, not tracking.

At the current fit speed, the model path supplies roughly two fresh updates per second before detector/CNN, decoding and display. An asynchronous render loop can display more frames but cannot make those estimates current. Therefore the 5–8-day demo is a **visual prototype**, and the complete fast GSFT path remains a research milestone.

Before claiming a smooth GSFT tracker, a new or optimized updater must meet a measured CPU budget on the target machine and preserve accuracy under the same camera-only, no-GT initialization protocol. The project roadmap's engineering target is at least 20 fresh estimates/s with P95 capture-to-display age under 100 ms; this is not currently met. Keep subjects 08–09 sealed until the full configuration and evaluation are frozen.

## Immediate choice

Build the visible webcam shell and packet/API contract now. In parallel, investigate RGB depth initialization and the Jacobian bottleneck using development data. Route a fast, clearly labeled 2D-driven visual output through the shell first; replace it with a validated GSFT updater when it passes both accuracy and latency gates. Do not spend the first week retraining on the full DexYCB corpus or claiming that the studio render FPS measures inference performance.
