# GSFT project direction: shortest path to a credible live demo

**Decision date:** 2026-12-08. **Primary objective:** show a responsive, frame-matched single-hand webcam demo soon, then improve it into an accurate, CPU-only RGB-to-MANO tracker. Keep the research comparison honest: measure fresh estimates and camera-to-display age on the target CPU; keep visual baselines distinct from GSFT model output.

## Current position

- The rendering studio and webcam prototype demonstrate responsive display, but use a legacy 21-angle state and contour/Sobel LCF controls. They do not run the frozen GSFT MobileNetV3-Small → 64D MANO update path.
- A saved 64D GSFT state has been decoded and rendered through the exact MANO configuration. That bridge is suitable for a live packet/renderer adapter.
- The frozen camera-only subject-07 development baseline is palm-roll initialization plus C0 positive-Z half-gain: **273.41 mm mean absolute MPJPE** on 1,766 paired M2F frames, **718.56 mm P95** and **1,012.13 mm maximum**. The rule transferred to eight separately selected subject-07 sequences. It has not been tested on sealed subjects 08–09.
- M2G found **+761.49 mm signed Z error at the first initialized state** of the worst stream. The frozen geometric fit took **578 ms median** on eight targeted CPU calls; Jacobian construction used about **94%** of sampled stage time. The decoder-side recheck passed on **486/486** saved-state rows and changed no tracking outputs.
- The previously trained fast updater ran in **0.92 ms median**, but lost badly to the geometric baseline in recursive accuracy. It is a speed reference and negative accuracy baseline, not the live replacement.

These results make two research blockers explicit: **RGB metric-depth/root initialization** and **a fast update that retains geometric accuracy**. The first visual demo can proceed while those are investigated.

## Two deliverables, with different claims

| Deliverable | Earliest planning estimate | What it shows | Acceptance gate |
| --- | --- | --- | --- |
| A. Controlled single-hand webcam prototype | **5–8 focused workdays**, assuming camera, CPU, checkpoint and MANO assets are available | Live RGB, A0/MediaPipe detection, fresh 2D landmarks, optional clearly labeled 2D-driven MANO visual, frame age, validity and local read-only packet API | At least a 3-minute hands-off session on the target CPU; source-frame pairing verified; no stale pose marked fresh; report fresh 2D estimate rate, P95 age, misses and failure clips. A practical first target is ≥10 fresh 2D estimates/s and P95 displayed estimate age <200 ms in the declared controlled scene; these are targets, not current measurements. |
| B. Model-governed GSFT live tracker | **No credible date yet**; schedule after a fast accurate candidate exists | Camera-only RGB → detector/A0 → frozen or successor CNN → autonomous 64D MANO state → mesh/API, without per-frame half-second fitting | On matched development data, beat or match the frozen M2F accuracy and coverage while materially reducing tails; on the target CPU achieve ≥20 fresh estimates/s and P95 camera-to-display age <100 ms, including capture, detector, CNN, update, MANO and display. Then freeze and evaluate subjects 08–09 once. |

Deliverable A is a presentable visual and integration prototype, not a metric-3D accuracy claim. Its `PosePacket` must identify its producer (for example `mediapipe_2d_visual` or `gsft_experimental`), source frame ID, capture and estimate timestamps, validity, age and mapped side. If it has no valid 64D GSFT estimate, `state64` and metric-camera-space fields stay null. This avoids making a 2D-driven visual look like validated GSFT output.

## Critical path

```mermaid
flowchart LR
    A[Timestamped webcam + A0/MediaPipe] --> B[Frame-matched 2D overlay + packet API]
    B --> C[Controlled visual demo]
    A --> D[Frozen CNN + camera-only MANO initialization]
    D --> E[Depth seed diagnosis and repair]
    D --> F[Fast updater candidate]
    E --> G[Matched recursive accuracy + tail gate]
    F --> G
    G --> H[Recorded end-to-end CPU latency gate]
    H --> I[Live GSFT model demo]
    I --> J[Freeze and evaluate sealed subjects]
```

### Workstream 1 — make the visual shell immediately

Use one capture thread with a latest-frame queue and monotonic timestamps. Keep detector/A0 and optional CNN work off the display thread. The renderer displays the source frame paired to its observation or state; when a state is old, it labels age and fades or removes the overlay. Package the same data for the local API. Start with a recorded webcam clip to verify frame IDs, then use the physical camera. Reuse the verified MANO decoder and packet schema where the state is actually a valid GSFT state. Do not convert legacy `HandState` 21-angle values into MANO pose45 without an explicit tested representation adapter.

**First implementation slice:** live frame capture, MediaPipe/A0, 2D overlay, status and timing CSV. **Second slice:** optional MANO visual, producer/status labels and read-only `/state` packet. **Third slice:** three-minute controlled session, success and failure clips, measured fresh-rate and age distribution. [The detailed demo checklist](LIVE_WEBCAM_DEMO_PLAN.md) gives the day-by-day order.

### Workstream 2 — solve the accuracy bottleneck on small data

Trace the initial depth seed in M2F's worst stream and a few ordinary streams. Verify camera intrinsics, image mirroring, hand scale, initial side, 2D crop transform, GT coordinate frame and units. Separate errors introduced at initialization from the first solver update. Test one proposed RGB depth/root-orientation initializer at a time on fit sequences, then on an untouched subject-07 development sequence group; preserve the frozen M2F baseline and include missed initializations and >500/>1,000 mm tails. The existing subject-07 cohorts have been used in rule selection or confirmation, so reuse should be labeled development analysis. No GT pose, visibility or side metadata enters inference.

Generic webcam monocular metric depth needs a declared camera/hand-scale assumption or calibration. For Deliverable A, label depth approximate. For Deliverable B, declare the calibration and supervision protocol before scoring.

### Workstream 3 — replace the half-second live update

Run a short, fixed-input optimization spike on the Jacobian-dominated W1 fit: benchmark identical saved inputs, include warmup/thread count, and require state/joint parity and unchanged error metrics. Stop if the projected per-frame fit remains far above the update budget; do not spend weeks chasing a small percentage speedup. In parallel, use the V7.4B prior-perturbation diagnosis to design a small fast updater trained with its own recursive states, noisy/missing observations and realistic initialization. Compare it with M2F C0, hold-last and the failed V7.4 updater on identical development frames and CPU settings. The 0.92 ms updater shows speed is possible; it does not establish usable accuracy.

A background slow fit may be used as an offline teacher or a separately measured correction experiment. It cannot be counted as a fresh live pose if its result arrives after newer camera frames.

## Decisions that save time

1. **Do not begin full-corpus DexYCB training now.** The current failure is already visible on small development sets: one initialized state is more than 0.7 m wrong in Z, and the live solver is too slow. Scale training only after a small pilot solves both the targeted failure and recursive accuracy gate.
2. **Do not optimize the renderer first.** The studio's high display FPS is separate from fresh estimate throughput. Instrument capture, detector, crop, CNN, updater, MANO decode, draw and display before deciding where end-to-end time goes.
3. **Keep one canonical state and explicit producer labels.** Preserve the GSFT 64D PCA representation; keep legacy studio and 2D visual outputs behind adapters with validity fields. The M2G side bug shows why archived state-side semantics must be fixed at initialization and carried with every packet.
4. **Use one frozen comparison protocol.** Report absolute/root-relative MPJPE mean/P95/max, coverage, initialization failures, observation gaps, side errors, sequence-cluster intervals, fresh-rate, per-stage latency and camera-to-display age. Do not use a faster but less accurate update as a promoted tracker.
5. **Protect the sealed test.** Subjects 08–09 remain untouched until checkpoint, side rule, initializer, update, thresholds and evaluation code are frozen. A single sealed result should follow the development decision, not steer it.

## Next actions, in order

1. Create the frame/observation/pose packet contract and a recorded-video then webcam 2D shell. Verify source-frame pairing and pose-age reporting before adding a mesh.
2. Add the explicit visual-baseline producer and null metric-state behavior; connect the MANO decoder only when a valid 64D state is available. Run the controlled live demonstration and archive timing/failure clips.
3. Audit the worst stream's initial depth construction; choose one correction hypothesis and compare it with frozen M2F on development data.
4. Run a bounded parity-checked Jacobian optimization spike and the prior-perturbation analysis. Select one fast updater candidate, then test recursive accuracy and latency together.
5. Once the model path meets the recorded-video gate, replace the visual producer in the same webcam/API shell. Freeze the complete configuration, evaluate subjects 08–09, and only then decide whether broad DexYCB training improves the successor.

**Scheduling principle:** workstreams 1 and 2 can proceed in parallel within the project, but the public demo must state which producer generated each pose. Deliverable A should not wait for research convergence; Deliverable B should not inherit a visual-demo success claim.
