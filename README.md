# GSFT hand tracking research

This repository contains the prototype hand-state/rendering code and research experiments for a CPU RGB-to-MANO tracker. The current camera-only tracker is **not** reliable or real-time; the rendered studio and saved-state replay are separate demonstrations.

- [Project research summary](GSFT_PROJECT_RESEARCH_SUMMARY.md): chronology, measured results, methodological controls, corrections and current limits.
- [Project direction](GSFT_PROJECT_DIRECTION.md): fastest honest live-demo path, research critical path, and promotion gates.
- [End-to-end roadmap](GSFT_END_TO_END_ROADMAP.md): architecture, milestones and CPU latency gates.
- [M2E report](GSFT_M2E_OBSERVATION_FRONTEND_REPAIR_REPORT.md): fresh CNN observation repair and exploratory palm-roll replay.
- [M2F result](GSFT_M2F_FROZEN_CONFIRMATION_RESULT.md): frozen palm-roll confirmation on a separate subject-07 sequence cohort, with remaining accuracy and speed limits.
- [M2G diagnostic protocol](M2G_DEPTH_AND_FIT_PROFILE_PROTOCOL.md): inspect the severe initial depth error and profile the unchanged geometric fit.
- [M2G final report](GSFT_M2G_FINAL_REPORT.md): saved-state depth finding, eight-call CPU profile, and corrected decoder parity.
- [Live webcam demo plan](LIVE_WEBCAM_DEMO_PLAN.md): staged single-hand visual prototype and the separate accuracy/latency gate for full GSFT tracking.

Large datasets, trained weights, cached observations and some historical reports live outside Git. Subjects 08–09 are reserved for a later frozen evaluation.
