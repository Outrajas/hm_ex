# GSFT hand tracking research

This repository contains the prototype hand-state/rendering code and research experiments for a CPU RGB-to-MANO tracker. The current camera-only tracker is **not** reliable or real-time; the rendered studio and saved-state replay are separate demonstrations.

- [Project research summary](GSFT_PROJECT_RESEARCH_SUMMARY.md): chronology, measured results, methodological controls, corrections and current limits.
- [End-to-end roadmap](GSFT_END_TO_END_ROADMAP.md): architecture, milestones and CPU latency gates.
- [Latest M2E report](GSFT_M2E_OBSERVATION_FRONTEND_REPAIR_REPORT.md): fresh CNN observation replay and paired palm-roll result.
- [Next frozen protocol](M2F_FROZEN_SIDE_AND_PALM_CONFIRMATION_PROTOCOL.md): independent subject-07 sequence test, if unused sequences exist.

Large datasets, trained weights, cached observations and some historical reports live outside Git. Subjects 08–09 are reserved for a later frozen evaluation.
