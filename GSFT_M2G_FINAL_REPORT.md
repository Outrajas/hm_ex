# GSFT M2G — Final saved-state depth audit and unchanged-fit profile

**Decoder recheck (2026-12-08):** The saved-state metric mismatch described below is resolved. M2F fixes MANO side at initialization and archives `side_id` with each state; the original M2G check incorrectly chose side from each frame label, defaulting blank labels to right. A CPU decoder-only recheck using archived `side_id` matches M2F on **486/486 rows**, with maximum difference **1.14×10⁻¹³ mm**. Applying the old frame-side rule reproduces the 118 rows >1 mm (115 >10 mm; maximum 195.92 mm). The earlier decoder-parity caveat and provisional language below document the original run and are superseded by this recheck. No tracking, solver, detector, CNN, or state replay changed. See [recheck CSV](https://drive.google.com/file/d/18uVDHDneI2hIJgRG6rTbJPqJd5Pu5FW5/view) and [summary JSON](https://drive.google.com/file/d/11bkr0QjHsAXQOzdvtQ-JZ7GC8ccKGVhv/view).

**Run status:** completed successfully on CPU. The Colab runtime was disconnected after completion.

**Interpretation status:** the requested audit and fit profile are complete. The saved-state decoder check matches exactly in two streams but has a material unresolved mismatch in two gap-heavy streams; comparisons from those two streams are reported as provisional.

## Scope

M2G analyzed four already-saved subject-07 streams: one severe-depth stream, two gap-heavy streams, and one lower-error reference stream. It did not run detector or CNN inference, train a model, change the optimizer, access subjects 08–09, or perform a full recursive replay. It used the frozen V7.1/V4 fit implementation for eight targeted timing/parity calls, one CPU thread, fixed zero MANO beta, saved CNN observations, and the existing positive camera-Z half-gain wrapper.

The diagnostic contact sheet contains 14 source frames with CNN and DexYCB 2D points plus projected C0 and palm-initialized MANO overlays: [M2G contact sheet](https://drive.google.com/file/d/1H0pEQ-WqPnjOyCOPDICwdhxc7aAzU8hn/view). The complete saved-state report is [GSFT_M2G_REPORT.md](https://drive.google.com/file/d/1SVnVgLic5Ax6ySoL01_dt8dCCqw7rhIJ/view), and the artifact folder is [M2G results](https://drive.google.com/drive/folders/1iUaLquXzW8rbQAVyXWsajCzp6zvN7v2i).

## Main finding: the worst stream starts with a large depth error

In `20200928_143606 / 932122060857`, at the first saved initialized state (frame 2, before recursive fit transitions), the signed translation residuals were:

| Initialization state | X error | Y error | Z error | Absolute MPJPE |
|---|---:|---:|---:|---:|
| C0 | −177.74 mm | +241.59 mm | +761.49 mm | 769.57 mm |
| Palm | −335.74 mm | +223.19 mm | +761.49 mm | 790.00 mm |

This locates a major part of the failure before recursive state maintenance. It does not determine whether the initialization error comes from RGB depth ambiguity, side/camera convention, or another input mismatch.

The C0 state then worsens on some observed updates. At frame 3, absolute error rose from a 770.11 mm prior to 783.80 mm after fitting. At frame 12, the update added 4.46 mm. The single missing observation at frame 13 carried a 1,105.55 mm state; when an observation returned at frame 14, the C0 fit changed the prior by only −0.97 mm. By frame 19, C0 error was 1,236.40 mm, with GT reprojection 199.74 px and CNN reprojection 208.85 px. The state remains severely wrong despite later geometric updates.

The palm condition reduces error in this selected stream, but does not make it reliable: saved M2F metrics give C0/palm mean MPJPE of 881.98/670.00 mm, P95 of 1,236.89/1,004.16 mm, and maxima of 1,246.65/1,012.13 mm. Frames above 500 mm fall from 63/72 to 49/72; frames above 1,000 mm fall from 30/72 to 5/72. This is a targeted diagnostic stream, not a population estimate.

## Four-stream results

The table shows saved M2F means and M2G's independent MANO decode of the archived states. The two gap-heavy streams do not reproduce the saved metrics, so their M2F values are not treated as independently verified by M2G.

| Sequence / camera | Saved M2F C0 → palm mean (mm) | M2G decoded C0 → palm mean (mm) | M2G decoder check |
|---|---:|---:|---|
| `20200928_143606 / 932122060857` | 881.98 → 670.00 | 881.98 → 670.00 | Exact to floating-point precision |
| `20200928_143500 / 836212060125` | 706.84 → 700.49 | 737.33 → 660.84 | Mismatch |
| `20200928_143703 / 836212060125` | 778.59 → 660.55 | 726.42 → 600.70 | Mismatch |
| `20200928_143328 / 932122060857` | 126.09 → 56.77 | 126.09 → 56.77 | Exact to floating-point precision |

Across the decoder table's 486 stream/condition/frame rows, 368 match to floating-point precision. The remaining 118 differ by more than 1 mm; 115 differ by more than 10 mm. Maximum absolute difference is 195.92 mm and the report's P95 absolute difference is 110.71 mm.

The discrepancies occur in the two streams whose mapped MANO side changes over time. In the 143500 stream, side labels switch at frames 45, 48, and 72, while the first metric mismatch is at frame 17; therefore, those later switches alone do not explain it. In the 143703 stream, the first mismatch is at frame 24, coinciding with its first recorded side switch. This is a diagnostic lead, not a confirmed cause. A side/state-semantic audit is needed before relying on those two streams' absolute MPJPE comparisons.

## Observation gaps

The longest saved gaps were one frame in the severe stream, 17 frames (51–67) in 143500, and 24 frames (50–73) in 143703. The 24-frame gap reaches the end of that stream, so there is no reacquisition result there.

In the severe stream, the C0 error rises by about 32.55 mm from frame 12 to the unobserved frame 13. That demonstrates a stale-state cost over this one missing frame, but the state was already at 769.57 mm error at initialization and over 1,000 mm before the gap. The gap cannot explain the initial failure.

Across all no-observation frames in the two gap-heavy streams, saved M2F means are not higher than their observation-present means (143500 C0: 646.03 vs 751.07 mm; palm: 650.75 vs 736.66 mm; 143703 C0: 733.11 vs 819.36 mm; palm: 608.77 vs 706.97 mm). These unpaired time strata are confounded by where the gaps occur and must not be read as evidence that gaps help or are harmless. They do show that this audit does not support attributing the very large errors primarily to missing observations.

## Unchanged-fit CPU profile

The frozen fit produced instrumented/uninstrumented parity on all eight targeted calls: maximum state difference was 0, decoded-joint difference was 0, and all eight used three iterations with three accepted steps. State tolerance was 1e−6 and decoded-joint tolerance 0.01 mm.

| Timing measure | Result |
|---|---:|
| Uninstrumented median, 8 calls | 578.00 ms |
| Uninstrumented P95 | 840.99 ms |
| Uninstrumented maximum | 843.18 ms |
| Instrumented median | 612.21 ms |
| Jacobian stage, summed over sampled calls | 5,089.09 ms |
| MANO forward stage, summed | 211.95 ms |
| Projection stage, summed | 19.02 ms |
| SVD + linear solve, summed | 11.09 ms |

Jacobian construction accounts for about 94% of the summed instrumented stage time. The sample is small and targeted; it excludes image capture, detector/CNN, rendering, and display. It is not an end-to-end latency benchmark. At roughly 578 ms per fit call, this solver remains far from a live CPU target.

## Conclusions and decision

1. The selected catastrophic stream is already severely wrong at its first saved initialized state. Initialization/global placement, especially camera-axis depth, is the first issue to investigate.
2. Some observed fits improve a poor state, while others worsen it; image residuals alone do not guarantee correct metric 3D state.
3. Missing observations can add stale-state error, but the sampled evidence does not explain the large error that predates the gaps.
4. The frozen fit is functionally reproducible on the eight profiled calls, and Jacobian construction is its dominant measured cost.
5. M2G completed its requested saved-state audit and profile. Metric parity across all selected streams did **not** pass; two streams need a side/state-semantic reconciliation before their detailed 3D comparisons are treated as verified.

**Next bounded action:** audit the state-side and decoder semantics for the two mismatching streams, especially whether MANO side is fixed at initialization or changes per frame. Recompute only the saved-state decoder metrics after that is resolved; do not rerun the full solver or tune the palm rule. Keep subjects 08–09 sealed.

## Supporting artifacts

- [Saved-state timeline](https://drive.google.com/file/d/12Th_GOMWDuuNPZYBpirMcOY0DNscJehx/view)
- [Depth-origin rows](https://drive.google.com/file/d/13LVFQRs0b9I-Ub_cXTAHC_7WkQnEC2CB/view)
- [Error by observation status](https://drive.google.com/file/d/1XEK6o_Qdi2MgpPLgZu9427FyE1H34yOD/view)
- [Decoder metric check](https://drive.google.com/file/d/1Rhmewe35Fl3yJ4rxgktUOyY8KvgMFx31/view)
- [Fit-call timings](https://drive.google.com/file/d/1XbisC-x1ZOlH_1ecyhYxbKn7-YrKO2eF/view)
- [Fit-stage timings](https://drive.google.com/file/d/1Uwgw_xgi4XITSjoR8kArtTWHNPzMnC47/view)
- [Fit-output parity](https://drive.google.com/file/d/1U7Kx80EpHQJxIpVQXHtSllpgPJsa46RG/view)
- [M2G runner source](GSFT_M2G_RUN_v1.py)
