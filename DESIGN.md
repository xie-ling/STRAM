# Design notes

Everything here refers to `models/modules/deform/stram_fusion.py` unless stated
otherwise. Line numbers refer to the file as committed in this repository (556 lines).

## Where STRAM sits in the detection stack

`models/stram.py` wires the standard cooperative-detection pipeline and defines the single model
class `STRAM`:

```
voxelised points → PillarFeatureNet (reader) → SparseResNet (backbone, BEV 128 ch)
                 → STRAMFusion (this work) → [shrink conv] → ASPP neck → AnchorHeadSingle
                 → AnchorProcessor → detections
```

The configured `model.core_method: stram` resolves to that module. The training-tree version of this
file was a thin subclass of an earlier experiment's wrapper; here the wiring and the fusion block
share one name, which changes nothing about weights or behaviour.

## Inputs

`forward(x, data_dict, lidar, epoch, batch_idx)` receives the BEV feature map `x` of shape
`(B·N, C, H, W)` together with

- `data_dict['record_len']` — number of agents per scene, used by `_regroup`;
- `data_dict['time_delays']` — per-agent delay in milliseconds (`(B, max_cav)`, may arrive as a list);
- `lidar['voxel_coords']` — voxel indices, used to attach the learnable positional embedding.

With the V2V4Real configuration: `C = 128`, `H × W = 200 × 704` after the backbone stride of 4,
`max_cav = 2`, `frame_his = 2`, `cav_frame_his = 4`.

## Block 1 — HTM: Historical Temporal Mamba

`HistoryTemporalMamba` (line 21) treats the history buffer of a single agent as a sequence and runs
one selective scan along the temporal axis, with pre-norm and a LayerScale-style output gain.
`_regroup` / `get_temporal_features` (lines 492–556) collect the `cav_frame_his` past frames that
belong to each agent before the scan, so each agent is summarised independently — agent identity is
never mixed at this stage.

## Block 2 — PSTA: Predictive Spatio-Temporal Alignment

Lines 268–279.

1. `FieldPredictor` maps the current BEV feature to a 3-channel trajectory field `φ` at
   `field_dim = 3` (dx, dy, plus a validity channel).
2. `OffsetGenerator` turns `φ` into `2 · heads · k²` offset channels; with `heads = 2`,
   `k = 3` that is 36 channels.
3. The offsets are folded into a single 2-channel flow with a Gaussian weighting over the `k × k`
   neighbourhood, then averaged over heads:

   \[
   \mathrm{flow} = \frac{1}{|H_o|}\sum_{h \in H_o} \frac{\sum_{j} w_j\, o_{h,j}}{\sum_j w_j},
   \qquad w_j = \exp\!\left(-\frac{j}{k^2/4}\right)
   \]

4. The flow is scaled by a warm-up factor \(\rho = \min(1, \text{epoch}/15)\) and clamped to
   \(\pm 1.5\) px for the first 15 epochs and \(\pm 3.0\) afterwards, so early training does not
   chase large spurious displacements.
5. `trajectory_align_strong` (line 207) normalises the flow to grid units and calls
   `F.grid_sample(..., mode='bilinear', padding_mode='border')`, giving `x_align`.

## Block 3 — DRS: Delay-Aware Reliability Selection

Lines 309–330. A three-layer convolutional gate with a single sigmoid channel (bias initialised to
`-0.6`, i.e. mostly closed at initialisation) sees `[x, x_align]` and predicts a reliability map
`m ∈ (0,1)`. The delay is normalised by 400 ms, the largest setting evaluated in the paper:

\[
\alpha = \alpha_{\max}(\delta)\, \rho\, m, \qquad
\alpha_{\max}(\delta) = 0.05 + 0.30\left(1 - e^{-2\delta/400}\right)
\]

\[
x_{\text{fused}} = (1 - \alpha)\,x + \alpha\, x_{\text{align}}
\]

So the residual injection is bounded by 0.05 at zero delay and approaches 0.35 at 400 ms: the more
the cooperative feature has drifted, the more the aligned version is allowed to contribute, and the
gate can still veto per pixel. `full_fusion` (`alpha ≡ ρ`), `fixed_alpha` (`0.2·ρ·m`) and
`fixed_fusion` (`0.05·ρ`) reproduce the fusion variants used in the ablation table.

## Block 4 — CMF: Cross-Agent Mamba Fusion

Lines 437–453. Before fusion the map passes a depth-wise `local_conv` (Dirac-initialised, so it
starts as identity) and `SpatialEnhanceDCN`, a deformable 3×3 conv that adapts to the BEV geometry.
`CrossAgentMambaFusion` (line 37) then runs a selective scan over the agent axis over
`max_cav` slots, right-padded with zeros when fewer agents are present, keeping an agent embedding
so that permutation of the input order does not change the output. A final 1×1 `mapping` projects
to `mapping_dim = 128` for the detection head.

## Auxiliary objectives (training only, lines 334–364)

\[
\mathcal{L}_{\text{PSTA}} = \underbrace{\|\nabla_x \text{flow}\|_1 + \|\nabla_y \text{flow}\|_1}_{\text{smoothness}}
\;+\; \underbrace{\overline{|\text{flow}| \cdot \mathbb{1}[\delta = 0]}}_{\text{no drift without delay}}
\]

\[
\mathcal{L}_{\text{DRS}} = \left|\bar{m} - 0.24\right| + \overline{\mathrm{ReLU}(0.15 - m)} + \overline{\mathrm{ReLU}(m - 0.6)}
\]

The first term of \(\mathcal{L}_{\text{DRS}}\) keeps the average gate near a 24 % residual budget,
the other two keep it away from the degenerate all-open / all-closed solutions. They enter the total
loss as

\[
\mathcal{L} = \mathcal{L}_{\text{det}} + 0.05\, r\,(\mathcal{L}_{\text{PSTA}} + \mathcal{L}_{\text{DRS}}),
\qquad r = \min\!\left(1, \tfrac{\text{epoch}+1}{15}\right)
\]

and are returned to the training loop through `batch_dict['aux_loss']`. The detection loss itself
(`loss.core_method: dtf_point_pillars_loss`, weights `[1, 1, 0.05, 0.05]`, `iou_weight 0.5`) is an
OpenCOOD derivative and is not redistributed here — see `UPSTREAM_FILES.md`.

## Ablation switches

`cfg['model']['deform']['ablation_mode']` selects the variant; `null` is the full model.

| value | effect |
|---|---|
| `null` | full STRAM |
| `wo_psta` | no field prediction, no warping (`x_align = x`), both PSTA terms of the aux loss off |
| `wo_drs` | parameter-free mean fusion `0.5(x + x_align)`, L_DRS off |
| `wo_lpsta` | PSTA active, its smoothness / zero-flow terms off |
| `wo_ldrs` | DRS active, its stability / sparsity terms off |
| `wo_aux` | both auxiliary terms off, alignment and gating unchanged |
| `full_fusion` | `alpha ≡ ρ` — aligned feature injected unconditionally |
| `fixed_alpha`, `fixed_fusion` | constant-weight variants |
| `prog_conv`, `prog_htm`, `prog_htm_psta`, `prog_htm_psta_drs` | progressive study: plain conv fusion, then HTM, then PSTA, then DRS added one at a time |

## Deliberate rough edges

- `print` diagnostics on `batch_idx % 500 == 0` and at `batch_idx == 0, epoch == 0` are kept from
  the training runs that produced the reported numbers.
- The visualisation block is triggered by `batch_idx == 450` only (every third epoch in training,
  always in evaluation) and writes to `logs/vis_epoch*_batch*` unless a `log_dir` is passed in.
  It is inert for other batches.
- The training tree imported the unused helper `datasets.data_utils.data_check.data_check_utils`
  from the model file. It is dropped here, so `models/` no longer depends on `datasets/` at import
  time; the fusion block never called it.
