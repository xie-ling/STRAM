<p align="center">
  <h1 align="center">STRAM: State-Space Temporal and Reliability-Adaptive Mamba Fusion for Asynchronous V2X Collaborative Perception</h1>
  <p align="center">
    <strong>Baoling Xie</strong> ·
    <strong>Jichao Li</strong> ·
    <strong>Zhanxin Wang</strong> ·
    <strong>Yaning Chen</strong> ·
    <strong>Yan Liang</strong> ·
    <strong>Yuelong Xia</strong>
  </p>
  <p align="center">
    School of Information Science and Technology, Yunnan Normal University<br/>
    Yunnan Key Laboratory of Smart Education, Kunming 650500, China
  </p>
</p>

**IEEE Transactions on Vehicular Technology, 2026 (under review).** Questions and bug reports:
`xyl@ynnu.edu.cn` (corresponding author).

## Abstract

Multi-agent collaborative perception extends the sensing range of autonomous vehicles by sharing
intermediate bird's-eye-view (BEV) features across connected agents. However, communication latency
makes the received features temporally stale and spatially misaligned with the ego agent's current
BEV frame, while the reliability of spatial alignment varies across locations. Existing asynchronous
methods typically align delayed features before fusion, but inaccurate displacement estimation may
introduce local errors during resampling and propagate them into downstream fusion. We propose
STRAM, a state-space framework for asynchronous vehicle-to-everything (V2X) collaborative
perception. STRAM first models the temporal evolution of cached BEV features with a Historical
Temporal Mamba (HTM), and then predicts bounded displacement fields to generate candidate aligned
features through Predictive Spatio-Temporal Alignment (PSTA). Delay-Aware Reliability Selection
(DRS) adaptively gates the alignment residual according to communication delay and spatially varying
alignment reliability, rather than directly feeding fully aligned features into downstream fusion.
Finally, Cross-Agent Mamba Fusion (CMF) models interactions among agent descriptors before
detection. Experiments on V2V4Real and DAIR-V2X-Seq at simulated communication delays of 0, 100,
200, 300, and 400 ms show that STRAM improves average precision (AP) at a 0.7 3D
intersection-over-union (IoU) threshold (AP@0.7) over TraF-Align by 1.34 and 2.32 percentage points,
respectively, averaged over the five delay settings. Compared with TraF-Align, STRAM reduces
parameter count by 23.3 %, giga floating-point operations (GFLOPs) by 40.1 %, and peak memory by
46.2 %.

## Installation

Tested with CUDA 12.1 on a single RTX 4090.

```bash
conda create -n STRAM python=3.11
conda activate STRAM

# torch, tested on 2.4.0 / cu121
pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121

# packages
pip install -r requirements.txt
pip install spconv-cu120
pip install mamba-ssm causal-conv1d --no-build-isolation

# bbx nms CUDA extension
cd models/ops/iou3d_nms && python setup.py build_ext --inplace && cd -
```

## Data preparation

- **V2V4Real**: download from https://github.com/ucla-mobility/V2V4Real (point clouds, cooperative
  labels, train/val splits).
- **DAIR-V2X-Seq**: download the infrastructure-vehicle sequence split from
  https://github.com/AIR-THU/DAIR-V2X-Seq.

Then set the paths at the top of the config you intend to use:

```yaml
root_dir: '/path/to/V2V4Real/train'
validate_dir: '/path/to/V2V4Real/test'
```

Configurations used in the paper:

- `hypes_yaml/v2v4real/stram_v2v4real.yaml`
- `hypes_yaml/dair_v2x_seq/stram_dair_v2x_seq.yaml`

The asynchronous setting lives in `wild_setting`: `async: True`, `async_mode: 'sim'`,
`agent_i_delay_train_aug: [0, 400]`, `loc_calib: True`, with `frame_his: 2`, `cav_frame_his: 4`.

For DAIR-V2X-Seq the scene split is read from `datasets/Basedataset/V2XSeq_dataset_split_official.yaml`,
the same split used in the paper. Both that path and the `hypes_yaml/...` paths are relative, so run
every command from the repository root.

## Test with a pretrained model

Trained checkpoints for the two benchmarks are available from the corresponding author; drop them
under `checkpoints/` and run the evaluation below. It sweeps the delay settings used in the paper:

```bash
python tools/inference.py \
  --model_dir checkpoints/v2v4real \
  --model_epoch 59 \
  --hypes_yaml hypes_yaml/v2v4real/stram_v2v4real.yaml \
  --batch_size 1 --dataset test --metric 3d --delay 0 100 200 300 400
```

`--metric 3d` gives 3D AP@0.7, `--metric bev` the BEV variant. `--delay_ego` sets the ego delay
separately, `--for_pr_curve` dumps the PR curves.

## Train your model

Following OpenCOOD, everything is configured through a yaml file.

```bash
python tools/train.py --hypes_yaml hypes_yaml/v2v4real/stram_v2v4real.yaml
python tools/train.py --hypes_yaml hypes_yaml/dair_v2x_seq/stram_dair_v2x_seq.yaml
```

Arguments:
- `--hypes_yaml`: path of the configuration file.
- `--model_dir`: continue from a previous run (the OneCycle schedule is tied to the epoch count, so
  resuming mid-schedule is not supported for a fresh run).

Multi-GPU:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch --nproc_per_node=4 --use_env \
  tools/train.py --hypes_yaml hypes_yaml/v2v4real/stram_v2v4real.yaml
```

Training uses 60 epochs, batch size 4, AdamW with `lr 2e-4` under OneCycle, fp16 and channels-last.
Logs and checkpoints are written to `logs/<config name>/`.

## Results

AP@0.7 (vehicle class, 3D IoU) under simulated communication delays. These are the numbers in
Table II of the paper; TraF-Align and STRAM were both trained and evaluated locally under the same
protocol, so the two rows per benchmark are directly comparable.

| Benchmark | Method | 0 ms | 100 ms | 200 ms | 300 ms | 400 ms | Mean |
|---|---|---|---|---|---|---|---|
| V2V4Real | TraF-Align | 44.14 | 39.99 | 39.54 | 38.99 | 38.49 | 40.23 |
| V2V4Real | **STRAM** | **46.77** | **41.09** | **40.51** | **39.97** | **39.52** | **41.57** |
| DAIR-V2X-Seq | TraF-Align | 58.31 | 53.86 | 52.83 | 52.33 | 52.01 | 53.87 |
| DAIR-V2X-Seq | **STRAM** | **60.54** | **56.10** | **55.02** | **54.89** | **54.40** | **56.19** |

Complexity, measured under one single-GPU inference setup (same input size, same measurement
procedure for all rows):

| Method | Params | GFLOPs | Peak memory | FPS | Mean AP@0.7 (V2V4Real) |
|---|---|---|---|---|---|
| TraF-Align | 16.26 M | 69.81 | 2.25 GB | 10.39 | 40.23 |
| STRAM | 12.47 M | 41.79 | 1.21 GB | 6.74 | 41.57 |

Against TraF-Align, STRAM uses 23.3 % fewer parameters, 40.1 % fewer GFLOPs and 46.2 % less peak
memory; measured FPS is lower, which we discuss in the paper.

Only STRAM is released here. The comparison methods are not re-implemented in this repository: the
published numbers marked with a dagger in the paper come from TraF-Align's own comparison table, and
TraF-Align itself is available at https://github.com/zhyingS/TraF-Align.

## Ablations

`cfg['model']['deform']['ablation_mode']` selects every variant discussed in Section IV — `wo_psta`,
`wo_drs`, `wo_lpsta`, `wo_ldrs`, `wo_aux`, `full_fusion`, and the progressive ladder `prog_conv` →
`prog_htm` → `prog_htm_psta` → `prog_htm_psta_drs`. The full model uses `ablation_mode: null`.
[DESIGN.md](DESIGN.md) documents each switch, the tensor shapes and the auxiliary objectives.

## Citation

```bibtex
@article{xie2026stram,
  title   = {STRAM: State-Space Temporal and Reliability-Adaptive Mamba Fusion for Asynchronous V2X Collaborative Perception},
  author  = {Xie, Baoling and Li, Jichao and Wang, Zhanxin and Chen, Yaning and Liang, Yan and Xia, Yuelong},
  journal = {IEEE Transactions on Vehicular Technology},
  year    = {2026},
  note    = {under review}
}
```

## Acknowledgment

STRAM is built upon [OpenCOOD](https://github.com/DerrickXuNu/OpenCOOD) and
[TraF-Align](https://github.com/zhyingS/TraF-Align); the CUDA 3D IoU kernel comes from
[OpenPCDet](https://github.com/open-mmlab/OpenPCDet). Many thanks to these codebases. The data
pipeline and framework files keep their original copyright headers, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); the licence for this release is in
[LICENSE](LICENSE) — non-commercial research use, attribution required.

## Notes on the released code

The files are the versions that produced the reported numbers. They keep development-era `print`
diagnostics, a hard-coded visualisation trigger (`batch_idx == 450`, every third epoch, writes to
`logs/vis_*`) and dormant branches for the ablations. Experimental variants that are not part of the
paper — earlier model iterations, baseline re-implementations, checkpoint snapshots, environment
files from the training server — are not included.
