# Third-party notices

This repository is an academic code release. Most of the surrounding detection framework and data
pipeline comes from two upstream projects that were released under
`TDG-Attribution-NonCommercial-NoDistrib`; the STRAM-specific modules are new work. This file
records what came from where, so that attribution is unambiguous and any rights holder can identify
their material.

## 1. OpenCOOD / OPV2V — framework and data pipeline

- https://github.com/DerrickXuNu/OpenCOOD
- OPV2V, ICRA 2022, Xu et al. GitHub reports the licence as `NOASSERTION`; the project
  documentation states that it is for non-commercial research use and that researchers may modify
  the source for their own research.
- Origin of: the point-pillar reader, the sparse ResNet backbone, ASPP neck, anchor and center
  heads, anchor processor, box coders and geometry utilities, dataset base classes and collate
  functions, evaluation utilities, optimiser and checkpointing helpers, and the training entry point.

The following 21 files still carry the original `TDG-Attribution-NonCommercial-NoDistrib` header:

```
datasets/Basedataset/v2v4real_basedataset.py
datasets/Basedataset/v2xseq_basedataset.py
datasets/data_utils/augmentor/data_augmentor.py
datasets/data_utils/post_processor/{__init__,base_postprocessor,voxel_postprocessor}.py
datasets/data_utils/pre_processor/{__init__,base_preprocessor,bev_preprocessor,sp_voxel_preprocessor,voxel_preprocessor}.py
datasets/intermediate_fusion_dataset.py
datasets/no_fusion_dataset.py
hypes_yaml/yaml_utils.py
tools/train.py
utils/{box_utils,common_utils,eval_utils,pcd_utils,train_utils,transformation_utils}.py
```

Additional files carry a "Modified from OpenCOOD" comment instead of the full header
(`datasets/intermediate_fusion_dataset.py`, `datasets/no_fusion_dataset.py`,
`datasets/Basedataset/v2xseq_basedataset.py`, `hypes_yaml/yaml_utils.py`, `tools/train.py`). Files
under `models/modules/{reader,backbone,neck,head,postprocessor,compressor,utils}`,
`models/utils/`, `models/ops/`, `loss/`, `utils/{box_coder_utils,loss_utils,icp,rotate_iou,kitti_eval_utils,multi_gpu_utils}.py`
and `tools/inference.py` descend from the same codebase with their headers stripped during
development; their origin is OpenCOOD (and, below it, OpenPCDet) unless noted.

## 2. TraF-Align — trajectory field machinery

- https://github.com/zhyingS/TraF-Align
- CVPR 2025, Song et al. Same non-commercial terms, copyright Tsinghua University.
- Origin of: `models/modules/deform/field_predictor.py` and
  `models/modules/deform/offset_generator.py` (trajectory-field prediction and sampling offsets),
  and of the asynchronous data pipeline in `datasets/` that this work builds on.
- `models/modules/deform/stram_fusion.py` is new: it keeps the field-and-offset front end but
  replaces the attention-based reconstruction with history temporal Mamba aggregation, a
  delay-conditioned reliability gate and cross-agent Mamba fusion. The residual dependence on the
  upstream modules is visible at the top of that file.

## 3. OpenPCDet — CUDA 3D IoU

- https://github.com/open-mmlab/OpenPCDet
- Apache-2.0. `models/ops/iou3d_nms/` (Python wrapper plus `src/*.cpp` and `src/*.cu`) computes the
  rotated 3D IoU used by both the loss and the evaluator. Build it before training:
  `cd models/ops/iou3d_nms && python setup.py build_ext --inplace`.

## 4. V2V4Real / DAIR-V2X-Seq datasets

- https://github.com/ucla-mobility/V2V4Real and https://github.com/AIR-THU/DAIR-V2X-Seq
- The dataset readers here are derived from those repositories and follow their terms; the datasets
  themselves are not distributed with this code and must be downloaded from their publishers.

## 5. Installed packages (not vendored)

`torch`, `torchvision`, `spconv`, `mamba-ssm`, `causal-conv1d`, `einops`, `easydict`, `PyYAML`,
`scipy`, `numba`, `shapely`, `matplotlib`, `tensorboardX`, `tqdm`. All are pulled from PyPI or from
CUDA-specific wheels; the `mamba` and `causal-conv1d` sources are not included, the imports resolve
to the installed packages.

## 6. Scope of the licence in this repository

[LICENSE](LICENSE) covers the new STRAM code and the integration changes. It grants no rights over
the upstream components above and does not alter the terms under which they were released. The
upstream files are included unmodified apart from integration edits (configuration keys, delay
handling, auxiliary-loss aggregation) so that the paper's results can be reproduced. If you hold
rights in any of this material and want it removed or re-licensed, contact the corresponding author
and it will be handled.
