# STRAM：面向异步 V2X 协同感知的状态空间时序与可靠性自适应 Mamba 融合

**谢宝玲，李继超，王占新，陈亚宁，梁燕，夏跃龙**

云南师范大学信息学院；云南省智慧教育重点实验室，昆明 650500

《IEEE Transactions on Vehicular Technology》2026，在审。问题与反馈请发 `xyl@ynnu.edu.cn`（通讯作者）。

## 摘要

多智能体协同感知通过在各连通车辆之间共享中间层鸟瞰图（BEV）特征，扩展单车的感知范围。但通信时延会使接收到的特征在时间上滞后、在空间上与自车当前 BEV 帧错位，而空间对齐的可靠性在画面各处并不一致。现有异步方法通常在融合前先对齐滞后特征，一旦位移估计不准，重采样阶段引入的局部误差会传播到下游融合。本文提出 STRAM，一个用于异步车联网（V2X）协同感知的状态空间框架：先用历史时序 Mamba（HTM）建模缓存 BEV 特征的时序演化，再通过预测式时空对齐（PSTA）预测有界位移场以生成候选对齐特征；延迟感知可靠性选择（DRS）根据通信时延与空间变化的对齐可靠性，对对齐残差做自适应门控，而不是把完全对齐的特征直接送入下游融合；最后由跨智能体 Mamba 融合（CMF）在检测前建模各智能体描述子之间的交互。在 V2V4Real 与 DAIR-V2X-Seq 上，于 0/100/200/300/400 ms 模拟通信时延下，STRAM 的 AP@0.7 相对 TraF-Align 在五个时延上平均分别提升 1.34 与 2.32 个百分点；参数减少 23.3 %，GFLOPs 减少 40.1 %，峰值显存减少 46.2 %。

## 环境安装

在单张 RTX 4090、CUDA 12.1 下测通。

```bash
conda create -n STRAM python=3.11
conda activate STRAM

pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install spconv-cu120
pip install mamba-ssm causal-conv1d --no-build-isolation

# 编译 3D IoU 的 CUDA 扩展
cd models/ops/iou3d_nms && python setup.py build_ext --inplace && cd -
```

## 数据准备

- **V2V4Real**：从 https://github.com/ucla-mobility/V2V4Real 下载点云、协同标注与划分。
- **DAIR-V2X-Seq**：从 https://github.com/AIR-THU/DAIR-V2X-Seq 下载车路序列划分。

然后把配置顶部的路径改成你的实际路径：

```yaml
root_dir: '/path/to/V2V4Real/train'
validate_dir: '/path/to/V2V4Real/test'
```

论文使用的两份配置：

- `hypes_yaml/v2v4real/stram_v2v4real.yaml`
- `hypes_yaml/dair_v2x_seq/stram_dair_v2x_seq.yaml`

异步设置在 `wild_setting` 段：`async: True`、`async_mode: 'sim'`、`agent_i_delay_train_aug: [0, 400]`、
`loc_calib: True`，以及 `frame_his: 2`、`cav_frame_his: 4`

DAIR-V2X-Seq 的场景划分从 `datasets/Basedataset/V2XSeq_dataset_split_official.yaml` 读取（与论文一致）。
该路径和 `hypes_yaml/...` 都是相对路径，请在仓库根目录下执行所有命令。

## 用预训练模型测试

两个数据集的训练权重可向通讯作者索取，放到 `checkpoints/` 下即可按论文的五个时延逐档评测：

```bash
python tools/inference.py \
  --model_dir checkpoints/v2v4real \
  --model_epoch 59 \
  --hypes_yaml hypes_yaml/v2v4real/stram_v2v4real.yaml \
  --batch_size 1 --dataset test --metric 3d --delay 0 100 200 300 400
```

`--metric 3d` 给 3D AP@0.7，`--metric bev` 给 BEV 版本；`--delay_ego` 单独设自车时延，
`--for_pr_curve` 导出 PR 曲线。

## 训练

沿用 OpenCOOD 的约定，所有参数都在 yaml 里。

```bash
python tools/train.py --hypes_yaml hypes_yaml/v2v4real/stram_v2v4real.yaml
python tools/train.py --hypes_yaml hypes_yaml/dair_v2x_seq/stram_dair_v2x_seq.yaml
```

参数说明：

- `--hypes_yaml`：配置文件路径。
- `--model_dir`：从已有实验继续（OneCycle 学习率与 epoch 绑定，中途接管需要自己改调度）。

多卡：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch --nproc_per_node=4 --use_env \
  tools/train.py --hypes_yaml hypes_yaml/v2v4real/stram_v2v4real.yaml
```

训练 60 epoch、batch size 4、AdamW（`lr 2e-4`）、OneCycle、fp16、channels-last；日志与权重写入
`logs/<配置名>/`。

## 结果

AP@0.7（vehicle 类，3D IoU）。下表就是论文表 II 的数值；TraF-Align 与 STRAM 都在同一实验框架下本地训练与评测，因此两行可直接对比。

| 数据集 | 方法 | 0 ms | 100 ms | 200 ms | 300 ms | 400 ms | 平均 |
|---|---|---|---|---|---|---|---|
| V2V4Real | TraF-Align | 44.14 | 39.99 | 39.54 | 38.99 | 38.49 | 40.23 |
| V2V4Real | **STRAM** | **46.77** | **41.09** | **40.51** | **39.97** | **39.52** | **41.57** |
| DAIR-V2X-Seq | TraF-Align | 58.31 | 53.86 | 52.83 | 52.33 | 52.01 | 53.87 |
| DAIR-V2X-Seq | **STRAM** | **60.54** | **56.10** | **55.02** | **54.89** | **54.40** | **56.19** |

复杂度（统一单卡推理设置，输入尺寸与测量流程一致）：

| 方法 | 参数 | GFLOPs | 峰值显存 | FPS | 平均 AP@0.7（V2V4Real） |
|---|---|---|---|---|---|
| TraF-Align | 16.26 M | 69.81 | 2.25 GB | 10.39 | 40.23 |
| STRAM | 12.47 M | 41.79 | 1.21 GB | 6.74 | 41.57 |

相对 TraF-Align：参数减少 23.3 %、GFLOPs 减少 40.1 %、峰值显存减少 46.2 %；实测 FPS 更低，这一点论文里有讨论。

本仓库只发布 STRAM。对比方法没有在这里重新实现：论文里带 † 的数值引自 TraF-Align 自己的对比表，TraF-Align 的代码在 https://github.com/zhyingS/TraF-Align 。

## 消融

`cfg['model']['deform']['ablation_mode']` 控制论文第四节的全部分支：`wo_psta`、`wo_drs`、
`wo_lpsta`、`wo_ldrs`、`wo_aux`、`full_fusion`，以及渐进式 `prog_conv` → `prog_htm` →
`prog_htm_psta` → `prog_htm_psta_drs`。完整模型用 `ablation_mode: null`。每个开关关掉什么、
各模块的张量形状与辅助损失的形式，见 [DESIGN.md](DESIGN.md)。

## 引用

```bibtex
@article{xie2026stram,
  title   = {STRAM: State-Space Temporal and Reliability-Adaptive Mamba Fusion for Asynchronous V2X Collaborative Perception},
  author  = {Xie, Baoling and Li, Jichao and Wang, Zhanxin and Chen, Yaning and Liang, Yan and Xia, Yuelong},
  journal = {IEEE Transactions on Vehicular Technology},
  year    = {2026},
  note    = {under review}
}
```

## 致谢

本代码基于 [OpenCOOD](https://github.com/DerrickXuNu/OpenCOOD) 与
[TraF-Align](https://github.com/zhyingS/TraF-Align) 开发，3D IoU 的 CUDA 实现来自
[OpenPCDet](https://github.com/open-mmlab/OpenPCDet)。框架与数据管线的文件保留了原始版权头，
逐条列在 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)；本仓库自身的许可见
[LICENSE](LICENSE)：仅限非商业研究用途，需署名。


