"""STRAM: State-Space Temporal and Reliability-Adaptive Mamba Fusion.

Detection model used in the paper: point-pillar reader, sparse backbone, the STRAM fusion block,
an optional ASPP neck and the detection head. The fusion block itself lives in
``models.modules.deform.stram_fusion``.
"""

import torch.nn as nn

from models.modules.reader.pillar_encoder import PillarFeatureNet as reader
from models.modules.backbone.sparseresnet import SparseResNet as backbone
from models.modules.neck.aspp import ASPPNeck as aspp
from models.modules.head.center_head import predict
from models.modules.utils.downsample_conv import DownsampleConv
from models.modules.deform.stram_fusion import STRAMFusion


class STRAM(nn.Module):
    def __init__(self, cfg, log_dir=None):
        super(STRAM, self).__init__()

        self.cfg = cfg
        self.reader = reader(cfg)
        self.backbone = backbone(cfg)
        self.fusion_net = STRAMFusion(cfg, log_dir=log_dir)
        if "neck" in cfg["model"]:
            self.aspp = aspp(cfg["model"]["neck"])
        else:
            self.aspp = nn.Identity()

        try:
            headtype = cfg["model"]["head"]["core_method"]
        except:
            headtype = "centerhead"

        if "anchor" in headtype:
            self.headtype = "anchor"
            from models.modules.head.anchor_head_single import AnchorHeadSingle as head
            from models.modules.postprocessor.anchor_processor import (
                AnchorProcessor as processor,
            )

            self.processor = processor(cfg)
            self.head = head(cfg, input_channels=cfg["model"]["head"]["in_channels"])

        elif "center" in headtype:
            self.headtype = "center"
            from models.modules.head.center_head import CenterHead as head

            self.head = head(cfg)

        else:
            raise RuntimeError("Unsupported detection head.")

        if "shrink_header" in cfg["model"]:
            self.shrink_flag = True
            self.shrink_conv = DownsampleConv(cfg["model"]["shrink_header"])
        else:
            self.shrink_flag = False

    def forward(self, data_dict, infer=False, epoch=0, return_legacy_mask=False, batch_idx=0):

        lidar = data_dict["processed_lidar"]
        x = self.reader(lidar)
        x = self.backbone(x, data_dict)

        x, x_traj, x_offset, aux_loss, intermediate = self.fusion_net(
            x, data_dict, lidar, epoch=epoch, batch_idx=batch_idx
        )

        if self.shrink_flag:
            x = self.shrink_conv(x)

        x = self.aspp(x)

        if self.headtype == "anchor":
            batch_dict = self.head(x)
            batch_dict = self.processor(data_dict, batch_dict)
            batch_dict.update({"x_traj": x_traj, "x_offset": x_offset, "aux_loss": aux_loss})

            if self.training:
                return batch_dict
            else:
                dets = self.processor.post_processing(batch_dict)
                return batch_dict, dets, intermediate
        else:

            x = self.head(x)
            if self.training:
                return [x, x_traj, x_offset, aux_loss]
            else:
                dets = self.map2det(x)
                return [x, x_traj, x_offset, aux_loss, intermediate], dets

    def map2det(self, preds):

        detections = []
        outputs = predict(preds, self.cfg)

        for _, output in enumerate(outputs):

            for k, v in output.items():
                if k != "token":
                    output[k] = v
            detections.append(output)
        return detections
