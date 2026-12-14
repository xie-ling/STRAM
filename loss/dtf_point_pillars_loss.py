import torch
import torch.nn as nn
import numpy as np

from utils import box_coder_utils, common_utils, loss_utils
from loss.loss_utils import OffSetLoss, FieldLoss, TclsLoss, MaskLoss


class DTFPointPillarsLoss(nn.Module):
    def __init__(self, cfg):
        super(DTFPointPillarsLoss, self).__init__()
        self.cfg = cfg
        self.num_class = len(cfg["dataset"]["cls_group"])
        model_cfg = cfg["model"]["head"]
        self.model_cfg = model_cfg
        self.use_multihead = model_cfg.get("use_multihead", False)
        self.num_anchors_per_location = cfg["model"]["head"]["num_anchors_per_location"]

        self.build_losses(model_cfg["loss_config"])
        self.offset_loss = OffSetLoss(cfg)
        self.field_loss = FieldLoss()
        self.tcls_loss = TclsLoss()
        self.mask_loss_func = MaskLoss()
        self.bbox3d_iou_func = bbox3d_overlaps_diou
        self.aux_weight = self.cfg["loss"].get("aux_weight", 0.5)

        self.log_interval = 100
        self.batch_count = 0

    def forward(self, data_dict, preds_dicts, train=False):
        # ????
        if isinstance(preds_dicts, list):
            # ???? [x, x_traj, x_offset, aux_loss]
            if len(preds_dicts) >= 4:
                x, x_traj, x_offset, aux_loss = preds_dicts[:4]
            else:
                x, x_traj, x_offset = preds_dicts
                aux_loss = 0.0
            preds_dicts = {
                "cls_preds": x[0],
                "box_preds": x[1],
                "dir_cls_preds": x[2] if len(x) > 2 else None,
                "x_traj": x_traj,
                "x_offset": x_offset,
                "final_mask": None,
                "aux_loss": aux_loss
            }
        elif isinstance(preds_dicts, dict):
            x_traj = preds_dicts["x_traj"]
            x_offset = preds_dicts["x_offset"]
            aux_loss = preds_dicts.get("aux_loss", 0.0)
        else:
            # ??????????x??????
            x = preds_dicts
            x_traj = None
            x_offset = None
            aux_loss = 0.0
            preds_dicts = {
                "cls_preds": x[0],
                "box_preds": x[1],
                "dir_cls_preds": x[2] if len(x) > 2 else None,
                "x_traj": None,
                "x_offset": None,
                "final_mask": None,
                "aux_loss": 0.0
            }

        head_dicts = data_dict["head_dicts"]
        field_dim = self.cfg["model"]["deform"]["field_dim"]

        alpha, beta, cta, dta = self.cfg["loss"]["weight"]
        eta = self.cfg["loss"].get("t_cls_weight", 0)
        reg_iou = self.cfg["loss"].get("reg_iou", False)
        weight_iou = self.cfg["loss"].get("iou_weight", 0)

        if not train:
            alpha, beta, cta, dta, eta, weight_iou = 1, 1, 0, 0, 0, 0

        # ????
        loss_t_cls = self.tcls_loss(
            x_traj[:, field_dim:, :, :],
            head_dicts["field"][0][:, :, field_dim + 1:, :, :],
            head_dicts["offset_mask"][0],
        ) if eta != 0 else 0.0

        loss_field = 0.0
        if dta != 0 and self.cfg["model"]["deform"]["offset"]["supervise_num"][0] != 0:
            loss_field = self.field_loss(
                x_traj[:, :field_dim, :, :],
                head_dicts["field"][0][:, :, :field_dim + 1, :, :],
                head_dicts["offset_mask"][0],
            )

        loss_offset = self.offset_loss(
            x_offset, head_dicts["offset_gt"][0], head_dicts["offset_mask"][0], level=0
        ) if x_offset is not None else 0.0

        # ??????
        cls_loss = self.get_cls_layer_loss(preds_dicts)
        box_loss = self.get_box_reg_layer_loss(preds_dicts)
        iou_loss = self.get_iou_reg_loss(preds_dicts) if (reg_iou and train) else torch.tensor(0.0, device=box_loss.device)

        # ???
        loss_dict = {
            'cls_loss': alpha * cls_loss,
            'box_loss': beta * box_loss,
            'offset_loss': cta * loss_offset,
            'field_loss': dta * loss_field,
            'iou_loss': weight_iou * iou_loss,
            'tcls_loss': eta * loss_t_cls,
            'aux_loss': self.aux_weight * aux_loss,
        }

        total_loss = sum(v for v in loss_dict.values() if isinstance(v, torch.Tensor))

        # ?? ??????
        if train:
            self.batch_count += 1
            if self.batch_count % self.log_interval == 0:
                cls_val = loss_dict['cls_loss'].item()
                box_val = loss_dict['box_loss'].item()
                off_val = loss_dict['offset_loss'].item()
                fld_val = loss_dict['field_loss'].item()
                aux_val = loss_dict['aux_loss'].item() if isinstance(loss_dict['aux_loss'], torch.Tensor) else 0.0
                tot_val = total_loss.item()

                print(f"[LOSS] "
                      f"total={tot_val:.4f} | "
                      f"cls={cls_val:.4f} | "
                      f"box={box_val:.4f} | "
                      f"offset={off_val:.4f} | "
                      f"field={fld_val:.4f} | "
                      f"aux={aux_val:.4f}")

        # NaN ??
        if torch.isnan(total_loss):
            zero = torch.tensor(0.0, device=total_loss.device)
            return zero if train else zero

        # ?? ????????? (loss, loss_dict)???????
        if train:
            return total_loss, loss_dict
        else:
            return total_loss

    def build_losses(self, losses_cfg):
        self.add_module("cls_loss_func", loss_utils.SigmoidFocalClassificationLoss(alpha=0.25, gamma=2.0))
        reg_loss_name = losses_cfg.get("reg_loss_type", "WeightedSmoothL1Loss")
        self.add_module("reg_loss_func", getattr(loss_utils, reg_loss_name)(
            code_weights=losses_cfg["loss_weights"]["code_weights"]
        ))
        self.add_module("dir_loss_func", loss_utils.WeightedCrossEntropyLoss())

    def get_cls_layer_loss(self, pred_dicts):
        cls_preds = pred_dicts["cls_preds"]
        box_cls_labels = pred_dicts["box_cls_labels"]
        batch_size = cls_preds.shape[0]

        cared = box_cls_labels >= 0
        positives = box_cls_labels > 0
        cls_weights = (cared).float()

        pos_normalizer = torch.clamp(positives.sum(1, keepdim=True).float(), min=1.0)
        cls_weights /= pos_normalizer

        cls_targets = box_cls_labels * cared
        one_hot_targets = torch.zeros(
            *cls_targets.shape, self.num_class + 1,
            dtype=cls_preds.dtype, device=cls_targets.device
        )
        one_hot_targets.scatter_(-1, cls_targets.unsqueeze(-1).long(), 1.0)
        one_hot_targets = one_hot_targets[..., 1:]

        cls_loss = self.cls_loss_func(
            cls_preds.view(batch_size, -1, self.num_class),
            one_hot_targets,
            weights=cls_weights
        ).sum() / batch_size

        return cls_loss * self.model_cfg["loss_config"]["loss_weights"]["cls_weight"]

    def get_box_reg_layer_loss(self, pred_dicts):
        box_preds = pred_dicts["box_preds"]
        box_reg_targets = pred_dicts["box_reg_targets"]
        box_cls_labels = pred_dicts["box_cls_labels"]
        batch_size = box_preds.shape[0]

        positives = box_cls_labels > 0
        reg_weights = positives.float()
        pos_normalizer = torch.clamp(positives.sum(1, keepdim=True).float(), min=1.0)
        reg_weights /= pos_normalizer

        box_preds = box_preds.view(batch_size, -1, box_preds.shape[-1] // (1 if self.use_multihead else self.num_anchors_per_location))
        box_preds_sin, reg_targets_sin = self.add_sin_difference(box_preds, box_reg_targets)

        loc_loss = self.reg_loss_func(box_preds_sin, reg_targets_sin, weights=reg_weights).sum() / batch_size
        return loc_loss * self.model_cfg["loss_config"]["loss_weights"]["loc_weight"]

    def get_iou_reg_loss(self, pred_dicts):
        box_preds = pred_dicts["box_preds"]
        box_reg_targets = pred_dicts["box_reg_targets"]
        box_cls_labels = pred_dicts["box_cls_labels"]

        positives = box_cls_labels > 0
        if positives.sum() < 2:
            return torch.tensor(0.0, device=box_preds.device)

        box_preds = box_preds.view(box_preds.shape[0], -1, box_preds.shape[-1] // (1 if self.use_multihead else self.num_anchors_per_location))
        box_preds_pos = box_preds[positives].float()
        box_reg_targets_pos = box_reg_targets[positives].float()

        diou = self.bbox3d_iou_func(box_preds_pos, box_reg_targets_pos)
        if torch.isnan(diou).any():
            return torch.tensor(0.0, device=box_preds.device)

        return (1.0 - diou).mean()

    @staticmethod
    def add_sin_difference(boxes1, boxes2, dim=6):
        rad_pred = torch.sin(boxes1[..., dim:dim+1]) * torch.cos(boxes2[..., dim:dim+1])
        rad_gt = torch.cos(boxes1[..., dim:dim+1]) * torch.sin(boxes2[..., dim:dim+1])
        boxes1_new = torch.cat([boxes1[..., :dim], rad_pred, boxes1[..., dim+1:]], dim=-1)
        boxes2_new = torch.cat([boxes2[..., :dim], rad_gt, boxes2[..., dim+1:]], dim=-1)
        return boxes1_new, boxes2_new


# ========================= ??? DIoU =========================
def bbox3d_overlaps_diou(pred_boxes, gt_boxes, eps=1e-6):
    dist_sq = torch.pow(pred_boxes[:, 0:3] - gt_boxes[:, 0:3], 2).sum(-1)

    def get_min_max(boxes):
        min_xyz = boxes[:, 0:3] - 0.5 * boxes[:, 3:6]
        max_xyz = boxes[:, 0:3] + 0.5 * boxes[:, 3:6]
        return min_xyz, max_xyz

    p_min, p_max = get_min_max(pred_boxes)
    g_min, g_max = get_min_max(gt_boxes)

    inter_min = torch.max(p_min, g_min)
    inter_max = torch.min(p_max, g_max)
    inter_dims = torch.clamp(inter_max - inter_min, min=0)
    volume_inter = inter_dims[:, 0] * inter_dims[:, 1] * inter_dims[:, 2]

    volume_p = pred_boxes[:, 3] * pred_boxes[:, 4] * pred_boxes[:, 5]
    volume_g = gt_boxes[:, 3] * gt_boxes[:, 4] * gt_boxes[:, 5]
    volume_union = torch.clamp(volume_p + volume_g - volume_inter, min=eps)

    out_min = torch.min(p_min, g_min)
    out_max = torch.max(p_max, g_max)
    out_dims = torch.clamp(out_max - out_min, min=0)
    enclosing_diag_sq = (out_dims ** 2).sum(-1) + eps

    iou = volume_inter / volume_union
    diou = iou - (dist_sq / enclosing_diag_sq)
    return torch.clamp(diou, min=-1.0, max=1.0)
