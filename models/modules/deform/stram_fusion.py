# -*- coding: utf-8 -*-

import os
import math
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torchvision.utils import save_image

try:
    from mamba_ssm.modules.mamba_simple import Mamba
except ImportError:  # the training tree carried a local copy of the package
    from mamba.mamba_ssm.modules.mamba_simple import Mamba
from models.modules.deform.field_predictor import FieldPredictor
from models.modules.deform.offset_generator import OffsetGenerator
from models.modules.compressor.naive_compress import NaiveCompressor as compressor


class HistoryTemporalMamba(nn.Module):
    """History Temporal Mamba - models temporal dynamics across historical frames"""
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(d_model=dim, d_state=16, d_conv=3, expand=2)

    def forward(self, x):
        F, C, H, W = x.shape
        if F == 0 or H == 0 or W == 0:
            return x
        x = rearrange(x, "f c h w -> (h w) f c")
        x = self.mamba(self.norm(x))
        return rearrange(x, "(h w) f c -> f c h w", h=H, w=W)


class CrossAgentMambaFusion(nn.Module):
    """Cross-Agent Mamba Fusion - models inter-agent dependencies (CollaMamba)"""
    def __init__(self, dim, max_cav):
        super().__init__()
        self.max_cav = max_cav
        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(d_model=dim, d_state=16, d_conv=3, expand=2)
        self.proj = nn.Sequential(
            nn.Conv2d(dim * max_cav, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(True)
        )

    def forward(self, x):
        B, N, C, H, W = x.shape
        x_pool = x.mean(dim=[3, 4])
        x_pool = self.mamba(self.norm(x_pool))
        x_pool = x_pool.view(B, N, C, 1, 1)
        x = x * x_pool
        x = rearrange(x, "b n c h w -> b (n c) h w")
        return self.proj(x)


class SpatialEnhanceDCN(nn.Module):
    """Spatial Enhancement Module - Multi-scale feature extraction"""
    def __init__(self, dim):
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(dim, dim, (3, 5), padding=(1, 2), groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(dim, dim, (5, 3), padding=(2, 1), groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(dim * 3, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(),
        )
        nn.init.dirac_(self.fuse[0].weight)

    def forward(self, x):
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        out = self.fuse(torch.cat([x1, x2, x3], dim=1))
        return x + out


class STRAMFusion(nn.Module):
    def __init__(self, cfg, log_dir=None):
        super().__init__()
        self.cfg = cfg
        self.log_dir = log_dir

        # Frame configuration
        self.ego_frame = cfg["dataset"]["frame_his"]
        self.cav_frame = cfg["dataset"]["cav_frame_his"]
        self.max_cav = cfg["train_params"]["max_cav"]

        if cfg["dataset"]["merge_pcd_first"]:
            self.ego_frame = 1

        # Feature dimension
        if "downsample" in cfg["model"]["backbone"]:
            self.deform_dim = cfg["model"]["backbone"]["downsample"]
        else:
            self.deform_dim = sum(cfg["model"]["backbone"]["num_upsample_filters"])

        # 2D Positional Encoding (Learnable)
        grid_size = cfg['voxelization']['grid_size']
        stride = cfg['model']['deform']['input_stride'][0]
        self.feat_h = grid_size[0] // stride
        self.feat_w = grid_size[1] // stride
        
        self.pos_emb = nn.Parameter(torch.zeros(1, self.deform_dim, self.feat_h, self.feat_w))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

        if not self.cfg["model"]["reader"]["timestamp"]:
            self.tfn_layer = nn.Sequential(
                nn.Conv2d(self.deform_dim * 2, self.deform_dim, 1),
                nn.BatchNorm2d(self.deform_dim),
                nn.ReLU(),
                nn.Conv2d(self.deform_dim, self.deform_dim, 1),
                nn.BatchNorm2d(self.deform_dim),
                nn.ReLU(),
            )

        self.compression = False
        if "compression" in cfg["model"] and cfg["model"]["compression"] > 0:
            self.compression = True
            input_dim = cfg["model"]["backbone"]["resnet"]["ds_num_filters"][-1]
            self.naive_compressor = compressor(input_dim, cfg)

        # Field prediction and offset generation
        self.field_predictor = FieldPredictor(cfg)
        self.offset_generator = OffsetGenerator(
            cfg, in_ch=cfg["model"]["deform"]["field_dim"]
        )
        self.offset_head = cfg["model"]["deform"]["offset"]["heads"]
        self.offset_kernel = cfg["model"]["deform"]["offset"]["kernel"][0]

        # Lightweight Communication Mask
        mask_in_dim = self.deform_dim * 2
        self.mask_encoder = nn.Sequential(
            nn.Conv2d(mask_in_dim, self.deform_dim // 2, 3, padding=1),
            nn.GroupNorm(1, self.deform_dim // 2),
            nn.GELU(),
            nn.Conv2d(self.deform_dim // 2, 1, 3, padding=1),
            nn.Sigmoid()
        )
        nn.init.constant_(self.mask_encoder[-2].bias, -0.6)

        # History Temporal Mamba
        self.history_mamba = HistoryTemporalMamba(self.deform_dim)

    
        # Cross-Agent Mamba Fusion
        self.agent_fusion = CrossAgentMambaFusion(self.deform_dim, self.max_cav)

        # Two-layer 3x3 convolutional fusion for progressive ablation studies.
        self.conv_fusion = nn.Sequential(
            nn.Conv2d(self.deform_dim * self.max_cav, self.deform_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.deform_dim),
            nn.ReLU(),
            nn.Conv2d(self.deform_dim, self.deform_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.deform_dim),
            nn.ReLU(),
        )
        
        # Local convolution
        self.local_conv = nn.Conv2d(self.deform_dim, self.deform_dim, 3, padding=1, groups=self.deform_dim, bias=False)
        nn.init.dirac_(self.local_conv.weight)

        self.spatial_enhance = SpatialEnhanceDCN(self.deform_dim)

        self.mapping = nn.Sequential(
            nn.Conv2d(self.deform_dim, cfg["model"]["deform"]["mapping_dim"], 1, bias=False),
            nn.BatchNorm2d(cfg["model"]["deform"]["mapping_dim"]),
            nn.ReLU(),
        )

        # Ablation mode check (compatible with both 'ablation_mode' and 'ablation')
        ablation_mode = self.cfg["model"]["deform"].get(
            "ablation_mode",
            self.cfg["model"]["deform"].get("ablation", None)
        )
        if ablation_mode == "wo_aux":
             print(f"\n[ABLA] wo_aux", flush=True)
        elif ablation_mode == "wo_lpsta":
             print(f"\n[ABLA] lpsta", flush=True)
        elif ablation_mode == "full_fusion":
             print(f"\n[ABLA] FULL FUSION MODE: alpha=1.0 (naive full fusion baseline)", flush=True)
        elif ablation_mode == "wo_psta":
             print(f"\n[ABLA] w/o PSTA MODE: disabled flow prediction and feature warping", flush=True)
        elif ablation_mode == "wo_drs":
             print(f"\n[ABLA] w/o DRS MODE: parameter-free mean fusion (0.5 * (x_raw + x_align))", flush=True)
        elif ablation_mode is None or ablation_mode == "None":
             print(f"\n[ABLA] baseline (delay-aware fusion)", flush=True)
    def _get_flow_warm(self, epoch):
        return min(1.0, epoch / 15.0)

    def trajectory_align_strong(self, x, flow, epoch=0):
        max_flow = 1.5 if epoch < 15 else 3.0
        flow = torch.clamp(flow, -max_flow, max_flow)

        B, C, H, W = x.shape
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, H, device=x.device),
            torch.linspace(-1.0, 1.0, W, device=x.device),
            indexing='ij'
        )
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
        flow_norm = torch.stack([flow[:, 0] / (W * 0.5), flow[:, 1] / (H * 0.5)], dim=-1)

        return F.grid_sample(
            x, grid + flow_norm,
            mode='bilinear', padding_mode='border', align_corners=True
        )

    def forward(self, x, data_dict, lidar, epoch=0, batch_idx=0):
        # 1. Regroup features by agent (with History Temporal Mamba)
        x = self.regroup(x, data_dict, lidar["voxel_coords"])
        x = self.communicate(x)

        B, N, C, H, W = x.shape
        x = rearrange(x, "b n c h w -> (b n) c h w")
        BN = x.shape[0]

        # 2. Trajectory-guided feature alignment (PSTA)
        ablation_mode = self.cfg["model"]["deform"].get(
            "ablation_mode",
            self.cfg["model"]["deform"].get("ablation", None)
        )
        progressive_conv_modes = ("prog_conv", "prog_htm", "prog_htm_psta", "prog_htm_psta_drs")
        psta_disabled_modes = ("wo_psta", "prog_conv", "prog_htm")
        drs_disabled_modes = ("wo_drs", "prog_conv", "prog_htm", "prog_htm_psta")
        local_disabled_modes = progressive_conv_modes
        loss_lpsta_disabled_modes = ("wo_lpsta", "wo_aux", "wo_psta", "prog_conv", "prog_htm")
        loss_ldrs_disabled_modes = ("wo_ldrs", "wo_aux", "wo_drs", "prog_conv", "prog_htm", "prog_htm_psta")
        
        x_raw = x
        
        if ablation_mode in psta_disabled_modes:
            x_traj = torch.zeros(
                BN,
                self.cfg["model"]["deform"]["field_dim"],
                H,
                W,
                device=x.device,
                dtype=x.dtype,
            )
            x_offset = torch.zeros(
                BN,
                self.offset_head * 2 * self.offset_kernel ** 2,
                H,
                W,
                device=x.device,
                dtype=x.dtype,
            )
            flow = torch.zeros(BN, 2, H, W, device=x.device, dtype=x.dtype)
            x_align = x
        else:
            x_traj = self.field_predictor(x)
            x_offset = self.offset_generator(x_traj)
            flow = x_offset.view(BN, self.offset_head, 2, self.offset_kernel ** 2, H, W)
            k = self.offset_kernel
            weights = torch.exp(-torch.arange(k*k, device=x_offset.device).float() / (k*k/4))
            weights = weights.view(1, 1, 1, -1, 1, 1)
            flow = (flow * weights).sum(dim=3) / weights.sum(dim=3)
            
            flow = flow.mean(dim=1)
            flow = flow * self._get_flow_warm(epoch)

            x_align = self.trajectory_align_strong(x, flow, epoch)

        ablation_mode = self.cfg["model"]["deform"].get(
            "ablation_mode",
            self.cfg["model"]["deform"].get("ablation", None)
        )
        
        if batch_idx == 0 and epoch == 0:
            print("=" * 60)
            print("[Ablation mode]:", ablation_mode)
            if ablation_mode in drs_disabled_modes:
                print("[DRS enabled]: False")
                print("[Fusion]: aligned-only if prog_htm_psta else 0.5 * (x_raw + x_align)")
                print("[L_DRS enabled]: False")
            else:
                print("[DRS enabled]: True")
                print("[Fusion]: delay-aware adaptive residual fusion")
                print("[L_DRS enabled]:", ablation_mode not in loss_ldrs_disabled_modes)
            print("=" * 60)
        
        if ablation_mode == "prog_htm_psta":
            # Progressive study: HTM + PSTA + plain Conv fusion, without DRS.
            x_fused = x_align
            mask = None
            alpha = None
        elif ablation_mode in drs_disabled_modes:
            x_fused = 0.5 * (x + x_align)
            mask = None
            alpha = None
        else:
            mask_input = torch.cat([x, x_align], dim=1)
            mask = self.mask_encoder(mask_input)
            
            delays = data_dict.get("time_delays", torch.zeros(B, self.max_cav, device=x.device))
            if isinstance(delays, list):
                delays = torch.tensor([d + [0]*(self.max_cav-len(d)) for d in delays], device=x.device)
            delay_norm = torch.clamp(delays[:, :N] / 400.0, 0, 1)

            fusion_ramp = min(1.0, epoch / 15.0)
            
            if ablation_mode == 'full_fusion':
                alpha = torch.ones_like(mask) * fusion_ramp
            elif ablation_mode == 'fixed_alpha':
                alpha = 0.2 * fusion_ramp * mask
            elif ablation_mode in ('fixed_fusion'):
                alpha = torch.ones_like(mask) * (0.05 * fusion_ramp)
            else:
                delay_weight = torch.exp(-2.0 * delay_norm)
                alpha_max = 0.05 + 0.30 * (1 - delay_weight)
                alpha = alpha_max.view(B * N, 1, 1, 1) * fusion_ramp * mask
            
            x_fused = (1 - alpha) * x + alpha * x_align
        
        x = x_fused
        
        # Auxiliary loss
        aux_loss = 0.0
        if self.training:
            # LPSTA: Flow smoothness + zero constraint (for trajectory alignment)
            if ablation_mode in loss_lpsta_disabled_modes:
                loss_smooth = x.new_tensor(0.0)
                loss_flow_zero = x.new_tensor(0.0)
            else:
                loss_smooth = (F.l1_loss(flow[:, :, 1:], flow[:, :, :-1]) + 
                              F.l1_loss(flow[:, :, :, 1:], flow[:, :, :, :-1]))
                
                delays = data_dict.get("time_delays", torch.zeros(B, self.max_cav, device=x.device))
                if isinstance(delays, list):
                    delays = torch.tensor([d + [0]*(self.max_cav-len(d)) for d in delays], device=x.device)
                delay_norm = torch.clamp(delays[:, :N] / 400.0, 0, 1)
                zero_mask = (delay_norm.reshape(-1, 1, 1, 1) < 1e-6).float()
                loss_flow_zero = torch.abs(flow * zero_mask).mean()
            
            LPSTA = loss_smooth + loss_flow_zero
            
            # LDRS: Mask stability + sparsity (for delay-aware receiver-side masking)
            if ablation_mode in loss_ldrs_disabled_modes:
                LDRS = x.new_tensor(0.0)
            else:
                loss_mask_stable = torch.abs(mask.mean() - 0.24) + torch.mean(torch.relu(0.15 - mask))
                loss_mask_sparse = torch.mean(torch.relu(mask - 0.6))
                LDRS = loss_mask_stable + loss_mask_sparse
            
            # Auxiliary loss: module/loss ablations only zero the selected terms.
            r_aux = min(1.0, (epoch + 1) / 15.0)
            aux_loss = 0.05 * r_aux * (LPSTA + LDRS)
        # Monitoring
        if self.training and batch_idx % 500 == 0:
            with torch.no_grad():
                align_diff = (x_align - x).abs().mean().item()
                out_of_bound = (flow.abs() > 1.0).float().mean().item() * 100
                flow_mag = flow.abs().mean().item()
                
                print(f"\n[Epoch {epoch}] Feature Alignment Stats:")
                print(f"  Align diff: {align_diff:.4f}")
                
                if mask is not None:
                    mask_mean = mask.mean().item()
                    mask_std = mask.std().item()
                    mask_high = (mask > 0.8).float().mean().item() * 100
                    mask_low = (mask < 0.2).float().mean().item() * 100
                    comm_ratio = (mask > 0.5).float().mean().item() * 100
                    bandwidth_saved = (1 - mask_mean) * 100
                    
                    print(f"  Mask mean: {mask_mean:.4f}, std: {mask_std:.4f}")
                    print(f"  Mask dist: >0.8: {mask_high:.1f}%, <0.2: {mask_low:.1f}%")
                    print(f"  [COMM] Transmission ratio: {comm_ratio:.1f}%, Bandwidth saved: {bandwidth_saved:.1f}%")
                else:
                    print(f"  [DRS] w/o DRS mode: mean fusion")
                
                print(f"  Flow mag: {flow_mag:.4f}")
                print(f"  Flow Out-of-Bound: {out_of_bound:.2f}%")
                print(f"  Total aux_loss: {aux_loss:.4f}")

        # Visualization (every 3 epochs during training, or always during eval)
        vis_batch_ids = [450]
    
        should_visualize = False
        if self.training:
            if batch_idx in vis_batch_ids and epoch % 3 == 0:
                should_visualize = True
        else:
            if batch_idx in vis_batch_ids[:10]:
                should_visualize = True
        
        if should_visualize:
            with torch.no_grad():
                vis_dir = os.path.join(self.log_dir, f"vis_epoch{epoch}_batch{batch_idx}") if self.log_dir else f"logs/vis_epoch{epoch}_batch{batch_idx}"
                os.makedirs(vis_dir, exist_ok=True)
                
                x_vis = x[0:1].detach().cpu().float()
                x_align_vis = x_align[0:1].detach().cpu().float()
                
                x_mean = x_vis.mean(dim=1, keepdim=True)
                x_align_mean = x_align_vis.mean(dim=1, keepdim=True)
                
                x_norm = (x_mean - x_mean.min()) / (x_mean.max() - x_mean.min() + 1e-8)
                x_align_norm = (x_align_mean - x_align_mean.min()) / (x_align_mean.max() - x_align_mean.min() + 1e-8)
                
                flow_mag = flow[0:1].detach().cpu().float().pow(2).sum(dim=1, keepdim=True).sqrt()
                flow_norm = (flow_mag - flow_mag.min()) / (flow_mag.max() - flow_mag.min() + 1e-8)
                
                save_image(x_norm, f"{vis_dir}/x_raw.png")
                save_image(x_align_norm, f"{vis_dir}/x_aligned.png")
                save_image(flow_norm, f"{vis_dir}/flow_field.png")
                
                if mask is not None:
                    mask_vis = mask[0:1].detach().cpu().float()
                    mask_norm = mask_vis
                    save_image(mask_norm, f"{vis_dir}/mask.png")
                    grid = torch.cat([x_norm, x_align_norm, flow_norm, mask_norm], dim=0)
                else:
                    grid = torch.cat([x_norm, x_align_norm, flow_norm], dim=0)
                
                save_image(grid, f"{vis_dir}/combined.png", nrow=2)
                
                print(f"\n[VIS] Saved visualization to {vis_dir}/")

        # Local BEV refinement is disabled in progressive Conv-fusion baselines.
        if ablation_mode not in local_disabled_modes:
            x = x + self.local_conv(x)
            x = self.spatial_enhance(x)

        # Cross-agent fusion: CMF for STRAM, plain Conv fusion for progressive baselines.
        x = rearrange(x, "(b n) c h w -> b n c h w", b=B, n=N)
        pad = self.max_cav - N
        if pad > 0:
            x = torch.cat([x, torch.zeros(B, pad, C, H, W).type_as(x)], dim=1)

        if ablation_mode in progressive_conv_modes:
            x = rearrange(x, "b n c h w -> b (n c) h w")
            x = self.conv_fusion(x)
        else:
            x = self.agent_fusion(x)
        x = self.mapping(x)

        intermediate = {
            "x_raw": x_raw.detach().float().cpu() if x_raw is not None else None,
            "x_align": x_align.detach().float().cpu() if x_align is not None else None,
            "x_fused": x_fused.detach().float().cpu() if x_fused is not None else None,
            "flow": flow.detach().float().cpu() if flow is not None else None,
        }
        
        if ablation_mode == "wo_drs":
            alpha_wo = torch.full_like(x_raw[:, :1], 0.5).detach().float().cpu()
            intermediate.update({
                "mask": None,
                "alpha": alpha_wo,
                "injected_residual": (0.5 * (x_align - x_raw)).detach().float().cpu(),
            })
        else:
            if mask is not None and alpha is not None:
                intermediate.update({
                    "mask": mask.detach().float().cpu(),
                    "alpha": alpha.detach().float().cpu(),
                    "injected_residual": (alpha * (x_align - x_raw)).detach().float().cpu(),
                })
            else:
                intermediate.update({
                    "mask": None,
                    "alpha": None,
                    "injected_residual": None,
                })
        
        return x, x_traj, x_offset, aux_loss, intermediate

    def communicate(self, x):
        if self.compression:
            x = self.naive_compressor(x)
        _, c, h, w = x.shape
        x = x.reshape(self.max_cav, -1, c, h, w).transpose(0, 1)
        return x

    def _regroup(self, x, record_len):
        cum_sum_len = torch.cumsum(record_len, dim=0)
        return torch.tensor_split(x, cum_sum_len[:-1].cpu())

    def regroup(self, features, data_dict, coords=None):
        delay = data_dict["time_delays"]
        record_len = data_dict["record_len"]

        if not self.cfg["model"]["reader"]["timestamp"]:
            features = self.get_temporal_features(features, delay, record_len, coords)
            features = self.tfn_layer(features)

        features_ = self._regroup(features, record_len)
        ego_features, cav_features = [], []
        ablation_mode = self.cfg["model"]["deform"].get(
            "ablation_mode",
            self.cfg["model"]["deform"].get("ablation", None)
        )
        for feature in features_:
            if ablation_mode != "prog_conv":
                feature = self.history_mamba(feature)
            
            ego_features.append(feature[: self.ego_frame].sum(0, keepdim=True))
            cav_features.append(feature[self.ego_frame:].sum(0, keepdim=True))

        return torch.cat((torch.cat(ego_features), torch.cat(cav_features)), dim=0)

    def get_temporal_features(self, features, delay, record_len, coords):
        with torch.no_grad():
            one_batch = self.ego_frame + self.cav_frame * (self.max_cav - 1)
            raw_batch_size = len(record_len)

            a_ = torch.linspace(0, self.ego_frame - 1, self.ego_frame).type_as(features)
            b_ = torch.linspace(0, self.cav_frame - 1, self.cav_frame).type_as(features)
            c_ = torch.zeros((raw_batch_size, one_batch)).type_as(features)

            for batch in range(raw_batch_size):
                c_[batch][: self.ego_frame] = a_ + delay[batch][0]
                for i in range(1, len(delay[batch])):
                    c_[batch, self.ego_frame + (i-1)*self.cav_frame : self.ego_frame + i*self.cav_frame] = b_ + delay[batch][i]

            c_ = c_.reshape(-1, 1).repeat(1, self.deform_dim)
            i = torch.linspace(0, self.deform_dim - 1, self.deform_dim).type_as(features)
            emb = c_ / (8 ** (2 * i / self.deform_dim))
            semb, cemb = torch.sin(emb), torch.cos(emb)
            for i in range(self.deform_dim):
                c_[:, i] = semb[:, i] if i % 2 == 0 else cemb[:, i]

            c_ = c_.reshape(raw_batch_size, one_batch, -1, 1, 1).repeat(
                1, 1, 1, features.shape[-2], features.shape[-1]
            )

            c_final = [c_[b][: record_len[b]] for b in range(len(record_len))]
            c_ = torch.cat(c_final, dim=0)

            if coords is not None:
                b, c, h, w = c_.shape
                mask = torch.zeros((b, h, w)).type_as(features)
                stride = self.cfg["model"]["deform"]["input_stride"][0]
                coords_copy = coords.clone()
                coords_copy[:, 2:] = coords_copy[:, 2:] // stride
                mask[coords_copy[:, 0], coords_copy[:, 2], coords_copy[:, 3]] = 1
                c_ = c_ * mask.unsqueeze(1)

        return torch.cat([features, c_], dim=1)
