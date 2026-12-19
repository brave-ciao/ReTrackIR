import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from lib.models.layers.head import build_box_head
from lib.models.ostrack.recovery import RecoverySpatialRefiner
from lib.models.ostrack.vit_ce import vit_base_patch16_224_ce, vit_large_patch16_224_ce
from lib.models.ostrack.vit_peft import vit_base_patch16_224
from lib.utils.box_ops import box_xyxy_to_cxcywh


def _center_template_tokens(tokens: torch.Tensor, template_len: int) -> torch.Tensor:
    template = tokens[:, :template_len, :]
    side = int(round(math.sqrt(template_len)))
    if side * side != template_len or side < 2:
        return template.mean(dim=1)

    template_map = template.view(template.shape[0], side, side, template.shape[-1])
    center_size = max(2, side // 2)
    start = (side - center_size) // 2
    center = template_map[:, start:start + center_size, start:start + center_size, :]
    return center.reshape(template.shape[0], -1, template.shape[-1]).mean(dim=1)


class TrackingStateHead(nn.Module):

    def __init__(self, token_dim: int = 768, projection_dim: int = 128):
        super().__init__()
        self.token_projection = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, projection_dim),
            nn.GELU(),
        )
        feature_dim = projection_dim * 2 + 10
        self.shared = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 96),
            nn.GELU(),
        )
        self.existence = nn.Linear(96, 1)
        self.tracking_quality = nn.Linear(96, 1)
        nn.init.constant_(self.existence.bias, 0.0)
        nn.init.constant_(self.tracking_quality.bias, -0.5)

    @staticmethod
    def _map_statistics(score_map: torch.Tensor) -> torch.Tensor:
        flat = score_map.flatten(1).clamp(1e-6, 1.0 - 1e-6)
        top_values = torch.topk(flat, k=min(2, flat.shape[1]), dim=1).values
        top1 = top_values[:, :1]
        top2 = top_values[:, 1:2] if top_values.shape[1] > 1 else top1
        probability = flat / flat.sum(dim=1, keepdim=True).clamp(min=1e-6)
        entropy = -(probability * probability.log()).sum(dim=1, keepdim=True)
        entropy = entropy / math.log(max(2, flat.shape[1]))
        return torch.cat([
            top1, top2, top1 - top2,
            flat.mean(dim=1, keepdim=True),
            flat.std(dim=1, keepdim=True, unbiased=False),
            entropy,
        ], dim=1)

    def forward(self, tokens: torch.Tensor, score_map: torch.Tensor,
                template_len: int, search_len: int):
        template_query = _center_template_tokens(tokens, template_len)
        search_tokens = tokens[:, template_len:template_len + search_len, :]

        projected_template = self.token_projection(template_query)
        projected_search = self.token_projection(search_tokens)
        normalized_template = F.normalize(projected_template, dim=1)
        normalized_search = F.normalize(projected_search, dim=2)
        similarity = torch.einsum("bd,bnd->bn", normalized_template, normalized_search)
        match_weight = torch.softmax(similarity * 8.0, dim=1)
        matched_search = torch.einsum("bn,bnd->bd", match_weight, projected_search)

        sim_top = torch.topk(similarity, k=min(2, similarity.shape[1]), dim=1).values
        sim_top1 = sim_top[:, :1]
        sim_top2 = sim_top[:, 1:2] if sim_top.shape[1] > 1 else sim_top1
        sim_stats = torch.cat([
            sim_top1, sim_top2, sim_top1 - sim_top2,
            similarity.mean(dim=1, keepdim=True),
        ], dim=1)
        stats = torch.cat([self._map_statistics(score_map), sim_stats], dim=1)
        features = self.shared(torch.cat([projected_template, matched_search, stats], dim=1))
        return (self.existence(features).squeeze(1),
                self.tracking_quality(features).squeeze(1))


def _centered_hann_2d(size: int) -> torch.Tensor:
    index = torch.arange(1, size + 1, dtype=torch.float32)
    window_1d = 0.5 * (1.0 - torch.cos((2.0 * math.pi / (size + 1)) * index))
    return window_1d.view(1, 1, size, 1) * window_1d.view(1, 1, 1, size)


class OSTrack(nn.Module):
    def __init__(self, transformer, box_head, aux_loss=False, head_type="CENTER",
                 recovery_window_influence=0.35,
                 detach_recovery_backbone=False, recovery_mid_layer=7):
        super().__init__()
        self.backbone = transformer
        self.box_head = box_head
        self.aux_loss = aux_loss
        self.head_type = head_type

        if head_type not in ("CORNER", "CENTER"):
            raise ValueError(f"Unsupported head type: {head_type}")
        self.feat_sz_s = int(box_head.feat_sz)
        self.feat_len_s = int(box_head.feat_sz ** 2)

        hidden_dim = int(transformer.embed_dim)
        self.recovery_refiner = RecoverySpatialRefiner(token_dim=hidden_dim)
        self.state_head = TrackingStateHead(token_dim=hidden_dim)
        self.recovery_mid_layer = int(recovery_mid_layer)
        self.register_buffer(
            "coarse_window",
            _centered_hann_2d(self.feat_sz_s),
            persistent=False,
        )
        influence = min(max(float(recovery_window_influence), 0.0), 1.0)
        self.register_buffer(
            "recovery_window",
            1.0 - influence + influence * self.coarse_window,
            persistent=False,
        )
        self.detach_recovery_backbone = bool(detach_recovery_backbone)

    @property
    def template_len(self) -> int:
        return int(self.backbone.pos_embed_z.shape[1])

    @property
    def search_len(self) -> int:
        return int(self.backbone.pos_embed_x.shape[1])

    def forward(
        self,
        template: torch.Tensor,
        search: torch.Tensor,
        search_bbox_xyxy=None,
        ce_template_mask=None,
        ce_keep_rate=None,
        return_last_attn=False,
        spatial_window=None,
        run_recovery_refiner=False,
        **kwargs,
    ):
        tokens, aux_dict = self.backbone(
            z=template,
            x=search,
            search_bbox_xyxy=search_bbox_xyxy,
            ce_template_mask=ce_template_mask,
            ce_keep_rate=ce_keep_rate,
            return_last_attn=return_last_attn,
        )

        final_tokens = tokens[-1] if isinstance(tokens, list) else tokens
        coarse_out = self.forward_head(final_tokens, None)
        coarse_boxes = coarse_out["pred_boxes"]

        refiner_base_boxes = coarse_boxes
        if self.head_type == "CENTER":
            if spatial_window is None and self.training:
                spatial_window = self.coarse_window
            if spatial_window is not None:
                window = spatial_window.to(
                    device=coarse_out["score_map"].device,
                    dtype=coarse_out["score_map"].dtype,
                )
                response = coarse_out["score_map"] * window
                refiner_base_boxes = self.box_head.cal_bbox(
                    response, coarse_out["size_map"], coarse_out["offset_map"]
                ).view(coarse_boxes.shape[0], -1, 4)

        existence_logit, tracking_quality_logit = self.state_head(
            tokens=final_tokens,
            score_map=coarse_out["score_map"],
            template_len=self.template_len,
            search_len=self.search_len,
        )

        out = dict(coarse_out)
        out["coarse_pred_boxes"] = coarse_boxes
        out["refiner_base_boxes"] = refiner_base_boxes
        out["pred_boxes"] = refiner_base_boxes
        out["existence_logit"] = existence_logit
        out["existence_prob"] = torch.sigmoid(existence_logit)
        out["presence_logit"] = existence_logit
        out["presence_prob"] = out["existence_prob"]
        out["tracking_quality_logit"] = tracking_quality_logit
        out["tracking_quality"] = torch.sigmoid(tracking_quality_logit)
        if run_recovery_refiner:
            intermediate = aux_dict.get("intermediate_features", {})
            mid_tokens = intermediate.get(self.recovery_mid_layer, None)
            recovery_tokens = final_tokens.detach() if self.detach_recovery_backbone else final_tokens
            if mid_tokens is not None and self.detach_recovery_backbone:
                mid_tokens = mid_tokens.detach()
            recovery = self.recovery_refiner(
                search_image=search,
                final_tokens=recovery_tokens,
                mid_tokens=mid_tokens,
                coarse_score_map=coarse_out["score_map"],
                coarse_size_map=coarse_out["size_map"],
                template_len=self.template_len,
                search_len=self.search_len,
            )
            out.update(recovery)
        out["backbone_feat"] = tokens
        out.update({k: v for k, v in aux_dict.items() if k != "intermediate_features"})
        return out

    def forward_head(self, cat_feature, gt_score_map=None):
        enc_opt = cat_feature[:, -self.feat_len_s:]
        opt = enc_opt.unsqueeze(-1).permute(0, 3, 2, 1).contiguous()
        batch_size, num_queries, channels, _ = opt.size()
        opt_feat = opt.view(-1, channels, self.feat_sz_s, self.feat_sz_s)

        if self.head_type == "CORNER":
            pred_box, score_map = self.box_head(opt_feat, True)
            output_coord = box_xyxy_to_cxcywh(pred_box).view(batch_size, num_queries, 4)
            return {"pred_boxes": output_coord, "score_map": score_map}

        score_map, bbox, size_map, offset_map = self.box_head(opt_feat, gt_score_map)
        return {
            "pred_boxes": bbox.view(batch_size, num_queries, 4),
            "score_map": score_map,
            "size_map": size_map,
            "offset_map": offset_map,
        }


def _load_ostrack_checkpoint(model: nn.Module, checkpoint_path: str):
    try:
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("net", checkpoint)
    state_dict = {
        key[7:] if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

    critical_prefixes = (
        "backbone.patch_embed",
        "backbone.blocks",
        "backbone.norm",
        "backbone.pos_embed_z",
        "backbone.pos_embed_x",
        "box_head",
    )
    critical_missing = [
        key for key in missing_keys if key.startswith(critical_prefixes)
    ]
    if critical_missing:
        raise RuntimeError(
            "Official OSTrack coarse weights were not fully loaded. "
            f"Critical missing keys: {critical_missing}"
        )

    print("Load pretrained OSTrack from:", checkpoint_path)
    print("Missing keys (expected for new heads):", missing_keys)
    print("Unexpected keys:", unexpected_keys)


def build_ostrack(cfg, training=True):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    pretrained_dir = os.path.join(current_dir, "pretrained_models")

    pretrain_file = str(cfg.MODEL.PRETRAIN_FILE).strip()
    if pretrain_file and not os.path.isabs(pretrain_file):
        pretrain_file = os.path.join(pretrained_dir, pretrain_file)
    use_full_ostrack_checkpoint = "OSTrack" in os.path.basename(pretrain_file)
    backbone_pretrained = ""
    if pretrain_file and not use_full_ostrack_checkpoint and training:
        backbone_pretrained = pretrain_file

    backbone_type = cfg.MODEL.BACKBONE.TYPE
    if backbone_type == "vit_base_patch16_224":
        backbone = vit_base_patch16_224(
            backbone_pretrained,
            drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
        )
        hidden_dim = backbone.embed_dim
        patch_start_index = 1
    elif backbone_type == "vit_base_patch16_224_ce":
        backbone = vit_base_patch16_224_ce(
            backbone_pretrained,
            drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
            ce_loc=cfg.MODEL.BACKBONE.CE_LOC,
            ce_keep_ratio=cfg.MODEL.BACKBONE.CE_KEEP_RATIO,
        )
        hidden_dim = backbone.embed_dim
        patch_start_index = 1
    elif backbone_type == "vit_large_patch16_224_ce":
        backbone = vit_large_patch16_224_ce(
            backbone_pretrained,
            drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
            ce_loc=cfg.MODEL.BACKBONE.CE_LOC,
            ce_keep_ratio=cfg.MODEL.BACKBONE.CE_KEEP_RATIO,
        )
        hidden_dim = backbone.embed_dim
        patch_start_index = 1
    else:
        raise NotImplementedError(backbone_type)

    backbone.finetune_track(cfg=cfg, patch_start_index=patch_start_index)

    box_head = build_box_head(cfg, hidden_dim)
    model = OSTrack(
        backbone,
        box_head,
        aux_loss=False,
        head_type=cfg.MODEL.HEAD.TYPE,
        recovery_window_influence=float(
            getattr(cfg.TRAIN, "RECOVERY_WINDOW_INFLUENCE", 0.35)
        ),
        detach_recovery_backbone=bool(
            getattr(cfg.TRAIN, "DETACH_RECOVERY_BACKBONE", False)
        ),
        recovery_mid_layer=int(getattr(cfg.TRAIN, "RECOVERY_MID_LAYER", 7)),
    )

    if pretrain_file and use_full_ostrack_checkpoint and training:
        if not os.path.isfile(pretrain_file):
            raise FileNotFoundError(
                "OSTrack pre-trained checkpoint was not found: "
                f"{pretrain_file}\n"
                "Download the matching non-CE OSTrack checkpoint and place it at "
                "the path configured by MODEL.PRETRAIN_FILE."
            )
        _load_ostrack_checkpoint(model, pretrain_file)

    return model
