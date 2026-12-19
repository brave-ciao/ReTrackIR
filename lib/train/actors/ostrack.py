import torch
import torch.nn.functional as F

from . import BaseActor
from lib.train.admin import multigpu
from lib.utils.box_ops import box_cxcywh_to_xyxy, box_iou, box_xywh_to_xyxy
from ...utils.ce_utils import adjust_keep_rate, generate_mask_cond
from ...utils.heapmap_utils import generate_heatmap


class OSTrackActor(BaseActor):

    def __init__(self, net, objective, loss_weight, settings, cfg=None):
        super().__init__(net, objective)
        self.loss_weight = loss_weight
        self.settings = settings
        self.bs = settings.batchsize
        self.cfg = cfg
        self.presence_weight = float(cfg.TRAIN.PRESENCE_WEIGHT)
        self.tracking_quality_weight = float(cfg.TRAIN.TRACK_QUALITY_WEIGHT)
        self.recovery_box_weight = float(cfg.TRAIN.RECOVERY_BOX_WEIGHT)
        self.recovery_heatmap_weight = float(cfg.TRAIN.RECOVERY_HEATMAP_WEIGHT)
        self.quality_weight = float(cfg.TRAIN.QUALITY_WEIGHT)
        self.rank_weight = float(cfg.TRAIN.RANK_WEIGHT)
        self.rank_topk = int(getattr(cfg.TRAIN, "RANK_TOPK", 8))
        self.rank_margin = float(getattr(cfg.TRAIN, "RANK_MARGIN", 0.20))
        self.rank_negative_heatmap_max = float(
            getattr(cfg.TRAIN, "RANK_NEGATIVE_HEATMAP_MAX", 0.05)
        )
        self.wrong_lock_rank_weight = float(
            getattr(cfg.TRAIN, "WRONG_LOCK_RANK_WEIGHT", 0.08)
        )
        self.wrong_lock_rank_margin = float(
            getattr(cfg.TRAIN, "WRONG_LOCK_RANK_MARGIN", 0.20)
        )

    def fix_bns(self):
        net = self.net.module if multigpu.is_multi_gpu(self.net) else self.net
        net.box_head.apply(self.fix_bn)

    @staticmethod
    def fix_bn(module):
        if "BatchNorm" in module.__class__.__name__:
            module.eval()

    def __call__(self, data, epoch=None):
        prediction = self.forward_pass(data)
        return self.compute_losses(prediction, data)

    @staticmethod
    def _batch_vector(data, key, batch_size, device, default):
        value = data.get(key, None)
        if value is None:
            return torch.full((batch_size,), float(default), device=device)
        value = torch.as_tensor(value, device=device, dtype=torch.float32).reshape(-1)
        if value.numel() == batch_size:
            return value
        if value.numel() % batch_size == 0:
            return value.view(-1, batch_size)[-1]
        raise ValueError(f"{key} has {value.numel()} values for batch {batch_size}")

    def forward_pass(self, data):
        assert len(data["template_images"]) == 1
        search_count = int(data["search_images"].shape[0])
        physical_batch = int(data["search_images"].shape[1])
        template_base = data["template_images"][0]
        template = template_base.unsqueeze(0).expand(
            search_count, -1, -1, -1, -1
        ).reshape(search_count * physical_batch, *template_base.shape[1:])
        search = data["search_images"].reshape(
            search_count * physical_batch, *data["search_images"].shape[2:]
        )

        box_mask_z = None
        ce_keep_rate = None
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            box_mask_z = generate_mask_cond(
                self.cfg,
                template.shape[0],
                template.device,
                data["template_anno"][0].repeat(search_count, 1),
            )
            ce_keep_rate = adjust_keep_rate(
                data["epoch"],
                warmup_epochs=self.cfg.TRAIN.CE_START_EPOCH,
                total_epochs=self.cfg.TRAIN.CE_START_EPOCH + self.cfg.TRAIN.CE_WARM_EPOCH,
                ITERS_PER_EPOCH=1,
                base_keep_rate=self.cfg.MODEL.BACKBONE.CE_KEEP_RATIO[0],
            )

        return self.net(
            template=template,
            search=search,
            search_bbox_xyxy=(
                data["search_bbox_xyxy"].reshape(-1, 4)
                if data.get("search_bbox_xyxy", None) is not None else None
            ),
            ce_template_mask=box_mask_z,
            ce_keep_rate=ce_keep_rate,
            return_last_attn=False,
            run_recovery_refiner=True,
        )

    def _box_losses(self, boxes_cxcywh, gt_bbox_xywh):
        num_queries = boxes_cxcywh.shape[1]
        pred_xyxy = box_cxcywh_to_xyxy(boxes_cxcywh).reshape(-1, 4)
        gt_xyxy = box_xywh_to_xyxy(gt_bbox_xywh)
        gt_xyxy = gt_xyxy[:, None].repeat(1, num_queries, 1).reshape(-1, 4)
        gt_xyxy = gt_xyxy.clamp(0.0, 1.0)
        giou_loss, iou = self.objective["giou"](pred_xyxy, gt_xyxy)
        l1_loss = self.objective["l1"](pred_xyxy, gt_xyxy)
        return giou_loss, l1_loss, iou

    @staticmethod
    def _per_sample_iou(boxes_cxcywh, gt_bbox_xywh):
        boxes = boxes_cxcywh[:, 0]
        pred_xyxy = box_cxcywh_to_xyxy(boxes).clamp(0.0, 1.0)
        gt_xyxy = box_xywh_to_xyxy(gt_bbox_xywh).clamp(0.0, 1.0)
        iou, _ = box_iou(pred_xyxy, gt_xyxy)
        return iou

    def _make_heatmaps(self, anno, positive_mask, stride, output_side):
        safe_anno = anno.clone()
        safe_anno[..., :2] = safe_anno[..., :2].clamp(0.0, 1.0)
        safe_anno[..., 2:] = safe_anno[..., 2:].clamp(1e-4, 1.0)
        flat = safe_anno.reshape(-1, 4)
        flat[~positive_mask] = torch.tensor(
            [0.45, 0.45, 0.10, 0.10], device=flat.device, dtype=flat.dtype
        )
        heatmaps = torch.stack(
            generate_heatmap(safe_anno, self.cfg.DATA.SEARCH.SIZE, stride), dim=0
        ).reshape(flat.shape[0], 1, output_side, output_side)
        heatmaps[~positive_mask] = 0.0
        return heatmaps

    def compute_losses(self, prediction, data, return_status=True):
        device = prediction["existence_logit"].device
        batch_size = prediction["existence_logit"].shape[0]
        search_count = int(data["search_images"].shape[0])
        physical_batch = int(data["search_images"].shape[1])
        if search_count * physical_batch != batch_size:
            raise ValueError(
                f"Search layout {search_count}x{physical_batch} does not match network batch {batch_size}"
            )

        visibility = self._batch_vector(data, "search_visible", batch_size, device, 1.0)
        recovery_flag = self._batch_vector(data, "recovery_train", batch_size, device, 0.0)
        wrong_lock_flag = self._batch_vector(data, "wrong_lock_train", batch_size, device, 0.0)
        positive_mask = visibility > 0.5
        recovery_mask = recovery_flag > 0.5
        recovery_positive_mask = recovery_mask & positive_mask
        negative_mask = ~positive_mask

        zero = prediction["existence_logit"].sum() * 0.0
        flat_gt = data["search_anno"].reshape(-1, 4).clamp(0.0, 1.0)

        coarse_giou = coarse_l1 = zero
        coarse_iou = torch.zeros(1, device=device)
        if positive_mask.any():
            coarse_giou, coarse_l1, coarse_iou = self._box_losses(
                prediction["coarse_pred_boxes"][positive_mask], flat_gt[positive_mask]
            )
        coarse_heatmaps = self._make_heatmaps(
            data["search_anno"], positive_mask,
            self.cfg.MODEL.BACKBONE.STRIDE,
            prediction["score_map"].shape[-1],
        )
        location_loss = self.objective["focal"](prediction["score_map"], coarse_heatmaps)

        existence_per_sample = F.binary_cross_entropy_with_logits(
            prediction["existence_logit"], visibility, reduction="none"
        )
        if positive_mask.any() and negative_mask.any():
            existence_loss = 0.5 * (
                existence_per_sample[positive_mask].mean()
                + existence_per_sample[negative_mask].mean()
            )
        else:
            existence_loss = existence_per_sample.mean()
        coarse_quality_target = torch.zeros(batch_size, device=device)
        if positive_mask.any():
            coarse_quality_target[positive_mask] = self._per_sample_iou(
                prediction["refiner_base_boxes"][positive_mask].detach(),
                flat_gt[positive_mask],
            ).detach()
        tracking_quality_loss = F.binary_cross_entropy_with_logits(
            prediction["tracking_quality_logit"], coarse_quality_target
        )

        wrong_lock_positive = (wrong_lock_flag > 0.5) & positive_mask & ~recovery_mask

        recovery_giou = recovery_l1 = recovery_heatmap = quality_loss = rank_loss = zero
        wrong_lock_rank_loss = zero
        recovery_iou = torch.zeros(1, device=device)
        recovery_quality_target = torch.zeros(batch_size, device=device)
        if recovery_positive_mask.any():
            recovery_gt = flat_gt[recovery_positive_mask]
            recovery_giou, recovery_l1, recovery_iou = self._box_losses(
                prediction["recovery_boxes"][recovery_positive_mask], recovery_gt
            )
            recovery_quality_target[recovery_positive_mask] = self._per_sample_iou(
                prediction["recovery_boxes"][recovery_positive_mask].detach(),
                recovery_gt,
            ).detach()

        if recovery_mask.any():
            recovery_side = prediction["recovery_response"].shape[-1]
            recovery_stride = max(1, int(round(self.cfg.DATA.SEARCH.SIZE / recovery_side)))
            recovery_heatmaps = self._make_heatmaps(
                data["search_anno"], recovery_positive_mask,
                recovery_stride, recovery_side,
            )
            recovery_heatmap = self.objective["focal"](
                prediction["recovery_response"][recovery_mask],
                recovery_heatmaps[recovery_mask],
            )
            scalar_quality = F.binary_cross_entropy_with_logits(
                prediction["recovery_quality_logit"][recovery_mask],
                recovery_quality_target[recovery_mask],
            )
            dense_quality_target = recovery_heatmaps.to(
                prediction["recovery_quality_map_logits"].dtype
            )
            dense_quality = F.binary_cross_entropy_with_logits(
                prediction["recovery_quality_map_logits"][recovery_mask],
                dense_quality_target[recovery_mask],
            )
            quality_loss = scalar_quality + 0.20 * dense_quality

            if recovery_positive_mask.any() and self.rank_weight > 0.0:
                q_logits = prediction["recovery_quality_map_logits"][recovery_positive_mask]
                r_logits = prediction["recovery_response_logits"][recovery_positive_mask]
                gt_hm = recovery_heatmaps[recovery_positive_mask]
                rank_logits = 0.6153846 * q_logits + 0.3846154 * r_logits
                flat_rank = rank_logits.flatten(1)
                flat_hm = gt_hm.flatten(1)
                positive_index = flat_hm.argmax(dim=1, keepdim=True)
                positive_logit = flat_rank.gather(1, positive_index)

                negative_mask_rank = flat_hm <= self.rank_negative_heatmap_max
                masked_negative = flat_rank.masked_fill(~negative_mask_rank, -1e4)
                k = max(1, min(self.rank_topk, masked_negative.shape[1] - 1))
                hard_negative = torch.topk(masked_negative, k=k, dim=1).values
                valid_negative = hard_negative > -1e3
                pairwise = F.softplus(
                    hard_negative - positive_logit + self.rank_margin
                )
                if valid_negative.any():
                    rank_loss = pairwise[valid_negative].mean()

        if wrong_lock_positive.any() and self.wrong_lock_rank_weight > 0.0:
            wl_side = prediction["recovery_response_logits"].shape[-1]
            wl_stride = max(1, int(round(self.cfg.DATA.SEARCH.SIZE / wl_side)))
            wl_heatmaps = self._make_heatmaps(
                data["search_anno"], positive_mask, wl_stride, wl_side
            )
            q_logits = prediction["recovery_quality_map_logits"][wrong_lock_positive]
            r_logits = prediction["recovery_response_logits"][wrong_lock_positive]
            gt_hm = wl_heatmaps[wrong_lock_positive]
            rank_logits = 0.6153846 * q_logits + 0.3846154 * r_logits
            flat_rank = rank_logits.flatten(1)
            flat_hm = gt_hm.flatten(1)
            positive_index = flat_hm.argmax(dim=1, keepdim=True)
            positive_logit = flat_rank.gather(1, positive_index)
            negative_mask_rank = flat_hm <= self.rank_negative_heatmap_max
            masked_negative = flat_rank.masked_fill(~negative_mask_rank, -1e4)
            k = max(1, min(self.rank_topk, masked_negative.shape[1] - 1))
            hard_negative = torch.topk(masked_negative, k=k, dim=1).values
            valid_negative = hard_negative > -1e3
            pairwise = F.softplus(
                hard_negative - positive_logit + self.wrong_lock_rank_margin
            )
            if valid_negative.any():
                wrong_lock_rank_loss = pairwise[valid_negative].mean()

        coarse_loss = (
            self.loss_weight["giou"] * coarse_giou
            + self.loss_weight["l1"] * coarse_l1
            + self.loss_weight["focal"] * location_loss
        )
        recovery_box_loss = (
            self.loss_weight["giou"] * recovery_giou
            + self.loss_weight["l1"] * recovery_l1
        )
        total_loss = (
            coarse_loss
            + self.presence_weight * existence_loss
            + self.tracking_quality_weight * tracking_quality_loss
            + self.recovery_box_weight * recovery_box_loss
            + self.recovery_heatmap_weight * recovery_heatmap
            + self.quality_weight * quality_loss
            + self.rank_weight * rank_loss
            + self.wrong_lock_rank_weight * wrong_lock_rank_loss
        )
        if not return_status:
            return total_loss

        with torch.no_grad():
            existence_prob = prediction["existence_prob"]
            tracking_quality = prediction["tracking_quality"]
            existence_accuracy = (
                (existence_prob >= 0.5).float() == visibility
            ).float().mean()
            positive_exist = existence_prob[positive_mask].mean() if positive_mask.any() else zero
            negative_exist = existence_prob[negative_mask].mean() if negative_mask.any() else zero
            quality_mae = (tracking_quality - coarse_quality_target).abs().mean()
            recovery_pred_q = (
                prediction["recovery_quality"][recovery_mask].mean()
                if recovery_mask.any() else zero
            )

        status = {
            "Loss/total": total_loss.item(),
            "Loss/coarse_giou": coarse_giou.item(),
            "Loss/coarse_l1": coarse_l1.item(),
            "Loss/location": location_loss.item(),
            "Loss/existence": existence_loss.item(),
            "Loss/tracking_quality": tracking_quality_loss.item(),
            "Loss/recovery_giou": recovery_giou.item(),
            "Loss/recovery_l1": recovery_l1.item(),
            "Loss/recovery_heatmap": recovery_heatmap.item(),
            "Loss/recovery_quality": quality_loss.item(),
            "Loss/recovery_rank": rank_loss.item(),
            "Loss/wrong_lock_rank": wrong_lock_rank_loss.item(),
            "IoU/coarse": coarse_iou.detach().mean().item(),
            "IoU/recovery": recovery_iou.detach().mean().item(),
            "Coarse/positive_count": float(positive_mask.sum().item()),
            "State/existence_accuracy": existence_accuracy.item(),
            "State/existence_positive": positive_exist.item(),
            "State/existence_negative": negative_exist.item(),
            "State/quality_mae": quality_mae.item(),
            "State/quality_target": coarse_quality_target.mean().item(),
            "State/quality_pred": tracking_quality.mean().item(),
            "Recovery/count": float(recovery_mask.sum().item()),
            "Recovery/positive_count": float(recovery_positive_mask.sum().item()),
            "Recovery/predicted_quality": recovery_pred_q.item(),
            "Recovery/negative_count": float((recovery_mask & ~positive_mask).sum().item()),
            "WrongLock/count": float((wrong_lock_flag > 0.5).sum().item()),
        }
        return total_loss, status
