import math
import os
from typing import Dict, List, Sequence

import cv2
import numpy as np
import torch

from lib.models.ostrack import build_ostrack
from lib.test.tracker.basetracker import BaseTracker
from lib.test.tracker.data_utils import Preprocessor
from lib.test.utils.hann import hann2d
from lib.train.data.processing_utils import sample_target
from lib.utils.box_ops import clip_box
from lib.utils.ce_utils import generate_mask_cond


class OSTrack(BaseTracker):
    def __init__(self, params, dataset_name):
        super().__init__(params)
        self.cfg = params.cfg
        self.dataset_name = dataset_name

        network = build_ostrack(self.cfg, training=False)
        try:
            checkpoint = torch.load(self.params.checkpoint, map_location="cpu", weights_only=False)
        except TypeError:
            checkpoint = torch.load(self.params.checkpoint, map_location="cpu")
        state_dict = checkpoint.get("net", checkpoint)
        state_dict = {
            key[7:] if key.startswith("module.") else key: value
            for key, value in state_dict.items()
        }
        state_dict.pop("state_head.wrong_lock.weight", None)
        state_dict.pop("state_head.wrong_lock.bias", None)
        missing, unexpected = network.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                "Training/testing structures differ. "
                f"missing={missing}, unexpected={unexpected}"
            )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.network = network.to(self.device).eval()
        self.preprocessor = Preprocessor()
        print("Test checkpoint:", self.params.checkpoint)

        self.feat_sz = int(self.network.box_head.feat_sz)
        self.output_window = hann2d(
            torch.tensor([self.feat_sz, self.feat_sz]).long(), centered=True
        ).to(self.device)

        self.ablation_mode = str(self.cfg.TEST.ABLATION_MODE).strip().upper()
        if self.ablation_mode not in {"MAIN", "COARSE"}:
            raise ValueError("TEST.ABLATION_MODE must be MAIN or COARSE")
        self.track_mode = str(self.cfg.TEST.TRACK_MODE).strip().upper()
        if self.track_mode not in {"LONG", "SHORT"}:
            raise ValueError("TEST.TRACK_MODE must be LONG or SHORT")
        self.use_state_recovery = self.ablation_mode == "MAIN"

        self.presence_threshold = float(self.cfg.TEST.PRESENCE_THRESHOLD)
        self.track_quality_threshold = float(self.cfg.TEST.TRACK_QUALITY_THRESHOLD)
        self.normal_reliability_threshold = float(self.cfg.TEST.NORMAL_RELIABILITY_THRESHOLD)
        self.lost_trigger = max(1, int(self.cfg.TEST.LOST_TRIGGER))
        self.target_absent_threshold = float(self.cfg.TEST.TARGET_ABSENT_THRESHOLD)
        self.absent_trigger = max(1, int(self.cfg.TEST.ABSENT_TRIGGER))

        self.recovery_threshold = float(self.cfg.TEST.RECOVERY_THRESHOLD)
        self.recovery_score_threshold = float(self.cfg.TEST.RECOVERY_SCORE_THRESHOLD)
        self.recovery_quality_threshold = float(self.cfg.TEST.RECOVERY_QUALITY_THRESHOLD)
        self.recovery_similarity_threshold = float(self.cfg.TEST.RECOVERY_SIMILARITY_THRESHOLD)
        self.recovery_margin_threshold = float(self.cfg.TEST.RECOVERY_MARGIN_THRESHOLD)
        self.recovery_confirm_frames = max(1, int(self.cfg.TEST.RECOVERY_CONFIRM_FRAMES))
        self.global_recovery_confirm_frames = max(
            self.recovery_confirm_frames,
            int(self.cfg.TEST.GLOBAL_RECOVERY_CONFIRM_FRAMES),
        )

        self.enable_global_search = bool(self.cfg.TEST.ENABLE_GLOBAL_SEARCH)
        self.global_search_start = max(1, int(self.cfg.TEST.GLOBAL_SEARCH_START))
        self.global_search_interval = max(1, int(self.cfg.TEST.GLOBAL_SEARCH_INTERVAL))
        self.global_grid_size = max(2, int(self.cfg.TEST.GLOBAL_GRID_SIZE))
        self.global_overlap = float(self.cfg.TEST.GLOBAL_OVERLAP)
        self.lost_medium_start = int(self.cfg.TEST.LOST_MEDIUM_START)
        self.lost_long_start = int(self.cfg.TEST.LOST_LONG_START)
        self.factor_stages = {
            "short": tuple(float(x) for x in self.cfg.TEST.RECOVERY_FACTORS_SHORT),
            "medium": tuple(float(x) for x in self.cfg.TEST.RECOVERY_FACTORS_MEDIUM),
            "long": tuple(float(x) for x in self.cfg.TEST.RECOVERY_FACTORS_LONG),
        }
        self.rank_weights = {
            "presence": float(self.cfg.TEST.RECOVERY_RANK_PRESENCE_WEIGHT),
            "quality": float(self.cfg.TEST.RECOVERY_RANK_QUALITY_WEIGHT),
            "response": float(self.cfg.TEST.RECOVERY_RANK_RESPONSE_WEIGHT),
            "similarity": float(self.cfg.TEST.RECOVERY_RANK_SIMILARITY_WEIGHT),
        }
        self.recovery_scale_penalty = float(self.cfg.TEST.RECOVERY_SCALE_PENALTY)
        self.enable_recovery_verification = bool(self.cfg.TEST.ENABLE_RECOVERY_VERIFICATION)
        self.recovery_verify_factor = float(self.cfg.TEST.RECOVERY_VERIFY_FACTOR)
        self.recovery_verify_presence = float(self.cfg.TEST.RECOVERY_VERIFY_PRESENCE)
        self.recovery_verify_quality = float(self.cfg.TEST.RECOVERY_VERIFY_QUALITY)
        self.recovery_verify_reliability = float(self.cfg.TEST.RECOVERY_VERIFY_RELIABILITY)
        self.recovery_verify_center_scale = float(self.cfg.TEST.RECOVERY_VERIFY_CENTER_SCALE)
        self.recovery_verify_size_ratio = float(self.cfg.TEST.RECOVERY_VERIFY_SIZE_RATIO)
        self.enable_provisional_recovery_output = bool(
            self.cfg.TEST.ENABLE_PROVISIONAL_RECOVERY_OUTPUT
        )
        self.provisional_recovery_rank_threshold = float(
            self.cfg.TEST.PROVISIONAL_RECOVERY_RANK_THRESHOLD
        )

        self.enable_shadow_recovery = bool(self.cfg.TEST.ENABLE_SHADOW_RECOVERY)
        self.shadow_quality_trigger = float(self.cfg.TEST.SHADOW_QUALITY_TRIGGER)
        self.shadow_presence_trigger = float(self.cfg.TEST.SHADOW_PRESENCE_TRIGGER)
        self.shadow_anchor_quality = float(self.cfg.TEST.SHADOW_ANCHOR_QUALITY)
        self.shadow_anchor_presence = float(self.cfg.TEST.SHADOW_ANCHOR_PRESENCE)
        self.shadow_anchor_reliability = float(self.cfg.TEST.SHADOW_ANCHOR_RELIABILITY)
        self.shadow_min_recovery_rank = float(self.cfg.TEST.SHADOW_MIN_RECOVERY_RANK)
        self.shadow_verify_presence = float(self.cfg.TEST.SHADOW_VERIFY_PRESENCE)
        self.shadow_verify_quality = float(self.cfg.TEST.SHADOW_VERIFY_QUALITY)
        self.shadow_verify_reliability = float(self.cfg.TEST.SHADOW_VERIFY_RELIABILITY)
        self.shadow_min_quality_gain = float(self.cfg.TEST.SHADOW_MIN_QUALITY_GAIN)
        self.shadow_min_reliability_gain = float(self.cfg.TEST.SHADOW_MIN_RELIABILITY_GAIN)
        self.shadow_max_normal_iou = float(self.cfg.TEST.SHADOW_MAX_NORMAL_IOU)
        self.shadow_confirm_frames = max(1, int(self.cfg.TEST.SHADOW_CONFIRM_FRAMES))
        self.shadow_provisional_output = bool(self.cfg.TEST.SHADOW_PROVISIONAL_OUTPUT)
        self.shadow_factors = tuple(float(x) for x in self.cfg.TEST.SHADOW_RECOVERY_FACTORS)
        self.state = None
        self.last_reliable_state = None
        self.reliable_history = []
        self.initial_template = None
        self.initial_template_mask = None
        self.lost_count = 0
        self.absent_count = 0
        self.frame_id = 0
        self.pending_recovery_box = None
        self.pending_recovery_source = None
        self.pending_recovery_count = 0
        self.shadow_anchor_state = None
        self.shadow_history = []
        self.shadow_pending_box = None
        self.shadow_pending_count = 0

        self.debug = params.debug
        self.use_visdom = params.debug
        if self.debug and not self.use_visdom:
            self.save_dir = "debug"
            os.makedirs(self.save_dir, exist_ok=True)
        elif self.debug:
            self._init_visdom(None, 1)
        self.save_all_boxes = params.save_all_boxes

        print(
            f"ReTrackIR-{self.params.search_size}: ablation={self.ablation_mode}, track_mode={self.track_mode}, "
            f"template={self.params.template_size}, search={self.params.search_size}"
        )

    def _extract_template(self, image, bbox):
        patch, resize_factor, mask, _ = sample_target(
            image, bbox, self.params.template_factor,
            output_sz=self.params.template_size,
        )
        template = self.preprocessor.process(patch, mask)
        template_mask = None
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            template_bbox = self.transform_bbox_to_crop(
                bbox, resize_factor, template.tensors.device
            ).squeeze(1)
            template_mask = generate_mask_cond(
                self.cfg, 1, template.tensors.device, template_bbox
            )
        return template, template_mask

    def initialize(self, image, info: dict):
        self.initial_template, self.initial_template_mask = self._extract_template(
            image, info["init_bbox"]
        )
        self.state = list(info["init_bbox"])
        self.last_reliable_state = list(info["init_bbox"])
        self.reliable_history = [(0, list(info["init_bbox"]))]
        self.lost_count = 0
        self.absent_count = 0
        self.frame_id = 0
        self._clear_pending_recovery()
        self.shadow_anchor_state = list(info["init_bbox"])
        self.shadow_history = [(0, list(info["init_bbox"]))]
        self._clear_shadow_pending()
        result = {
            "target_bbox": list(info["init_bbox"]),
            "candidate_bbox": list(info["init_bbox"]),
            "presence": 1.0,
            "confidence": 1.0,
            "quality": 1.0,
            "tracking_quality": 1.0,
            "tracking_state": "tracking",
        }
        if self.save_all_boxes:
            result["all_boxes"] = list(info["init_bbox"])
        return result

    @staticmethod
    def _box_iou_xywh(first, second):
        ax1, ay1, aw, ah = first
        bx1, by1, bw, bh = second
        ax2, ay2 = ax1 + aw, ay1 + ah
        bx2, by2 = bx1 + bw, by1 + bh
        iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
        ih = max(0.0, min(ay2, by2) - max(ay1, by1))
        union = aw * ah + bw * bh - iw * ih
        return iw * ih / max(union, 1e-8)

    @staticmethod
    def _center(box):
        return box[0] + 0.5 * box[2], box[1] + 0.5 * box[3]

    @staticmethod
    def _shift_box(box, dx, dy):
        return [box[0] + dx, box[1] + dy, box[2], box[3]]

    def _motion_prediction(self):
        if len(self.reliable_history) < 2:
            return list(self.last_reliable_state)
        (frame_a, box_a), (frame_b, box_b) = self.reliable_history[-2:]
        dt = max(1, frame_b - frame_a)
        center_a = self._center(box_a)
        center_b = self._center(box_b)
        horizon = min(max(1, self.frame_id - frame_b), 12)
        dx = (center_b[0] - center_a[0]) / dt * horizon
        dy = (center_b[1] - center_a[1]) / dt * horizon
        return self._shift_box(box_b, dx, dy)

    def _map_candidate(self, normalized_box, resize_factor, reference_box,
                       image_height, image_width):
        ref_cx, ref_cy = self._center(reference_box)
        crop_box = (normalized_box * self.params.search_size / resize_factor).tolist()
        cx, cy, width, height = crop_box
        half_side = 0.5 * float(self.params.search_size) / resize_factor
        mapped = [
            cx + ref_cx - half_side - 0.5 * width,
            cy + ref_cy - half_side - 0.5 * height,
            width,
            height,
        ]
        return clip_box(mapped, image_height, image_width, margin=1)

    def _run_crop(self, image, reference_box: Sequence[float], search_factor: float,
                  recovery: bool, source: str) -> List[Dict]:
        image_height, image_width = image.shape[:2]
        patch, resize_factor, attention_mask, _ = sample_target(
            image, reference_box, search_factor, output_sz=self.params.search_size
        )
        search = self.preprocessor.process(patch, attention_mask)
        with torch.no_grad():
            output = self.network(
                template=self.initial_template.tensors,
                search=search.tensors,
                ce_template_mask=self.initial_template_mask,
                spatial_window=None if recovery else self.output_window,
                run_recovery_refiner=recovery,
            )

        if recovery:
            normalized_box = output["recovery_boxes"].view(-1, 4).mean(dim=0)
            score_map = output["recovery_response"]
            peak_score = float(score_map.max().item())
            learned_quality = float(output["recovery_quality"].mean().item())
            similarity = float(output["recovery_similarity"].mean().item())
            margin = float(output["recovery_margin"].mean().item())
        else:
            normalized_box = output["refiner_base_boxes"].view(-1, 4).mean(dim=0)
            score_map = output["score_map"]
            peak_score = float(score_map.max().item())
            learned_quality = float(output["tracking_quality"].mean().item())
            similarity = 1.0
            margin = 0.0

        presence = float(output["existence_prob"].mean().item())
        reliability = (
            0.25 * presence
            + 0.55 * learned_quality
            + 0.20 * math.sqrt(max(peak_score, 0.0))
        )
        candidate = {
            "bbox": self._map_candidate(
                normalized_box, resize_factor, reference_box,
                image_height, image_width,
            ),
            "presence": presence,
            "peak_score": peak_score,
            "learned_quality": learned_quality,
            "tracking_quality": float(output["tracking_quality"].mean().item()),
            "similarity": similarity,
            "margin": margin,
            "reliability": reliability,
            "rank_score": reliability,
            "search_factor": float(search_factor),
            "source": source,
            "template_source": "initial",
            "score_map": score_map,
        }
        return [candidate]

    def _normal_is_reliable(self, candidate):
        return (
            candidate["presence"] >= self.presence_threshold
            and candidate["tracking_quality"] >= self.track_quality_threshold
            and candidate["reliability"] >= self.normal_reliability_threshold
        )

    def _recovery_factors(self):
        if self.lost_count >= self.lost_long_start:
            return self.factor_stages["long"]
        if self.lost_count >= self.lost_medium_start:
            return self.factor_stages["medium"]
        return self.factor_stages["short"]

    def _local_recovery_candidates(self, image):
        references = [
            ("old", list(self.last_reliable_state)),
            ("motion", self._motion_prediction()),
        ]
        if self.pending_recovery_box is not None and self.pending_recovery_source == "global":
            references.insert(0, ("global", list(self.pending_recovery_box)))
        candidates = []
        seen = set()
        for source, reference in references:
            key = tuple(round(value, 2) for value in reference)
            if key in seen:
                continue
            seen.add(key)
            for factor in self._recovery_factors():
                candidates.extend(self._run_crop(
                    image, reference, factor, recovery=True, source=source
                ))
        return candidates

    def _global_reference_boxes(self, image_height, image_width):
        grid = self.global_grid_size
        overlap = min(max(self.global_overlap, 0.0), 0.75)
        denominator = 1.0 + (grid - 1) * (1.0 - overlap)
        tile_w = image_width / denominator
        tile_h = image_height / denominator
        pseudo_side = max(tile_w, tile_h) / float(self.params.search_factor)
        x_centers = np.linspace(0.5 * tile_w, image_width - 0.5 * tile_w, grid)
        y_centers = np.linspace(0.5 * tile_h, image_height - 0.5 * tile_h, grid)
        return [
            [float(cx - 0.5 * pseudo_side), float(cy - 0.5 * pseudo_side),
             float(pseudo_side), float(pseudo_side)]
            for cy in y_centers for cx in x_centers
        ]

    def _global_recovery_candidates(self, image):
        height, width = image.shape[:2]
        candidates = []
        for reference in self._global_reference_boxes(height, width):
            candidates.extend(self._run_crop(
                image, reference, float(self.params.search_factor),
                recovery=True, source="global",
            ))
        return candidates

    def _motion_prior(self, candidate):
        predicted = self._motion_prediction()
        pcx, pcy = self._center(predicted)
        ccx, ccy = self._center(candidate["bbox"])
        distance = math.hypot(ccx - pcx, ccy - pcy)
        target_scale = max(4.0, math.sqrt(max(1.0, predicted[2] * predicted[3])))
        sigma = target_scale * max(2.5, 0.65 * candidate["search_factor"])
        local_prior = math.exp(-0.5 * (distance / max(sigma, 1e-6)) ** 2)
        if candidate["source"] == "global":
            longness = min(1.0, self.lost_count / max(1.0, self.lost_long_start))
            return 0.20 + 0.30 * longness + 0.20 * local_prior
        return local_prior

    def _rank_recovery_candidates(self, candidates):
        for candidate in candidates:
            base = (
                self.rank_weights["presence"] * candidate["presence"]
                + self.rank_weights["quality"] * candidate["learned_quality"]
                + self.rank_weights["response"] * math.sqrt(max(candidate["peak_score"], 0.0))
                + self.rank_weights["similarity"] * candidate["similarity"]
            )
            motion = self._motion_prior(candidate)
            rank_score = base * (0.72 + 0.28 * motion)
            if candidate["source"] != "global":
                rank_score -= self.recovery_scale_penalty * max(
                    0.0, candidate["search_factor"] - float(self.params.search_factor)
                )
            candidate["rank_score"] = rank_score
        return sorted(candidates, key=lambda item: item["rank_score"], reverse=True)

    def _accept_recovery(self, candidate):
        is_global = candidate["source"] == "global"
        quality_threshold = self.recovery_quality_threshold + (0.07 if is_global else 0.0)
        score_threshold = self.recovery_score_threshold + (0.03 if is_global else 0.0)
        similarity_threshold = self.recovery_similarity_threshold + (0.04 if is_global else 0.0)
        margin_threshold = self.recovery_margin_threshold + (0.002 if is_global else 0.0)
        return (
            candidate["presence"] >= self.recovery_threshold
            and candidate["learned_quality"] >= quality_threshold
            and candidate["peak_score"] >= score_threshold
            and candidate["similarity"] >= similarity_threshold
            and candidate["margin"] >= margin_threshold
        )

    def _verify_recovery(self, image, recovery_candidate):
        if not self.enable_recovery_verification:
            return recovery_candidate
        verifier = self._run_crop(
            image, recovery_candidate["bbox"], self.recovery_verify_factor,
            recovery=False, source="verify",
        )[0]
        if (
            verifier["presence"] < self.recovery_verify_presence
            or verifier["tracking_quality"] < self.recovery_verify_quality
            or verifier["reliability"] < self.recovery_verify_reliability
        ):
            return None

        rcx, rcy = self._center(recovery_candidate["bbox"])
        vcx, vcy = self._center(verifier["bbox"])
        distance = math.hypot(rcx - vcx, rcy - vcy)
        scale = max(
            3.0,
            math.sqrt(max(1.0, recovery_candidate["bbox"][2] * recovery_candidate["bbox"][3])),
            math.sqrt(max(1.0, verifier["bbox"][2] * verifier["bbox"][3])),
        )
        size_ratio = max(
            verifier["bbox"][2] / max(recovery_candidate["bbox"][2], 1e-6),
            recovery_candidate["bbox"][2] / max(verifier["bbox"][2], 1e-6),
            verifier["bbox"][3] / max(recovery_candidate["bbox"][3], 1e-6),
            recovery_candidate["bbox"][3] / max(verifier["bbox"][3], 1e-6),
        )
        if distance > self.recovery_verify_center_scale * scale:
            return None
        if size_ratio > self.recovery_verify_size_ratio:
            return None
        verifier["recovery_source"] = recovery_candidate["source"]
        verifier["recovery_search_factor"] = recovery_candidate["search_factor"]
        verifier["recovery_rank_score"] = recovery_candidate["rank_score"]
        return verifier

    def _soft_reset_pending_recovery(self):
        if self.pending_recovery_box is None:
            return
        self.pending_recovery_count = 1

    def _record_reliable_state(self, bbox):
        self.state = list(bbox)
        self.last_reliable_state = list(bbox)
        self.reliable_history.append((self.frame_id, list(bbox)))
        self.reliable_history = self.reliable_history[-2:]
        self.absent_count = 0
        self._clear_pending_recovery()

    def _clear_pending_recovery(self):
        self.pending_recovery_box = None
        self.pending_recovery_source = None
        self.pending_recovery_count = 0

    def _candidate_agrees_with_pending(self, candidate):
        if self.pending_recovery_box is None:
            return False
        c1 = self._center(candidate["bbox"])
        c2 = self._center(self.pending_recovery_box)
        distance = math.hypot(c1[0] - c2[0], c1[1] - c2[1])
        scale = max(
            3.0,
            math.sqrt(max(1.0, candidate["bbox"][2] * candidate["bbox"][3])),
            math.sqrt(max(1.0, self.pending_recovery_box[2] * self.pending_recovery_box[3])),
        )
        size_ratio = max(
            candidate["bbox"][2] / max(self.pending_recovery_box[2], 1e-6),
            self.pending_recovery_box[2] / max(candidate["bbox"][2], 1e-6),
            candidate["bbox"][3] / max(self.pending_recovery_box[3], 1e-6),
            self.pending_recovery_box[3] / max(candidate["bbox"][3], 1e-6),
        )
        return distance <= 2.5 * scale and size_ratio <= 2.5

    def _confirm_recovery(self, candidate):
        required = (
            self.global_recovery_confirm_frames
            if candidate["source"] == "global"
            else self.recovery_confirm_frames
        )
        if required <= 1:
            return True
        same_source_class = (
            self.pending_recovery_source == candidate["source"]
            or {self.pending_recovery_source, candidate["source"]} <= {"old", "motion"}
        )
        if same_source_class and self._candidate_agrees_with_pending(candidate):
            self.pending_recovery_count += 1
        else:
            self.pending_recovery_count = 1
        self.pending_recovery_box = list(candidate["bbox"])
        self.pending_recovery_source = candidate["source"]
        return self.pending_recovery_count >= required

    def _clear_shadow_pending(self):
        self.shadow_pending_box = None
        self.shadow_pending_count = 0

    def _record_shadow_anchor(self, bbox):
        self.shadow_anchor_state = list(bbox)
        self.shadow_history.append((self.frame_id, list(bbox)))
        self.shadow_history = self.shadow_history[-2:]

    def _shadow_motion_prediction(self):
        if not self.shadow_history:
            return list(self.last_reliable_state)
        if len(self.shadow_history) < 2:
            return list(self.shadow_history[-1][1])
        (frame_a, box_a), (frame_b, box_b) = self.shadow_history[-2:]
        dt = max(1, frame_b - frame_a)
        center_a = self._center(box_a)
        center_b = self._center(box_b)
        horizon = min(max(1, self.frame_id - frame_b), 12)
        dx = (center_b[0] - center_a[0]) / dt * horizon
        dy = (center_b[1] - center_a[1]) / dt * horizon
        return self._shift_box(box_b, dx, dy)

    def _shadow_is_suspicious(self, normal):
        return (
            normal["tracking_quality"] < self.shadow_quality_trigger
            and normal["presence"] < self.shadow_presence_trigger
        )

    def _normal_is_strong_anchor(self, normal):
        return (
            normal["tracking_quality"] >= self.shadow_anchor_quality
            and normal["presence"] >= self.shadow_anchor_presence
            and normal["reliability"] >= self.shadow_anchor_reliability
        )

    def _shadow_recovery_candidates(self, image):
        anchor = (
            list(self.shadow_anchor_state)
            if self.shadow_anchor_state is not None
            else list(self.last_reliable_state)
        )
        references = [
            ("shadow_old", anchor),
            ("shadow_motion", self._shadow_motion_prediction()),
        ]
        candidates = []
        seen = set()
        for source, reference in references:
            key = tuple(round(value, 2) for value in reference)
            if key in seen:
                continue
            seen.add(key)
            for factor in self.shadow_factors:
                item = self._run_crop(
                    image, reference, factor, recovery=True, source=source
                )[0]
                item["shadow_source"] = source
                item["source"] = "old" if source == "shadow_old" else "motion"
                candidates.append(item)
        return self._rank_recovery_candidates(candidates)

    def _shadow_challenger(self, image, normal):
        ranked = self._shadow_recovery_candidates(image)
        if not ranked:
            return None
        recovery_candidate = ranked[0]
        if (
            recovery_candidate["rank_score"] < self.shadow_min_recovery_rank
            or not self._accept_recovery(recovery_candidate)
        ):
            return None
        verified = self._verify_recovery(image, recovery_candidate)
        if verified is None:
            return None
        if (
            verified["presence"] < self.shadow_verify_presence
            or verified["tracking_quality"] < self.shadow_verify_quality
            or verified["reliability"] < self.shadow_verify_reliability
        ):
            return None
        if (
            verified["tracking_quality"]
            < normal["tracking_quality"] + self.shadow_min_quality_gain
            or verified["reliability"]
            < normal["reliability"] + self.shadow_min_reliability_gain
        ):
            return None
        if self._box_iou_xywh(verified["bbox"], normal["bbox"]) > self.shadow_max_normal_iou:
            return None
        verified["source"] = "shadow_verify"
        verified["shadow_recovery_rank"] = recovery_candidate["rank_score"]
        return verified

    def _confirm_shadow(self, candidate):
        if self.shadow_confirm_frames <= 1:
            return True
        if self.shadow_pending_box is not None:
            c1 = self._center(candidate["bbox"])
            c2 = self._center(self.shadow_pending_box)
            distance = math.hypot(c1[0] - c2[0], c1[1] - c2[1])
            scale = max(
                3.0,
                math.sqrt(max(1.0, candidate["bbox"][2] * candidate["bbox"][3])),
                math.sqrt(max(1.0, self.shadow_pending_box[2] * self.shadow_pending_box[3])),
            )
            size_ratio = max(
                candidate["bbox"][2] / max(self.shadow_pending_box[2], 1e-6),
                self.shadow_pending_box[2] / max(candidate["bbox"][2], 1e-6),
                candidate["bbox"][3] / max(self.shadow_pending_box[3], 1e-6),
                self.shadow_pending_box[3] / max(candidate["bbox"][3], 1e-6),
            )
            if distance <= 2.0 * scale and size_ratio <= 2.2:
                self.shadow_pending_count += 1
            else:
                self.shadow_pending_count = 1
        else:
            self.shadow_pending_count = 1
        self.shadow_pending_box = list(candidate["bbox"])
        return self.shadow_pending_count >= self.shadow_confirm_frames

    def _should_run_global(self):
        if not self.enable_global_search or self.lost_count < self.global_search_start:
            return False
        interval = self.global_search_interval
        if self.lost_count >= self.lost_long_start:
            interval = max(1, interval // 2)
        return (self.lost_count - self.global_search_start) % interval == 0

    def track(self, image, info: dict = None):
        self.frame_id += 1
        normal = self._run_crop(
            image, self.state, float(self.params.search_factor),
            recovery=False, source="normal",
        )[0]
        selected = normal
        tracking_state = "tracking"

        if not self.use_state_recovery:
            self._record_reliable_state(normal["bbox"])
            self.lost_count = 0
            self.absent_count = 0
            emitted = list(normal["bbox"])
            tracking_state = "coarse_only"
        elif self._normal_is_reliable(normal):
            emitted = list(normal["bbox"])
            shadow = None
            if self.enable_shadow_recovery and self._shadow_is_suspicious(normal):
                shadow = self._shadow_challenger(image, normal)

            if shadow is not None:
                selected = shadow
                confirmed = self._confirm_shadow(shadow)
                if confirmed:
                    self._record_reliable_state(shadow["bbox"])
                    self._record_shadow_anchor(shadow["bbox"])
                    self.lost_count = 0
                    self.absent_count = 0
                    emitted = list(shadow["bbox"])
                    tracking_state = "shadow_recovered_verified"
                    self._clear_shadow_pending()
                else:
                    self._record_reliable_state(normal["bbox"])
                    self.lost_count = 0
                    self.absent_count = 0
                    if self.shadow_provisional_output:
                        emitted = list(shadow["bbox"])
                        tracking_state = "shadow_provisional"
            else:
                self._clear_shadow_pending()
                self._record_reliable_state(normal["bbox"])
                self.lost_count = 0
                self.absent_count = 0
                emitted = list(normal["bbox"])
                if self._normal_is_strong_anchor(normal):
                    self._record_shadow_anchor(normal["bbox"])
        else:
            self._clear_shadow_pending()
            self.lost_count += 1
            if normal["presence"] < self.target_absent_threshold:
                self.absent_count += 1
            else:
                self.absent_count = 0

            target_absent = self.absent_count >= self.absent_trigger
            if target_absent:
                tracking_state = "absent"
                emitted = [] if self.track_mode == "LONG" else list(normal["bbox"])
            else:
                tracking_state = "uncertain_visible"
                emitted = list(normal["bbox"])
                if self.track_mode == "SHORT":
                    self.state = list(normal["bbox"])

            recovery_candidates = self._local_recovery_candidates(image)
            if self._should_run_global():
                recovery_candidates.extend(self._global_recovery_candidates(image))
            ranked = self._rank_recovery_candidates(recovery_candidates)
            if ranked:
                recovery_selected = ranked[0]
                selected = recovery_selected
                accepted = self._accept_recovery(recovery_selected)
                if accepted and self._confirm_recovery(recovery_selected):
                    verified = self._verify_recovery(image, recovery_selected)
                    if verified is not None:
                        selected = verified
                        self._record_reliable_state(verified["bbox"])
                        self._record_shadow_anchor(verified["bbox"])
                        self._clear_shadow_pending()
                        self.lost_count = 0
                        self.absent_count = 0
                        emitted = list(verified["bbox"])
                        tracking_state = "recovered_verified"
                    else:
                        self._soft_reset_pending_recovery()
                        tracking_state = (
                            "absent" if target_absent else "recovery_verify_failed"
                        )
                elif not accepted:
                    if self.pending_recovery_source != "global" or recovery_selected["source"] == "global":
                        self._clear_pending_recovery()

        if (
            self.use_state_recovery
            and self.enable_provisional_recovery_output
            and tracking_state in {"uncertain_visible", "absent"}
            and selected.get("source") in {"old", "motion", "global"}
            and float(selected.get("rank_score", 0.0))
                >= self.provisional_recovery_rank_threshold
        ):
            emitted = list(selected["bbox"])

        self._debug_output(image, selected, emitted, info)
        result = {
            "target_bbox": emitted,
            "candidate_bbox": list(selected["bbox"]),
            "presence": float(selected["presence"]),
            "confidence": float(selected["peak_score"]),
            "quality": float(selected["learned_quality"]),
            "tracking_quality": float(selected["tracking_quality"]),
            "similarity": float(selected["similarity"]),
            "margin": float(selected["margin"]),
            "rank_score": float(selected["rank_score"]),
            "search_factor": float(selected["search_factor"]),
            "template_source": "initial",
            "candidate_source": selected["source"],
            "tracking_state": tracking_state,
        }
        if self.save_all_boxes:
            result["all_boxes"] = list(selected["bbox"])
        return result

    def _debug_output(self, image, candidate, emitted_box, info):
        if not self.debug:
            return
        if not self.use_visdom:
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            if len(emitted_box) == 4:
                x, y, width, height = emitted_box
                cv2.rectangle(image_bgr, (int(x), int(y)),
                              (int(x + width), int(y + height)), (0, 255, 0), 2)
            else:
                cv2.putText(image_bgr, "ABSENT", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            cv2.imwrite(os.path.join(self.save_dir, f"{self.frame_id:04d}.jpg"), image_bgr)
        else:
            ground_truth = info.get("gt_bbox", []) if info else []
            self.visdom.register((image, ground_truth, emitted_box), "Tracking", 1, "Tracking")
            score_map = candidate["score_map"].squeeze()
            self.visdom.register(score_map, "heatmap", 1, "score_map")


def get_tracker_class():
    return OSTrack
