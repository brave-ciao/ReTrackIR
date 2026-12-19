import random
from typing import Optional

import cv2
import numpy as np
import torch
import torch.utils.data

from lib.utils import TensorDict


def no_processing(data):
    return data


class TrackingSampler(torch.utils.data.Dataset):
    def __init__(
        self,
        datasets,
        p_datasets,
        samples_per_epoch,
        max_gap,
        num_search_frames,
        num_template_frames=1,
        processing=no_processing,
        frame_sample_mode="causal",
        train_cls=False,
        pos_prob=0.5,
        negative_search_prob=0.0,
        hard_negative_prob=0.0,
        recovery_sample_prob=0.0,
        recovery_old_prob=0.34,
        recovery_motion_prob=0.33,
        recovery_reappear_prob=0.33,
        recovery_max_lag=60,
        recovery_train_factors=(5.0, 7.0, 9.0, 12.0),
        recovery_negative_prob=0.0,
        wrong_lock_prob=0.0,
        thermal_negative_prob=0.0,
    ):
        self.datasets = datasets
        self.train_cls = train_cls
        self.pos_prob = pos_prob
        self.negative_search_prob = float(negative_search_prob)
        self.hard_negative_prob = float(hard_negative_prob)
        self.recovery_sample_prob = float(recovery_sample_prob)
        recovery_weights = [
            float(recovery_old_prob),
            float(recovery_motion_prob),
            float(recovery_reappear_prob),
        ]
        weight_sum = max(sum(recovery_weights), 1e-8)
        self.recovery_probabilities = [value / weight_sum for value in recovery_weights]
        self.recovery_max_lag = int(recovery_max_lag)
        self.recovery_train_factors = tuple(float(x) for x in recovery_train_factors)
        self.recovery_negative_prob = float(recovery_negative_prob)
        self.wrong_lock_prob = float(wrong_lock_prob)
        self.thermal_negative_prob = float(thermal_negative_prob)

        if p_datasets is None:
            p_datasets = [len(dataset) for dataset in datasets]
        probability_sum = sum(p_datasets)
        self.p_datasets = [value / probability_sum for value in p_datasets]

        self.samples_per_epoch = samples_per_epoch
        self.max_gap = max_gap
        self.num_search_frames = num_search_frames
        self.num_template_frames = num_template_frames
        self.processing = processing
        self.frame_sample_mode = frame_sample_mode

    def __len__(self):
        return self.samples_per_epoch

    @staticmethod
    def _sample_ids(
        visible,
        num_ids=1,
        min_id=None,
        max_id=None,
        allow_invisible=False,
        force_invisible=False,
    ):
        if num_ids == 0:
            return []
        min_id = 0 if min_id is None else max(0, int(min_id))
        max_id = len(visible) if max_id is None else min(len(visible), int(max_id))
        if min_id >= max_id:
            return None

        if force_invisible:
            candidates = [index for index in range(min_id, max_id) if not bool(visible[index])]
        elif allow_invisible:
            candidates = list(range(min_id, max_id))
        else:
            candidates = [index for index in range(min_id, max_id) if bool(visible[index])]

        if not candidates:
            return None
        return random.choices(candidates, k=num_ids)

    _sample_visible_ids = _sample_ids

    def __getitem__(self, index):
        return self.getitem_cls() if self.train_cls else self.getitem()

    def _sample_causal_pair(self, visible):
        request_negative = random.random() < self.negative_search_prob
        gap_increase = 0

        for _ in range(100):
            base = self._sample_ids(
                visible,
                num_ids=1,
                min_id=self.num_template_frames - 1,
                max_id=len(visible) - self.num_search_frames,
            )
            if base is None:
                continue

            previous = self._sample_ids(
                visible,
                num_ids=self.num_template_frames - 1,
                min_id=base[0] - self.max_gap - gap_increase,
                max_id=base[0],
            )
            if previous is None:
                gap_increase += 5
                continue

            template_ids = base + previous
            search_min = template_ids[0] + 1
            search_max = template_ids[0] + self.max_gap + gap_increase

            if request_negative:
                search_ids = self._sample_ids(
                    visible,
                    num_ids=self.num_search_frames,
                    min_id=search_min,
                    max_id=search_max,
                    force_invisible=True,
                )
                if search_ids is not None:
                    return template_ids, search_ids, False

            search_ids = self._sample_ids(
                visible,
                num_ids=self.num_search_frames,
                min_id=search_min,
                max_id=search_max,
            )
            if search_ids is not None:
                return template_ids, search_ids, True
            gap_increase += 5

        return None, None, True

    def _sample_recovery_pair(self, visible, requested_kind):
        visible_ids = [index for index, value in enumerate(visible) if bool(value)]
        if len(visible_ids) < 3:
            return None

        if requested_kind == "reappear":
            candidates = [
                index for index in visible_ids
                if index > 0 and not bool(visible[index - 1])
                and any(bool(visible[j]) for j in range(max(0, index - self.recovery_max_lag), index - 1))
            ]
        elif requested_kind == "motion":
            candidates = [
                index for index in visible_ids
                if sum(bool(visible[j]) for j in range(max(0, index - self.recovery_max_lag), index)) >= 2
            ]
        else:
            candidates = [
                index for index in visible_ids
                if any(bool(visible[j]) for j in range(max(0, index - self.recovery_max_lag), index))
            ]
        if not candidates:
            return None

        search_id = random.choice(candidates)
        previous = [
            index for index in visible_ids
            if max(0, search_id - self.recovery_max_lag) <= index < search_id
        ]
        if not previous:
            return None
        template_id = previous[-1] if requested_kind == "reappear" else random.choice(previous)
        return [template_id], [search_id]

    def _recovery_anchor(self, seq_info, search_id, kind):
        visible = seq_info["visible"]
        previous = [
            index for index in range(max(0, search_id - self.recovery_max_lag), search_id)
            if bool(visible[index])
        ]
        if not previous:
            return None

        if kind == "reappear":
            prior_id = previous[-1]
            return seq_info["bbox"][prior_id].clone().float()

        if kind == "motion" and len(previous) >= 2:
            first_id, second_id = previous[-2], previous[-1]
            first = seq_info["bbox"][first_id].clone().float()
            second = seq_info["bbox"][second_id].clone().float()
            dt = max(1, second_id - first_id)
            horizon = min(search_id - second_id, 12)
            first_center = first[:2] + 0.5 * first[2:]
            second_center = second[:2] + 0.5 * second[2:]
            velocity = (second_center - first_center) / float(dt)
            predicted_center = second_center + velocity * float(horizon)
            return torch.cat((predicted_center - 0.5 * second[2:], second[2:]))

        old_id = random.choice(previous)
        return seq_info["bbox"][old_id].clone().float()

    @staticmethod
    def _nearest_visible_anchor(seq_info, search_frame_id):
        visible = seq_info["visible"]
        candidates = [
            index for index in range(0, min(len(visible), search_frame_id + 1))
            if bool(visible[index])
        ]
        if not candidates:
            candidates = [index for index in range(len(visible)) if bool(visible[index])]
        if not candidates:
            return None
        anchor_id = min(candidates, key=lambda index: abs(index - search_frame_id))
        return seq_info["bbox"][anchor_id].clone().float()

    @staticmethod
    def _make_hard_negative_anchor(target_box, image):
        height, width = image.shape[:2]
        box = target_box.clone().float()
        x, y, box_w, box_h = [float(value) for value in box]
        box_w = max(2.0, box_w)
        box_h = max(2.0, box_h)
        target_cx = x + 0.5 * box_w
        target_cy = y + 0.5 * box_h
        crop_side = max(8.0, (box_w * box_h) ** 0.5 * 4.0)

        directions = (
            (1.15, 0.0), (-1.15, 0.0), (0.0, 1.15), (0.0, -1.15),
            (0.90, 0.90), (0.90, -0.90), (-0.90, 0.90), (-0.90, -0.90),
        )
        candidates = []
        for direction_x, direction_y in directions:
            cx = min(max(target_cx + direction_x * crop_side, 0.5 * box_w), width - 0.5 * box_w)
            cy = min(max(target_cy + direction_y * crop_side, 0.5 * box_h), height - 0.5 * box_h)
            distance = (cx - target_cx) ** 2 + (cy - target_cy) ** 2
            candidates.append((distance, cx, cy))
        _, anchor_cx, anchor_cy = max(candidates, key=lambda item: item[0])
        return torch.tensor(
            [anchor_cx - 0.5 * box_w, anchor_cy - 0.5 * box_h, box_w, box_h],
            dtype=torch.float32,
        )

    @staticmethod
    def _thermal_score_map(image):
        array = np.asarray(image)
        if array.ndim == 3 and array.shape[2] >= 3:
            gray = cv2.cvtColor(array[:, :, :3], cv2.COLOR_RGB2GRAY)
        elif array.ndim == 3:
            gray = array[:, :, 0]
        else:
            gray = array
        gray = gray.astype(np.float32)
        if gray.max() > 2.0:
            gray /= 255.0
        blur = cv2.GaussianBlur(gray, (0, 0), 5.0)
        contrast = np.abs(gray - blur)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        gradient = cv2.magnitude(gx, gy)
        score = contrast + 0.35 * gradient
        score = cv2.GaussianBlur(score, (0, 0), 1.2)
        return score

    @classmethod
    def _make_thermal_anchor(cls, target_box, image, crop_factor=5.0,
                             keep_target_inside=False):
        height, width = image.shape[:2]
        box = target_box.clone().float()
        x, y, box_w, box_h = [float(v) for v in box]
        box_w, box_h = max(2.0, box_w), max(2.0, box_h)
        target_cx, target_cy = x + 0.5 * box_w, y + 0.5 * box_h
        target_scale = max(2.0, (box_w * box_h) ** 0.5)
        crop_side = max(8.0, target_scale * float(crop_factor))

        score = cls._thermal_score_map(image)
        grid_w = min(96, max(32, width // 8))
        grid_h = min(96, max(32, height // 8))
        small = cv2.resize(score, (grid_w, grid_h), interpolation=cv2.INTER_AREA)
        flat = small.reshape(-1)
        topk = min(512, flat.size)
        ids = np.argpartition(flat, -topk)[-topk:]
        ids = ids[np.argsort(flat[ids])[::-1]]

        min_exclusion = max(2.5 * target_scale, 0.10 * crop_side)
        if keep_target_inside:
            min_dist = max(2.0 * target_scale, 0.10 * crop_side)
            max_dist = 0.38 * crop_side
        else:
            min_dist = max(0.58 * crop_side, min_exclusion)
            max_dist = float('inf')

        best = None
        for idx in ids:
            gy, gx = divmod(int(idx), grid_w)
            cx = (gx + 0.5) * width / float(grid_w)
            cy = (gy + 0.5) * height / float(grid_h)
            distance = ((cx - target_cx) ** 2 + (cy - target_cy) ** 2) ** 0.5
            if distance < min_dist or distance > max_dist:
                continue
            if cx < 0.5 * box_w or cx > width - 0.5 * box_w:
                continue
            if cy < 0.5 * box_h or cy > height - 0.5 * box_h:
                continue
            best = (cx, cy)
            break

        if best is None:
            step = (0.32 if keep_target_inside else 0.70) * crop_side
            candidates = [
                (target_cx + step, target_cy), (target_cx - step, target_cy),
                (target_cx, target_cy + step), (target_cx, target_cy - step),
                (target_cx + 0.7 * step, target_cy + 0.7 * step),
                (target_cx - 0.7 * step, target_cy - 0.7 * step),
            ]
            valid = []
            for cx, cy in candidates:
                cx = min(max(cx, 0.5 * box_w), width - 0.5 * box_w)
                cy = min(max(cy, 0.5 * box_h), height - 0.5 * box_h)
                dist = (cx-target_cx)**2 + (cy-target_cy)**2
                valid.append((dist, cx, cy))
            _, cx, cy = max(valid, key=lambda item: item[0])
            best = (cx, cy)

        cx, cy = best
        return torch.tensor(
            [cx - 0.5 * box_w, cy - 0.5 * box_h, box_w, box_h],
            dtype=torch.float32,
        )

    def getitem(self):
        for _ in range(500):
            dataset = random.choices(self.datasets, self.p_datasets)[0]
            is_video_dataset = dataset.is_video_sequence()
            seq_id, visible, seq_info = self.sample_seq_from_dataset(dataset, is_video_dataset)

            recovery_kind = None
            recovery_pair = None
            if is_video_dataset and random.random() < self.recovery_sample_prob:
                recovery_kind = random.choices(
                    ["old_position", "motion", "reappear"],
                    self.recovery_probabilities,
                )[0]
                recovery_pair = self._sample_recovery_pair(visible, recovery_kind)

            recovery_is_negative = bool(
                recovery_pair is not None and random.random() < self.recovery_negative_prob
            )
            if recovery_pair is not None:
                template_ids, search_ids = recovery_pair
                search_ids = [search_ids[0]] * self.num_search_frames
                search_is_visible = True
            elif is_video_dataset:
                if self.frame_sample_mode == "causal":
                    template_ids, search_ids, search_is_visible = self._sample_causal_pair(visible)
                    if template_ids is None:
                        continue
                elif self.frame_sample_mode in ("trident", "trident_pro"):
                    template_ids, search_ids = self.get_frame_ids_trident(visible)
                    search_is_visible = True
                elif self.frame_sample_mode == "stark":
                    template_ids, search_ids = self.get_frame_ids_stark(visible, seq_info["valid"])
                    search_is_visible = True
                else:
                    raise ValueError(f"Illegal frame sample mode: {self.frame_sample_mode}")
            else:
                template_ids = [1] * self.num_template_frames
                search_ids = [1] * self.num_search_frames
                search_is_visible = True

            try:
                template_frames, template_anno, _ = dataset.get_frames(
                    seq_id, template_ids, seq_info
                )
                search_frames, search_anno, meta_search = dataset.get_frames(
                    seq_id, search_ids, seq_info
                )

                template_boxes = [box.clone().float() for box in template_anno["bbox"]]
                actual_search_visible = all(
                    bool(value) for value in search_anno.get(
                        "visible", [search_is_visible] * len(search_ids)
                    )
                )
                search_is_visible = bool(search_is_visible and actual_search_visible)

                sample_kind = "positive"
                recovery_train = False
                wrong_lock_train = False
                search_anchors = None
                forced_recovery_factor = None
                if recovery_pair is not None:
                    search_boxes = [box.clone().float() for box in search_anno["bbox"]]
                    recovery_train = True
                    if recovery_is_negative:
                        forced_recovery_factor = random.choice(
                            list(self.recovery_train_factors) or [5.0]
                        )
                        anchors = []
                        for box, frame in zip(search_anno["bbox"], search_frames):
                            use_thermal = random.random() < self.thermal_negative_prob
                            if use_thermal:
                                anchor = self._make_thermal_anchor(
                                    box, frame, forced_recovery_factor,
                                    keep_target_inside=False,
                                )
                            else:
                                anchor = self._make_hard_negative_anchor(box, frame)
                            anchors.append(anchor)
                        search_anchors = anchors
                        sample_kind = "recovery_thermal_negative"
                    else:
                        anchor = self._recovery_anchor(seq_info, search_ids[0], recovery_kind)
                        if anchor is None:
                            continue
                        sample_kind = "recovery_" + recovery_kind
                        search_anchors = [anchor.clone() for _ in search_boxes]
                elif search_is_visible and random.random() < self.wrong_lock_prob:
                    sample_kind = "wrong_lock"
                    wrong_lock_train = True
                    search_boxes = [box.clone().float() for box in search_anno["bbox"]]
                    search_anchors = [
                        self._make_thermal_anchor(
                            box, frame, crop_factor=5.0, keep_target_inside=True
                        )
                        for box, frame in zip(search_anno["bbox"], search_frames)
                    ]
                elif search_is_visible and random.random() < self.hard_negative_prob:
                    sample_kind = "hard_negative"
                    search_is_visible = False
                    search_boxes = [
                        self._make_thermal_anchor(
                            box, frame, crop_factor=5.0, keep_target_inside=False
                        ) if random.random() < self.thermal_negative_prob
                        else self._make_hard_negative_anchor(box, frame)
                        for box, frame in zip(search_anno["bbox"], search_frames)
                    ]
                elif search_is_visible:
                    search_boxes = [box.clone().float() for box in search_anno["bbox"]]
                else:
                    sample_kind = "absent_negative"
                    search_boxes = []
                    for search_id in search_ids:
                        anchor = self._nearest_visible_anchor(seq_info, search_id)
                        if anchor is None:
                            anchor = template_boxes[0].clone()
                        search_boxes.append(anchor)

                if search_anchors is None:
                    search_anchors = [box.clone().float() for box in search_boxes]

                group_size = len(search_boxes)
                if recovery_train:
                    factors = list(self.recovery_train_factors) or [5.0]
                    if forced_recovery_factor is not None:
                        recovery_factors = [float(forced_recovery_factor)] * group_size
                    else:
                        recovery_factors = [random.choice(factors) for _ in range(group_size)]
                else:
                    recovery_factors = [0.0] * group_size

                data = TensorDict(
                    {
                        "template_images": template_frames,
                        "template_anno": template_boxes,
                        "search_images": search_frames,
                        "search_anno": search_boxes,
                        "search_anchor": search_anchors,
                        "search_visible": torch.tensor(
                            [1.0 if search_is_visible else 0.0] * group_size,
                            dtype=torch.float32,
                        ),
                        "recovery_train": torch.tensor(
                            [1.0 if recovery_train else 0.0] * group_size,
                            dtype=torch.float32,
                        ),
                        "wrong_lock_train": torch.tensor(
                            [1.0 if wrong_lock_train else 0.0] * group_size,
                            dtype=torch.float32,
                        ),
                        "recovery_search_factor": torch.tensor(
                            recovery_factors, dtype=torch.float32
                        ),
                        "dataset": dataset.get_name(),
                        "sample_kind": sample_kind,
                        "test_class": meta_search.get("object_class_name"),
                    }
                )

                data = self.processing(data)
                if not bool(data.get("valid", False)):
                    continue

                search_anno = data["search_anno"]
                data["search_bbox_xyxy"] = torch.stack(
                    [
                        search_anno[:, 0],
                        search_anno[:, 1],
                        search_anno[:, 0] + search_anno[:, 2],
                        search_anno[:, 1] + search_anno[:, 3],
                    ],
                    dim=1,
                ).clamp(0.0, 1.0)
                return data
            except (OSError, ValueError, RuntimeError, IndexError, TypeError):
                continue

        raise RuntimeError("TrackingSampler failed to construct a valid sample after 500 attempts")

    def sample_seq_from_dataset(self, dataset, is_video_dataset):
        for _ in range(500):
            seq_id = random.randint(0, dataset.get_num_sequences() - 1)
            seq_info = dataset.get_sequence_info(seq_id)
            visible = seq_info["visible"]
            enough_visible = visible.long().sum().item() > 2 * (
                self.num_search_frames + self.num_template_frames
            )
            enough_visible = enough_visible and len(visible) >= 20
            if enough_visible or not is_video_dataset:
                return seq_id, visible, seq_info
        raise RuntimeError("Unable to sample a sequence with enough visible frames")

    def get_frame_ids_trident(self, visible):
        template_extra = []
        while not template_extra or None in template_extra:
            template_extra = []
            template_first = self._sample_ids(visible, num_ids=1)
            search_ids = self._sample_ids(visible, num_ids=1)
            for max_gap in self.max_gap:
                if template_first[0] >= search_ids[0]:
                    min_id, max_id = search_ids[0], search_ids[0] + max_gap
                else:
                    min_id, max_id = search_ids[0] - max_gap, search_ids[0]
                frame_id = self._sample_ids(
                    visible,
                    num_ids=1,
                    min_id=min_id,
                    max_id=max_id,
                    allow_invisible=self.frame_sample_mode == "trident_pro",
                )
                template_extra += [None] if frame_id is None else frame_id
        return template_first + template_extra, search_ids

    def get_frame_ids_stark(self, visible, valid):
        template_extra = []
        while not template_extra or None in template_extra:
            template_extra = []
            template_first = self._sample_ids(visible, num_ids=1)
            search_ids = self._sample_ids(visible, num_ids=1)
            for max_gap in self.max_gap:
                if template_first[0] >= search_ids[0]:
                    min_id, max_id = search_ids[0], search_ids[0] + max_gap
                else:
                    min_id, max_id = search_ids[0] - max_gap, search_ids[0]
                frame_id = self._sample_ids(valid, 1, min_id, max_id)
                template_extra += [None] if frame_id is None else frame_id
        return template_first + template_extra, search_ids

    def getitem_cls(self):
        old_negative_probability = self.negative_search_prob
        self.negative_search_prob = 1.0 - self.pos_prob
        try:
            data = self.getitem()
            data["label"] = data["search_visible"].clone()
            return data
        finally:
            self.negative_search_prob = old_negative_probability
