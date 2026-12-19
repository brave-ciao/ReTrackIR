import glob
import json
import os
import os.path as osp
import random
from collections import OrderedDict

import numpy as np
import torch

from lib.train.admin import env_settings
from lib.train.data import jpeg4py_loader
from .base_video_dataset import BaseVideoDataset


class AntiUAV410(BaseVideoDataset):
    def __init__(
        self,
        root=None,
        image_loader=jpeg4py_loader,
        split="train",
        seq_ids=None,
        data_fraction=None,
    ):
        dataset_root = env_settings().antiuav410_dir if root is None else root
        if osp.basename(osp.normpath(dataset_root)).lower() in ("train", "val", "test"):
            root = dataset_root
        else:
            root = osp.join(dataset_root, split)

        super().__init__("AntiUAV410", root, image_loader)
        self.sequence_list = self._get_sequence_list()
        if seq_ids is not None:
            self.sequence_list = [self.sequence_list[index] for index in seq_ids]
        if data_fraction is not None:
            keep = max(1, int(round(len(self.sequence_list) * data_fraction)))
            self.sequence_list = random.sample(self.sequence_list, keep)

        self.sequence_meta_info = self._load_meta_info()
        self.seq_per_class = self._build_seq_per_class()
        self.class_list = sorted(self.seq_per_class.keys())

    def get_name(self):
        return "antiuav410"

    def has_class_info(self):
        return True

    def has_occlusion_info(self):
        return True

    def _get_sequence_list(self):
        label_files = sorted(glob.glob(osp.join(self.root, "*", "IR_label.json")))
        return [osp.basename(osp.dirname(path)) for path in label_files]

    def _load_meta_info(self):
        return {
            sequence: self._read_meta(osp.join(self.root, sequence))
            for sequence in self.sequence_list
        }

    @staticmethod
    def _read_meta(seq_path):
        try:
            with open(osp.join(seq_path, "meta_info.ini"), "r", encoding="utf-8") as file:
                lines = file.readlines()
            return OrderedDict(
                {
                    "object_class_name": lines[5].split(": ")[-1].strip(),
                    "motion_class": lines[6].split(": ")[-1].strip(),
                    "major_class": lines[7].split(": ")[-1].strip(),
                    "root_class": lines[8].split(": ")[-1].strip(),
                    "motion_adverb": lines[9].split(": ")[-1].strip(),
                }
            )
        except (OSError, IndexError):
            return OrderedDict(
                {
                    "object_class_name": "uav",
                    "motion_class": None,
                    "major_class": None,
                    "root_class": None,
                    "motion_adverb": None,
                }
            )

    def _build_seq_per_class(self):
        result = {}
        for index, sequence in enumerate(self.sequence_list):
            class_name = self.sequence_meta_info[sequence]["object_class_name"]
            result.setdefault(class_name, []).append(index)
        return result

    def get_sequences_in_class(self, class_name):
        return self.seq_per_class[class_name]

    def _get_sequence_path(self, seq_id):
        return osp.join(self.root, self.sequence_list[seq_id])

    @staticmethod
    def _read_label(seq_path):
        with open(osp.join(seq_path, "IR_label.json"), "r", encoding="utf-8") as file:
            label = json.load(file)

        exist = [bool(value) for value in label["exist"]]
        raw_rects = label["gt_rect"]
        if len(raw_rects) != len(exist):
            raise ValueError(
                f"gt_rect/exist length mismatch in {seq_path}: "
                f"{len(raw_rects)} vs {len(exist)}"
            )

        boxes = []
        for rectangle, is_visible in zip(raw_rects, exist):
            if is_visible and isinstance(rectangle, (list, tuple)) and len(rectangle) >= 4:
                box = [float(value) for value in rectangle[:4]]
                if box[2] > 0 and box[3] > 0:
                    boxes.append(box)
                    continue
            boxes.append([0.0, 0.0, 0.0, 0.0])

        return torch.tensor(boxes, dtype=torch.float32), torch.tensor(exist, dtype=torch.bool)

    def get_sequence_info(self, seq_id):
        seq_path = self._get_sequence_path(seq_id)
        bbox, exist = self._read_label(seq_path)
        valid = (bbox[:, 2] > 0) & (bbox[:, 3] > 0)
        visible = exist & valid
        return {
            "bbox": bbox,
            "valid": valid,
            "visible": visible,
            "visible_ratio": visible.float(),
            "exist": exist,
        }

    @staticmethod
    def _get_frame_path(seq_path, frame_id):
        return osp.join(seq_path, f"{frame_id + 1:06d}.jpg")

    def _get_frame(self, seq_path, frame_id):
        return self.image_loader(self._get_frame_path(seq_path, frame_id))

    def get_class_name(self, seq_id):
        sequence = self.sequence_list[seq_id]
        return self.sequence_meta_info[sequence]["object_class_name"]

    def get_frames(self, seq_id, frame_ids, anno=None):
        seq_path = self._get_sequence_path(seq_id)
        frames = [self._get_frame(seq_path, frame_id) for frame_id in frame_ids]
        if anno is None:
            anno = self.get_sequence_info(seq_id)

        annotation_frames = {
            key: [value[frame_id, ...].clone() for frame_id in frame_ids]
            for key, value in anno.items()
        }
        metadata = self.sequence_meta_info[self.sequence_list[seq_id]]
        return frames, annotation_frames, metadata
