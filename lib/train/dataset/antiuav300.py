import glob
import json
import os.path as osp
import random
from collections import OrderedDict

import torch

from lib.train.admin import env_settings
from lib.train.data import jpeg4py_loader
from .base_video_dataset import BaseVideoDataset


class AntiUAV300(BaseVideoDataset):
    def __init__(
        self,
        root=None,
        image_loader=jpeg4py_loader,
        split="train",
        seq_ids=None,
        data_fraction=None,
    ):
        dataset_root = env_settings().antiuav300_dir if root is None else root
        base_name = osp.basename(osp.normpath(dataset_root)).lower()
        if base_name in ("train", "val", "test"):
            self.dataset_root = osp.dirname(osp.normpath(dataset_root))
            root = osp.normpath(dataset_root)
            self.split = base_name
        else:
            self.dataset_root = osp.normpath(dataset_root)
            root = osp.join(self.dataset_root, split)
            self.split = split

        super().__init__("AntiUAV300-IR", root, image_loader)
        self.sequence_list = self._get_sequence_list()
        if not self.sequence_list:
            raise RuntimeError(
                f"No Anti-UAV300 infrared sequences found under {self.root}. "
                "Expected <split>/<sequence>/infrared.json and extracted "
                "<split>/<sequence>/infrared/infraredI0000.jpg frames."
            )

        if seq_ids is not None:
            self.sequence_list = [self.sequence_list[index] for index in seq_ids]
        if data_fraction is not None:
            keep = max(1, int(round(len(self.sequence_list) * data_fraction)))
            self.sequence_list = random.sample(self.sequence_list, keep)

        self.sequence_meta_info = self._load_meta_info()
        self.seq_per_class = self._build_seq_per_class()
        self.class_list = sorted(self.seq_per_class.keys())

    def get_name(self):
        return "antiuav300"

    def has_class_info(self):
        return True

    def has_occlusion_info(self):
        return True

    def _get_sequence_list(self):
        label_files = sorted(glob.glob(osp.join(self.root, "*", "infrared.json")))
        return [osp.basename(osp.dirname(path)) for path in label_files]

    def _load_meta_info(self):
        return {
            sequence: OrderedDict(
                {
                    "object_class_name": "uav",
                    "motion_class": None,
                    "major_class": "uav",
                    "root_class": "uav",
                    "motion_adverb": None,
                }
            )
            for sequence in self.sequence_list
        }

    def _build_seq_per_class(self):
        return {"uav": list(range(len(self.sequence_list)))}

    def get_sequences_in_class(self, class_name):
        return self.seq_per_class[class_name]

    def _get_sequence_path(self, seq_id):
        return osp.join(self.root, self.sequence_list[seq_id])

    @staticmethod
    def _read_label(seq_path):
        label_path = osp.join(seq_path, "infrared.json")
        with open(label_path, "r", encoding="utf-8") as file:
            label = json.load(file)

        if "exist" not in label or "gt_rect" not in label:
            raise KeyError(f"Missing exist/gt_rect in {label_path}")

        exist = [bool(value) for value in label["exist"]]
        raw_rects = label["gt_rect"]
        if len(raw_rects) != len(exist):
            raise ValueError(
                f"gt_rect/exist length mismatch in {seq_path}: "
                f"{len(raw_rects)} vs {len(exist)}"
            )

        boxes = []
        clean_exist = []
        for rectangle, is_visible in zip(raw_rects, exist):
            valid_box = False
            box = [0.0, 0.0, 0.0, 0.0]
            if is_visible and isinstance(rectangle, (list, tuple)) and len(rectangle) >= 4:
                candidate = [float(value) for value in rectangle[:4]]
                if candidate[2] > 0 and candidate[3] > 0:
                    box = candidate
                    valid_box = True
            boxes.append(box)
            clean_exist.append(bool(is_visible and valid_box))

        return (
            torch.tensor(boxes, dtype=torch.float32),
            torch.tensor(clean_exist, dtype=torch.bool),
        )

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
        return osp.join(seq_path, "infrared", f"infraredI{int(frame_id):04d}.jpg")

    def _get_frame(self, seq_path, frame_id):
        frame_path = self._get_frame_path(seq_path, frame_id)
        if not osp.isfile(frame_path):
            raise FileNotFoundError(
                f"Missing extracted IR frame: {frame_path}. "
                "Run tools/framecut_ir.py before training."
            )
        return self.image_loader(frame_path)

    def get_class_name(self, seq_id):
        return "uav"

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
