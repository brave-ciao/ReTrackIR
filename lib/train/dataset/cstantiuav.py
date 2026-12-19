import glob
import os
import json
import os.path as osp
import random
import re
from collections import OrderedDict

import torch

from lib.train.admin import env_settings
from lib.train.data import jpeg4py_loader
from .base_video_dataset import BaseVideoDataset


def _natural_frame_key(path):
    stem = osp.splitext(osp.basename(path))[0]
    if stem.isdigit():
        return (0, int(stem))
    parts = re.split(r"(\d+)", stem)
    return (1, tuple(int(p) if p.isdigit() else p.lower() for p in parts))


class CSTAntiUAV(BaseVideoDataset):
    def __init__(
        self,
        root=None,
        image_loader=jpeg4py_loader,
        split="train",
        seq_ids=None,
        data_fraction=None,
    ):
        dataset_root = root if root is not None else os.environ.get(
            "CSTANTIUAV_ROOT", getattr(env_settings(), "cstantiuav_dir", "data/CST-AntiUAV"))
        if osp.basename(osp.normpath(dataset_root)).lower() in ("train", "val", "test"):
            root = dataset_root
        else:
            root = osp.join(dataset_root, split)

        if not osp.isdir(root):
            raise FileNotFoundError(
                f"CST Anti-UAV split directory not found: {root}. "
                "Expected <CSTANTIUAV_ROOT>/{train,val,test}."
            )

        super().__init__(f"CSTAntiUAV-{split}", root, image_loader)
        self.split = split
        self.sequence_list = self._get_sequence_list()
        if not self.sequence_list:
            raise RuntimeError(f"No CST Anti-UAV sequences with IR_label.json found under {root}")

        if seq_ids is not None:
            self.sequence_list = [self.sequence_list[index] for index in seq_ids]
        if data_fraction is not None:
            keep = max(1, int(round(len(self.sequence_list) * data_fraction)))
            self.sequence_list = random.sample(self.sequence_list, keep)

        self._frame_paths_cache = {
            seq: self._list_frames(osp.join(self.root, seq)) for seq in self.sequence_list
        }
        self.sequence_meta_info = self._load_meta_info()
        self.seq_per_class = self._build_seq_per_class()
        self.class_list = sorted(self.seq_per_class.keys())

        for seq in self.sequence_list:
            seq_path = osp.join(self.root, seq)
            with open(osp.join(seq_path, "IR_label.json"), "r", encoding="utf-8") as f:
                label = json.load(f)
            n_gt = len(label.get("gt", []))
            n_exist = len(label.get("exist", []))
            n_frames = len(self._frame_paths_cache[seq])
            if n_gt != n_exist or n_gt != n_frames:
                raise ValueError(
                    f"CST sequence {seq} length mismatch: frames={n_frames}, "
                    f"gt={n_gt}, exist={n_exist}"
                )

    def get_name(self):
        return "cstantiuav"

    def has_class_info(self):
        return True

    def has_occlusion_info(self):
        return True

    def _get_sequence_list(self):
        label_files = sorted(glob.glob(osp.join(self.root, "*", "IR_label.json")))
        return [osp.basename(osp.dirname(path)) for path in label_files]

    @staticmethod
    def _list_frames(seq_path):
        frames = glob.glob(osp.join(seq_path, "*.jpg"))
        frames.sort(key=_natural_frame_key)
        return frames

    def _load_meta_info(self):
        return {
            sequence: self._read_meta(osp.join(self.root, sequence))
            for sequence in self.sequence_list
        }

    @staticmethod
    def _read_meta(seq_path):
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
        return {"uav": list(range(len(self.sequence_list)))}

    def get_sequences_in_class(self, class_name):
        return self.seq_per_class[class_name]

    def _get_sequence_path(self, seq_id):
        return osp.join(self.root, self.sequence_list[seq_id])

    @staticmethod
    def _read_label(seq_path):
        label_path = osp.join(seq_path, "IR_label.json")
        with open(label_path, "r", encoding="utf-8") as file:
            label = json.load(file)

        if "gt" not in label or "exist" not in label:
            raise KeyError(f"{label_path} must contain official CST keys 'gt' and 'exist'")

        exist = [bool(value) for value in label["exist"]]
        raw_rects = label["gt"]
        if len(raw_rects) != len(exist):
            raise ValueError(
                f"gt/exist length mismatch in {seq_path}: {len(raw_rects)} vs {len(exist)}"
            )

        boxes = []
        cleaned_exist = []
        for rectangle, is_visible in zip(raw_rects, exist):
            valid_box = (
                is_visible
                and isinstance(rectangle, (list, tuple))
                and len(rectangle) >= 4
            )
            if valid_box:
                box = [float(value) for value in rectangle[:4]]
                valid_box = box[2] > 0 and box[3] > 0
            if valid_box:
                boxes.append(box)
                cleaned_exist.append(True)
            else:
                boxes.append([0.0, 0.0, 0.0, 0.0])
                cleaned_exist.append(False)

        return (
            torch.tensor(boxes, dtype=torch.float32),
            torch.tensor(cleaned_exist, dtype=torch.bool),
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

    def _get_frame(self, seq_id, frame_id):
        frames = self._frame_paths_cache[self.sequence_list[seq_id]]
        if frame_id < 0 or frame_id >= len(frames):
            raise IndexError(
                f"Frame {frame_id} out of range for {self.sequence_list[seq_id]} ({len(frames)} frames)"
            )
        return self.image_loader(frames[frame_id])

    def get_class_name(self, seq_id):
        return "uav"

    def get_frames(self, seq_id, frame_ids, anno=None):
        frames = [self._get_frame(seq_id, frame_id) for frame_id in frame_ids]
        if anno is None:
            anno = self.get_sequence_info(seq_id)

        annotation_frames = {
            key: [value[frame_id, ...].clone() for frame_id in frame_ids]
            for key, value in anno.items()
        }
        metadata = self.sequence_meta_info[self.sequence_list[seq_id]]
        return frames, annotation_frames, metadata
