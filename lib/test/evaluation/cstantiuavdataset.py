import glob
import os
import json
import os.path as osp
import re

import numpy as np

from lib.test.evaluation.data import BaseDataset, Sequence, SequenceList


def _natural_frame_key(path):
    stem = osp.splitext(osp.basename(path))[0]
    if stem.isdigit():
        return (0, int(stem))
    parts = re.split(r"(\d+)", stem)
    return (1, tuple(int(p) if p.isdigit() else p.lower() for p in parts))


class CSTAntiUAVDataset(BaseDataset):
    def __init__(self, split="test"):
        super().__init__()
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported CST split: {split}")
        self.split = split
        root = os.environ.get("CSTANTIUAV_ROOT", getattr(
            self.env_settings, "cstantiuav_path", "data/CST-AntiUAV"))
        self.base_path = osp.join(root, split)
        if not osp.isdir(self.base_path):
            raise FileNotFoundError(
                f"CST Anti-UAV split not found: {self.base_path}. "
                "Set CSTANTIUAV_ROOT or edit lib/test/evaluation/local.py."
            )
        label_files = sorted(glob.glob(osp.join(self.base_path, "*", "IR_label.json")))
        self.sequence_list = [osp.basename(osp.dirname(path)) for path in label_files]
        if not self.sequence_list:
            raise RuntimeError(f"No CST sequences found under {self.base_path}")

    def get_sequence_list(self):
        return SequenceList(
            [self._construct_sequence(sequence_name) for sequence_name in self.sequence_list]
        )

    @staticmethod
    def _parse_labels(label_path):
        with open(label_path, "r", encoding="utf-8") as file:
            label = json.load(file)
        if "gt" not in label or "exist" not in label:
            raise KeyError(f"{label_path} must contain official CST keys 'gt' and 'exist'")
        raw_boxes = label["gt"]
        existence = np.asarray(label["exist"], dtype=np.bool_)
        if len(raw_boxes) != len(existence):
            raise ValueError(
                f"gt/exist length mismatch in {label_path}: {len(raw_boxes)} vs {len(existence)}"
            )

        boxes = np.zeros((len(raw_boxes), 4), dtype=np.float64)
        for index, (raw_box, exists) in enumerate(zip(raw_boxes, existence)):
            if exists and isinstance(raw_box, (list, tuple)) and len(raw_box) >= 4:
                box = np.asarray(raw_box[:4], dtype=np.float64)
                if box[2] > 0 and box[3] > 0:
                    boxes[index] = box
                else:
                    existence[index] = False
            else:
                existence[index] = False
        return boxes, existence

    def _construct_sequence(self, sequence_name):
        sequence_path = osp.join(self.base_path, sequence_name)
        boxes, existence = self._parse_labels(osp.join(sequence_path, "IR_label.json"))
        frames = glob.glob(osp.join(sequence_path, "*.jpg"))
        frames.sort(key=_natural_frame_key)
        if len(frames) != len(boxes):
            raise ValueError(
                f"Frame/annotation length mismatch in {sequence_name}: {len(frames)} vs {len(boxes)}"
            )
        if len(frames) == 0:
            raise ValueError(f"Sequence {sequence_name} contains no jpg frames")
        if not existence[0]:
            raise ValueError(
                f"CST sequence {sequence_name} starts absent. The official SOT protocol "
                "requires a visible first-frame initialization."
            )

        return Sequence(
            sequence_name,
            frames,
            "cstantiuav",
            boxes,
            target_visible=existence,
        )

    def __len__(self):
        return len(self.sequence_list)
