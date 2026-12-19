import glob
import json
import os
import os.path as osp
import re

import numpy as np

from lib.test.evaluation.data import BaseDataset, Sequence, SequenceList


class AntiUAV300Dataset(BaseDataset):

    _START_FRAME_CORRECTIONS = {
        "20190925_130434_1_2": 16,
    }

    def __init__(self, split="test"):
        super().__init__()
        split = str(split).lower()
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported Anti-UAV300 split: {split}")
        self.split = split
        self.base_path = osp.join(self.env_settings.antiuav300_path, split)
        label_files = sorted(glob.glob(osp.join(self.base_path, "*", "infrared.json")))
        self.sequence_list = [osp.basename(osp.dirname(path)) for path in label_files]
        if not self.sequence_list:
            raise RuntimeError(
                f"No Anti-UAV300 sequences found under {self.base_path}. "
                "Expected <sequence>/infrared.json."
            )

    def get_sequence_list(self):
        return SequenceList(
            [self._construct_sequence(sequence_name) for sequence_name in self.sequence_list]
        )

    @staticmethod
    def _parse_labels(label_path):
        with open(label_path, "r", encoding="utf-8") as file:
            label = json.load(file)

        raw_boxes = label.get("gt_rect")
        raw_exist = label.get("exist")
        if not isinstance(raw_boxes, list) or not isinstance(raw_exist, list):
            raise ValueError(f"Invalid Anti-UAV annotation: {label_path}")
        if len(raw_boxes) != len(raw_exist):
            raise ValueError(
                f"gt_rect/exist length mismatch in {label_path}: "
                f"{len(raw_boxes)} vs {len(raw_exist)}"
            )

        existence = np.asarray([bool(v) for v in raw_exist], dtype=np.bool_)
        boxes = np.zeros((len(raw_boxes), 4), dtype=np.float64)
        for index, (raw_box, exists) in enumerate(zip(raw_boxes, existence)):
            if exists and isinstance(raw_box, (list, tuple)) and len(raw_box) >= 4:
                box = np.asarray(raw_box[:4], dtype=np.float64)
                if np.isfinite(box).all() and box[2] > 0 and box[3] > 0:
                    boxes[index] = box
                else:
                    existence[index] = False
            else:
                existence[index] = False
        return boxes, existence

    @staticmethod
    def _frame_index(path):
        match = re.search(r"infraredI(\d+)\.jpg$", osp.basename(path), re.IGNORECASE)
        if match is None:
            raise ValueError(f"Unexpected Anti-UAV300 frame name: {path}")
        return int(match.group(1))

    def _official_start_index(self, sequence_name, existence):
        if sequence_name in self._START_FRAME_CORRECTIONS:
            start = int(self._START_FRAME_CORRECTIONS[sequence_name])
            if start < 0 or start >= len(existence):
                raise ValueError(f"Invalid corrected start frame for {sequence_name}: {start}")
            if not existence[start]:
                raise ValueError(
                    f"Corrected start frame {start} is not visible for {sequence_name}. "
                    "Please verify the downloaded annotation revision."
                )
            return start

        visible_ids = np.flatnonzero(existence)
        if visible_ids.size == 0:
            raise ValueError(f"No visible UAV frame in sequence {sequence_name}")
        return int(visible_ids[0])

    def _construct_sequence(self, sequence_name):
        sequence_path = osp.join(self.base_path, sequence_name)
        boxes, existence = self._parse_labels(osp.join(sequence_path, "infrared.json"))

        frame_dir = osp.join(sequence_path, "infrared")
        frames = glob.glob(osp.join(frame_dir, "infraredI*.jpg"))
        frames.sort(key=self._frame_index)
        if len(frames) != len(boxes):
            raise ValueError(
                f"Frame/annotation length mismatch in {sequence_name}: "
                f"{len(frames)} extracted IR frames vs {len(boxes)} annotations. "
                "Run tools/framecut_ir.py and inspect any extraction warnings."
            )

        frame_ids = [self._frame_index(path) for path in frames]
        expected = list(range(len(frames)))
        if frame_ids != expected:
            raise ValueError(
                f"Non-contiguous extracted frame indices in {sequence_name}. "
                "Expected infraredI0000.jpg ... without gaps."
            )

        start_index = self._official_start_index(sequence_name, existence)
        init_data = {start_index: {"bbox": boxes[start_index].tolist()}}

        return Sequence(
            sequence_name,
            frames,
            "antiuav300",
            boxes,
            init_data=init_data,
            target_visible=existence,
        )

    def __len__(self):
        return len(self.sequence_list)
