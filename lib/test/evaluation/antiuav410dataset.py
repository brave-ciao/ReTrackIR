import glob
import json
import os
import os.path as osp

import numpy as np

from lib.test.evaluation.data import BaseDataset, Sequence, SequenceList


class AntiUAV410Dataset(BaseDataset):

    def __init__(self, split="test"):
        super().__init__()
        self.split = split
        self.base_path = osp.join(self.env_settings.antiuav410_path, split)
        label_files = sorted(glob.glob(osp.join(self.base_path, "*", "IR_label.json")))
        self.sequence_list = [osp.basename(osp.dirname(path)) for path in label_files]

    def get_sequence_list(self):
        return SequenceList(
            [self._construct_sequence(sequence_name) for sequence_name in self.sequence_list]
        )

    @staticmethod
    def _parse_labels(label_path):
        with open(label_path, "r", encoding="utf-8") as file:
            label = json.load(file)
        raw_boxes = label["gt_rect"]
        existence = np.asarray(label["exist"], dtype=np.bool_)
        if len(raw_boxes) != len(existence):
            raise ValueError(
                f"gt_rect/exist length mismatch in {label_path}: "
                f"{len(raw_boxes)} vs {len(existence)}"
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
        boxes, existence = self._parse_labels(
            osp.join(sequence_path, "IR_label.json")
        )

        frame_names = [name for name in os.listdir(sequence_path) if name.endswith(".jpg")]
        frame_names.sort(key=lambda name: int(osp.splitext(name)[0]))
        frames = [osp.join(sequence_path, name) for name in frame_names]
        if len(frames) != len(boxes):
            raise ValueError(
                f"Frame/annotation length mismatch in {sequence_name}: "
                f"{len(frames)} vs {len(boxes)}"
            )
        if not existence[0]:
            raise ValueError(
                f"Sequence {sequence_name} starts with an absent target and cannot "
                "initialize a single-object tracker from frame 1."
            )

        return Sequence(
            sequence_name,
            frames,
            "antiuav410",
            boxes,
            target_visible=existence,
        )

    def __len__(self):
        return len(self.sequence_list)
