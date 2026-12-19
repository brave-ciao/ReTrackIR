import argparse
import json
import os
import os.path as osp

import numpy as np

from antiuav_compare_eval import (
    evaluate_trackers,
    load_tracker_json,
    normalize_tracker_specs,
)
from lib.test.evaluation.antiuav410dataset import AntiUAV410Dataset


PROJECT_ROOT = osp.dirname(osp.abspath(__file__))

MANUAL_SPLIT = "test"
MANUAL_TRACKERS = []
MANUAL_REPORT_DIR = None
MAKE_PLOTS = True


ATT_KEYS = ["TC", "OV", "SV", "FM", "OC", "DBC", "TS", "SS", "MS", "NS"]
ATT_NAMES = {
    "TC": "Thermal Crossover",
    "OV": "Out-of-View",
    "SV": "Scale Variation",
    "FM": "Fast Motion",
    "OC": "Occlusion",
    "DBC": "Dynamic Background Clutter",
    "TS": "Tiny Size",
    "SS": "Small Size",
    "MS": "Medium Size",
    "NS": "Normal Size",
}


def load_410_attributes(split, sequence_names):
    att_root = osp.join(PROJECT_ROOT, "annos", split, "att")
    if not osp.isdir(att_root):
        raise FileNotFoundError(
            f"Anti-UAV410 attribute directory not found: {att_root}\n"
            "Expected annos/<split>/att under the project root."
        )

    attrs = {}
    for seq_name in sequence_names:
        path = osp.join(att_root, f"{seq_name}.txt")
        if not osp.isfile(path):
            raise FileNotFoundError(f"Missing Anti-UAV410 attribute file: {path}")
        try:
            arr = np.asarray(np.loadtxt(path, delimiter=","), dtype=float).reshape(-1)
        except Exception:
            arr = np.asarray(np.loadtxt(path), dtype=float).reshape(-1)
        if arr.size < len(ATT_KEYS):
            text = open(path, "r", encoding="utf-8").read().replace(",", " ")
            arr = np.fromstring(text, sep=" ", dtype=float).reshape(-1)
        if arr.size < len(ATT_KEYS):
            raise ValueError(f"Attribute vector too short in {path}: {arr.size}")
        attrs[seq_name] = [key for key, flag in zip(ATT_KEYS, arr[:len(ATT_KEYS)]) if flag > 0]
    return attrs


def choose_trackers(args):
    if args.trackers_json:
        return load_tracker_json(args.trackers_json, project_root=PROJECT_ROOT)

    if MANUAL_TRACKERS:
        return normalize_tracker_specs(MANUAL_TRACKERS, PROJECT_ROOT)

    pred = args.results_dir or os.environ.get("ANTIUAV410_PRED_DIR", "").strip()
    if pred:
        return normalize_tracker_specs([
            {"name": "Ours", "path": pred, "mode": 1}
        ], PROJECT_ROOT)

    raise RuntimeError(
        "No trackers configured. Edit MANUAL_TRACKERS in Evaluation_for_ALL.py, "
        "pass --trackers_json, or set ANTIUAV410_PRED_DIR."
    )


def main():
    parser = argparse.ArgumentParser(
        description="Anti-UAV410 SA/Success/Precision/Normalized-Precision multi-tracker evaluation."
    )
    parser.add_argument("--split", choices=["train", "val", "test"], default=MANUAL_SPLIT)
    parser.add_argument("--trackers_json", default=None,
                        help="JSON list/dict containing tracker name/path/mode/pattern.")
    parser.add_argument("--report_dir", default=MANUAL_REPORT_DIR)
    parser.add_argument("--results_dir", default=None)
    parser.add_argument("--no_plots", action="store_true")
    args = parser.parse_args()

    trackers = choose_trackers(args)
    dataset = AntiUAV410Dataset(split=args.split).get_sequence_list()
    att_root = osp.join(PROJECT_ROOT, "annos", args.split, "att")
    attributes = load_410_attributes(args.split, [seq.name for seq in dataset]) if osp.isdir(att_root) else {}

    report_dir = args.report_dir or osp.join(
        PROJECT_ROOT, "reports", "AntiUAV410", f"{args.split}_comparison"
    )

    print("Anti-UAV410 curve protocol: legacy Evaluation_for_ALL compatibility")
    print("  Success/Precision numbers stay compatible with the old evaluator.")
    print("  Normalized precision is added with the same frame convention.")
    print("  SA still follows Anti-UAV target-existence scoring.\n")

    evaluate_trackers(
        dataset,
        trackers,
        split=args.split,
        protocol="antiuav410_legacy",
        attributes_by_sequence=attributes,
        attribute_display=ATT_NAMES,
        report_dir=osp.abspath(report_dir),
        make_plots=MAKE_PLOTS and not args.no_plots,
    )


if __name__ == "__main__":
    main()
