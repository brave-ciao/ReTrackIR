import argparse
import json
import os
import os.path as osp

from antiuav_compare_eval import (
    evaluate_trackers,
    load_tracker_json,
    normalize_tracker_specs,
)
from lib.test.evaluation.antiuav300dataset import AntiUAV300Dataset
from lib.test.evaluation.environment import env_settings


PROJECT_ROOT = osp.dirname(osp.abspath(__file__))

MANUAL_SPLIT = "test"
MANUAL_TRACKERS = []
MANUAL_REPORT_DIR = None
MAKE_PLOTS = True


def infer_results_dir(config, run_id):
    return osp.join(
        PROJECT_ROOT,
        "output", "test", "tracking_results", "ostrack",
        f"{config}_{int(run_id):03d}",
    )


def load_attributes(path):
    if not path or not osp.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {str(k): list(v) for k, v in data.items()}


def build_attribute_display(attributes):
    tags = sorted({tag for vals in attributes.values() for tag in vals})
    known = {
        "FM": "Fast Motion",
        "SV": "Scale Variation",
        "OV": "Out-of-View",
        "OC": "Occlusion",
        "TC": "Thermal Crossover",
        "TC-EASY": "Thermal Crossover - Easy",
        "TC-MID": "Thermal Crossover - Mid",
        "TC-HARD": "Thermal Crossover - Hard",
        "LI": "Low Illumination",
        "LR": "Low Resolution",
    }
    return {tag: known.get(tag, tag) for tag in tags}


def antiuav300_raw_alignment(root, split, dataset):
    raw_lengths = {}
    start_offsets = {}
    for seq in dataset:
        anno_path = osp.join(root, split, seq.name, "infrared.json")
        with open(anno_path, "r", encoding="utf-8") as f:
            anno = json.load(f)
        raw_len = len(anno["exist"])
        eval_len = len(seq.ground_truth_rect)
        offset = raw_len - eval_len
        if offset < 0:
            raise ValueError(f"Invalid raw/eval lengths for {seq.name}: {raw_len} / {eval_len}")
        raw_lengths[seq.name] = raw_len
        start_offsets[seq.name] = offset
    return raw_lengths, start_offsets


def choose_trackers(args):
    if args.trackers_json:
        return load_tracker_json(args.trackers_json, project_root=PROJECT_ROOT)
    if MANUAL_TRACKERS:
        return normalize_tracker_specs(MANUAL_TRACKERS, PROJECT_ROOT)

    if args.results_dir:
        return normalize_tracker_specs([
            {"name": args.tracker_name, "path": args.results_dir, "mode": args.mode}
        ], PROJECT_ROOT)

    if args.run_id is not None:
        return normalize_tracker_specs([
            {
                "name": args.tracker_name,
                "path": infer_results_dir(args.config, args.run_id),
                "mode": args.mode,
            }
        ], PROJECT_ROOT)

    pred = os.environ.get("ANTIUAV300_PRED_DIR", "").strip()
    if pred:
        return normalize_tracker_specs([
            {"name": args.tracker_name, "path": pred, "mode": args.mode}
        ], PROJECT_ROOT)

    raise RuntimeError(
        "No trackers configured. Edit MANUAL_TRACKERS, use --trackers_json, "
        "provide --results_dir/--run_id, or set ANTIUAV300_PRED_DIR."
    )


def main():
    parser = argparse.ArgumentParser(description="Evaluate Anti-UAV300 IR results.")
    parser.add_argument("--split", choices=["train", "val", "test"], default=MANUAL_SPLIT)
    parser.add_argument("--results_dir", default=None,
                        help="Single-tracker result directory containing <sequence>.txt.")
    parser.add_argument("--config", default="antiuav410_ReTrackIR_384")
    parser.add_argument("--run_id", type=int, default=None)
    parser.add_argument("--tracker_name", default="Ours")
    parser.add_argument("--mode", type=int, choices=[1, 2], default=1,
                        help="1=xywh, 2=xyxy for single-tracker mode.")
    parser.add_argument("--trackers_json", default=None,
                        help="Multi-tracker JSON config. Overrides single-tracker args.")
    parser.add_argument("--attributes_json", default=None,
                        help="Default: $ANTIUAV300_ROOT/label_new/<split>.json")
    parser.add_argument("--report_dir", default=MANUAL_REPORT_DIR)
    parser.add_argument("--no_plots", action="store_true")
    parser.add_argument("--plots", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    trackers = choose_trackers(args)
    dataset = AntiUAV300Dataset(split=args.split).get_sequence_list()
    root = env_settings().antiuav300_path

    attributes_path = args.attributes_json or osp.join(root, "label_new", f"{args.split}.json")
    attributes = load_attributes(attributes_path) if args.attributes_json or osp.isfile(attributes_path) else {}
    attribute_display = build_attribute_display(attributes)
    raw_lengths, start_offsets = antiuav300_raw_alignment(root, args.split, dataset)

    report_dir = args.report_dir or osp.join(
        PROJECT_ROOT, "reports", "AntiUAV300", f"{args.split}_comparison"
    )

    print("Anti-UAV300 evaluation protocol:")
    print("  SA: present IoU + absent-state correctness, macro-averaged by sequence")
    print("  Success / Precision / Norm Precision: GT-present frames only")
    print("  Downloaded full-video results are auto-sliced to the official start frame.\n")

    evaluate_trackers(
        dataset,
        trackers,
        split=args.split,
        protocol="present_only",
        attributes_by_sequence=attributes,
        attribute_display=attribute_display,
        report_dir=osp.abspath(report_dir),
        raw_lengths=raw_lengths,
        start_offsets=start_offsets,
        make_plots=MAKE_PLOTS and not args.no_plots,
    )


if __name__ == "__main__":
    main()
