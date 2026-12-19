import argparse
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from lib.test.evaluation import get_dataset
from lib.test.evaluation.running import run_dataset
from lib.test.evaluation.tracker import Tracker

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

DEFAULT_CONFIG = "antiuav410_ReTrackIR_384"


def run_tracker(tracker_name, tracker_param, run_id, dataset_name, sequence=None,
                debug=0, threads=4, num_gpus=1):
    dataset = get_dataset(dataset_name)
    if sequence is not None:
        dataset = [dataset[sequence]]
    trackers = [Tracker(tracker_name, tracker_param, dataset_name, run_id)]
    run_dataset(dataset, trackers, debug, threads, num_gpus=num_gpus)


def main():
    parser = argparse.ArgumentParser(description="Test ReTrackIR on the Anti-UAV infrared split using the Anti-UAV410 checkpoint.")
    parser.add_argument("--tracker_name", default="ostrack")
    parser.add_argument("--tracker_param", default=DEFAULT_CONFIG)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--sequence", default=None,
                        help="Optional sequence name or integer index.")
    parser.add_argument("--debug", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--epoch_start", type=int, default=14)
    parser.add_argument("--epoch_end", type=int, default=15)
    parser.add_argument("--result_offset", type=int, default=None,
                        help="Default: val=3000, test=4000, train=2000.")
    parser.add_argument("--track_mode", choices=["LONG", "SHORT"], default=None)
    parser.add_argument("--ablation_mode", choices=["MAIN", "COARSE"], default=None)
    args = parser.parse_args()

    if args.epoch_end < args.epoch_start:
        parser.error("--epoch_end must be >= --epoch_start")

    try:
        sequence = int(args.sequence) if args.sequence is not None else None
    except ValueError:
        sequence = args.sequence

    if args.track_mode:
        os.environ["TRACK_MODE"] = args.track_mode
    if args.ablation_mode:
        os.environ["ABLATION_MODE"] = args.ablation_mode

    default_offsets = {"train": 2000, "val": 3000, "test": 4000}
    offset = default_offsets[args.split] if args.result_offset is None else args.result_offset
    dataset_name = f"antiuav300_{args.split}"

    print(f"Anti-UAV300 split: {args.split}")
    print(f"Dataset key: {dataset_name}")
    print(f"Checkpoint epochs: {args.epoch_start}..{args.epoch_end}")
    print(f"Result run ids: {offset + args.epoch_start}..{offset + args.epoch_end}")

    for epoch in range(args.epoch_start, args.epoch_end + 1):
        os.environ["EVAL_EPOCH"] = str(epoch)
        run_tracker(
            args.tracker_name,
            args.tracker_param,
            run_id=offset + epoch,
            dataset_name=dataset_name,
            sequence=sequence,
            debug=args.debug,
            threads=args.threads,
            num_gpus=args.num_gpus,
        )


if __name__ == "__main__":
    main()
