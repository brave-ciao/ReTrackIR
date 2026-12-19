import os
import sys
import argparse

prj_path = os.path.join(os.path.dirname(__file__), '..')
if prj_path not in sys.path:
    sys.path.append(prj_path)

from lib.test.evaluation import get_dataset
from lib.test.evaluation.running import run_dataset
from lib.test.evaluation.tracker import Tracker

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')

TEST_EPOCH_START = 1
TEST_EPOCH_END = 15
RESULT_RUN_ID_OFFSET = 4000


def run_tracker(tracker_name, tracker_param, run_id=None, dataset_name='antiuav410', sequence=None, debug=0, threads=0,
                num_gpus=8):

    dataset = get_dataset(dataset_name)

    if sequence is not None:
        dataset = [dataset[sequence]]

    trackers = [Tracker(tracker_name, tracker_param, dataset_name, run_id)]

    run_dataset(dataset, trackers, debug, threads, num_gpus=num_gpus)


def main():
    parser = argparse.ArgumentParser(description='Run tracker on sequence or dataset.')
    parser.add_argument('--tracker_name', type=str, default='ostrack', help='Name of tracking method.')
    parser.add_argument('--tracker_param', type=str, default='antiuav410_ReTrackIR_384', help='Name of config file.')
    parser.add_argument('--runid', type=int, default=None, help='The run id.')
    parser.add_argument('--dataset_name', type=str, default='antiuav300_test',
                        help='Name of dataset (otb, nfs, uav, tpl, vot, tn, gott, gotv, lasot).')
    parser.add_argument('--sequence', type=str, default=None, help='Sequence number or name.')
    parser.add_argument('--debug', type=int, default=0, help='Debug level.')
    parser.add_argument('--threads', type=int, default=4, help='Number of threads.')
    parser.add_argument('--num_gpus', type=int, default=1)
    parser.add_argument('--epoch_start', type=int, default=TEST_EPOCH_START,
                        help='First checkpoint epoch to test (inclusive).')
    parser.add_argument('--epoch_end', type=int, default=TEST_EPOCH_END,
                        help='Last checkpoint epoch to test (inclusive).')
    parser.add_argument('--result_offset', type=int, default=RESULT_RUN_ID_OFFSET,
                        help='Result run id is this offset plus the real epoch.')
    parser.add_argument('--track_mode', choices=['LONG', 'SHORT'], default=None,
                        help='LONG allows empty boxes; SHORT always emits a box.')
    parser.add_argument('--ablation_mode', choices=['MAIN', 'COARSE'], default=None,
                        help='MAIN runs ReTrackIR. COARSE runs the OSTrack coarse path only.')

    args = parser.parse_args()

    try:
        seq_name = int(args.sequence)
    except:
        seq_name = args.sequence


    if args.epoch_end < args.epoch_start:
        parser.error('--epoch_end must be greater than or equal to --epoch_start')
    if args.track_mode:
        os.environ["TRACK_MODE"] = args.track_mode
    if args.ablation_mode:
        os.environ["ABLATION_MODE"] = args.ablation_mode

    for ep in range(args.epoch_start, args.epoch_end + 1):
        os.environ["EVAL_EPOCH"] = str(ep)
        run_tracker(
            args.tracker_name,
            args.tracker_param,
            run_id=args.result_offset + ep,
            dataset_name=args.dataset_name,
            sequence=seq_name,
            debug=args.debug,
            threads=args.threads,
            num_gpus=args.num_gpus
        )


if __name__ == '__main__':
    main()
