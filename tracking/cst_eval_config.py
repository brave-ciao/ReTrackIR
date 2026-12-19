import os
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = os.environ.get("CSTANTIUAV_ROOT", str(PROJECT_ROOT / "data" / "CST-AntiUAV"))
SIZE = int(os.environ.get("RETRACKIR_SIZE", "384"))
if SIZE not in (256, 384):
    raise ValueError("RETRACKIR_SIZE must be 256 or 384")
CONFIG = f"cstantiuav_ReTrackIR_{SIZE}"
SPLIT = "test"
EPOCH = 1
VAL_EPOCH_START = 1
VAL_EPOCH_END = 15
VAL_OFFSET = 9100
TEST_OFFSET = 9200
SEED = 42
THREADS = 4
NUM_GPUS = 1
GPU = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
ANNOS_ROOT = None
OUTPUT_DIR = None
EXPORT_PNG = True
EXPORT_PDF = True
EXPORT_SVG = True
DPI = 300
PRECISION_LEGEND = "P@20"
ALLOW_FRAME_LABEL_ATTRIBUTE_FALLBACK = False
STRICT_RESULTS = True
CHALLENGE_ORDER = ["CDB", "DBC", "FM", "SV", "OV", "OC", "TC", "overall"]
SCALE_ORDER = ["TS", "SS", "MS", "NS"]

def result_dir(split, epoch):
    if split not in ("val", "test"):
        raise ValueError("Automatic result paths support val/test only")
    offset = VAL_OFFSET if split == "val" else TEST_OFFSET
    return PROJECT_ROOT / "output/test/tracking_results/ostrack" / f"{CONFIG}_{offset + int(epoch):03d}"

TRACKERS = [
    dict(name=f"ReTrackIR-{SIZE}", path=str(result_dir(SPLIT, EPOCH)), format="auto", box_mode="xywh", pattern="{seq}.txt", highlight=True),
]
