import argparse
import os
import shutil
import sys

import torch


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DESTINATION = os.path.join(
    PROJECT_ROOT,
    "lib", "models", "ostrack", "pretrained_models",
    "vitb_384_mae_32x4_ep300", "OSTrack_ep0300.pth.tar",
)
OFFICIAL_MODELS = (
    "https://drive.google.com/drive/folders/"
    "1ttafo0O5S9DXK2PX0YqPvPrQ-HWJjhSy?usp=sharing"
)


def validate(path):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint.get("net", checkpoint)
    keys = {key[7:] if key.startswith("module.") else key for key in state}
    required = (
        "backbone.patch_embed.proj.weight",
        "backbone.pos_embed_z",
        "backbone.pos_embed_x",
        "box_head.conv1_ctr.0.weight",
    )
    missing = [key for key in required if key not in keys]
    if missing:
        raise RuntimeError(
            "This is not the expected full NON-CE OSTrack checkpoint. "
            f"Missing keys: {missing}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        help="Path to the downloaded NON-CE OSTrack-384 OSTrack_ep0300.pth.tar",
    )
    args = parser.parse_args()
    if not args.source:
        print("Download the NON-CE vitb_384_mae_32x4_ep300 model from:")
        print(OFFICIAL_MODELS)
        print("Then run: python tools/install_pretrained_384.py --source /path/to/OSTrack_ep0300.pth.tar")
        return 2
    source = os.path.abspath(os.path.expanduser(args.source))
    if not os.path.isfile(source):
        raise FileNotFoundError(source)
    validate(source)
    os.makedirs(os.path.dirname(DESTINATION), exist_ok=True)
    if source != DESTINATION:
        shutil.copy2(source, DESTINATION)
    print("Installed and validated:", DESTINATION)
    return 0


if __name__ == "__main__":
    sys.exit(main())
