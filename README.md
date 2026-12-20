# ReTrackIR

Official implementation of **ReTrackIR: Decoupled State Estimation and Verified Reacquisition for Infrared Anti-UAV Tracking**. Both variants build on [OSTrack](https://github.com/botaoye/OSTrack) with a ViT-B/16 backbone and a CENTER head.

[Decoupled State Estimation (DSE)](lib/models/ostrack/ostrack.py) separately estimates UAV presence in the search crop and the quality of the predicted box. During recovery, [Recovery-Oriented Thermal Representation (RTR)](lib/models/ostrack/recovery.py) combines multilevel features, local thermal details, and target–context correlations. [Distractor-Aware Verified Reacquisition (DVR)](lib/test/tracker/ostrack.py) uses [pairwise ranking](lib/train/actors/ostrack.py) to distinguish the UAV from similar heat sources. A recovery candidate guides subsequent searches only after temporal confirmation and cross-path verification.

## 🚀 ReTrackIR Downloads

| Download | Contents |
| --- | --- |
| [ReTrackIR Test Results (.txt)](https://pan.baidu.com/s/1ukkBPAA3sa6HNCWEIrEW-w?pwd=0711) | Per-sequence predictions on Anti-UAV, Anti-UAV410, and CST Anti-UAV |
| [Trained ReTrackIR Models (.pth.tar)](https://pan.baidu.com/s/11-D23avtRCpuhiRHCmIi5w?pwd=0711) | ReTrackIR-256 and ReTrackIR-384 checkpoints fine-tuned on Anti-UAV410 and CST Anti-UAV |

## Installation

The reference environment uses Python 3.10.4 on Linux x86-64 with PyTorch `2.14.0+cu130` and torchvision `0.29.0+cu130`. GPU training and evaluation require an NVIDIA driver compatible with CUDA 13.0. Install the [matching PyTorch wheels](https://pytorch.org/get-started/previous-versions/) before installing the remaining dependencies. Run all commands in Bash from the repository root.

```bash
conda create -n retrackir python=3.10.4 pip -y
conda activate retrackir
python -m pip install torch==2.14.0+cu130 torchvision==0.29.0+cu130 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

## Data and checkpoints

ReTrackIR uses only thermal infrared frames. Each dataset root contains the split folders. To use a different root, set the environment variable in the table.

| Dataset | Download | Default root | Environment variable |
| --- | --- | --- | --- |
| [Anti-UAV410](https://github.com/HwangBo94/Anti-UAV410) | [Google Drive](https://drive.google.com/uc?export=download&id=1zsdazmKS3mHaEZWS2BnqbYHPEcIaH5WR) · [Baidu Netdisk](https://pan.baidu.com/s/1R-L9gKIRowMgjjt52n48-g?pwd=a410) (`a410`) | `data/Anti-UAV410` | `ANTIUAV410_ROOT` |
| [Anti-UAV](https://github.com/ucas-vg/Anti-UAV) | [Google Drive](https://drive.google.com/uc?export=download&id=1NPYaop35ocVTYWHOYQQHn8YHsM9jmLGr) · [Baidu Netdisk](https://pan.baidu.com/s/1A1-ynecLWfkEetRsPnh6rw?pwd=u4ca) (`u4ca`) | `data/Anti-UAV` | `ANTIUAV300_ROOT` |
| [CST Anti-UAV](https://github.com/PCwenyue/CST-Anti-UAV) | [Google Drive 1](https://drive.google.com/drive/folders/13DIRzt1pC2c4Dhyi6yFhHBeMFoKPQtxU?usp=sharing) + [2](https://drive.google.com/drive/folders/132CBS47zNjQemhBXGKTEsHdTgwiGzMub?usp=sharing) · [Baidu Netdisk](https://pan.baidu.com/s/1mwGkvmQHoy5MhUCPvN26xA?pwd=nayi) (`nayi`) | `data/CST-AntiUAV` | `CSTANTIUAV_ROOT` |

Store each sequence under `<root>/<split>/<sequence>/`.

- **Anti-UAV410** uses `IR_label.json` with `gt_rect` and `exist`, and numbered frames starting at `000001.jpg`.
- **Anti-UAV** uses `infrared.json` with `gt_rect` and `exist`. Run `python tools/framecut_ir.py` to extract `infrared.mp4` into frames starting at `infrared/infraredI0000.jpg`.
- **CST Anti-UAV** uses `IR_label.json` with `gt` and `exist`, and numbered JPG frames. For Google Drive, download **both** parts. Keep `.z01` through `.z10` and `.zip` together, then extract `CST-AntiUAV.zip`.

### ReTrackIR checkpoints

At each resolution, **Anti-UAV410 and Anti-UAV share the same checkpoint**. We use Anti-UAV for evaluation only. Both training runs start from the corresponding OSTrack weights.

| Fine-tuning split | Test sets | ReTrackIR-256 | ReTrackIR-384 |
| --- | --- | --- | --- |
| Anti-UAV410 train | Anti-UAV410, Anti-UAV | [`antiuav410_ReTrackIR_256`](experiments/ostrack/antiuav410_ReTrackIR_256.yaml) | [`antiuav410_ReTrackIR_384`](experiments/ostrack/antiuav410_ReTrackIR_384.yaml) |
| CST Anti-UAV train | CST Anti-UAV | [`cstantiuav_ReTrackIR_256`](experiments/ostrack/cstantiuav_ReTrackIR_256.yaml) | [`cstantiuav_ReTrackIR_384`](experiments/ostrack/cstantiuav_ReTrackIR_384.yaml) |

To evaluate a trained ReTrackIR model, place its checkpoint in `output/checkpoints/train/ostrack/<config>/` and skip to [Evaluation](#evaluation). Use the configuration name from the table without `.yaml`. ReTrackIR keeps OSTrack's checkpoint filenames, as shown here for ReTrackIR-384 at epoch 15.

```text
output/checkpoints/train/ostrack/antiuav410_ReTrackIR_384/OSTrack_ep0015.pth.tar
output/checkpoints/train/ostrack/cstantiuav_ReTrackIR_384/OSTrack_ep0015.pth.tar
```

## Training

### OSTrack pretrained weights

For fine-tuning, download the full OSTrack checkpoint **without candidate elimination** from the [official model collection](https://drive.google.com/drive/folders/1ttafo0O5S9DXK2PX0YqPvPrQ-HWJjhSy?usp=sharing). The links below point to the two files directly. Both are named `OSTrack_ep0300.pth.tar`, so keep them in separate folders.

| Model | Template | Search | Parameters | Download | Save under |
| --- | --- | --- | --- | --- | --- |
| ReTrackIR-256 | 128 × 128 | 256 × 256 | 94.23 M | [OSTrack-256](https://drive.google.com/uc?export=download&id=1lpmc5DhZTIluKdvawvt-5iOpLZtcRjm4) | `weights/vitb_256_mae_32x4_ep300/` |
| ReTrackIR-384 | 192 × 192 | 384 × 384 | 94.53 M | [OSTrack-384](https://drive.google.com/uc?export=download&id=1rTD1W_gr1VNsPg-rjQHN5t2VfI7_Kk3n) | `weights/vitb_384_mae_32x4_ep300/` |

Set `SIZE` to `256` or `384`. The installer checks the checkpoint and copies it to `lib/models/ostrack/pretrained_models/`.

```bash
SIZE=384
PYTHONPATH=. python "tools/install_pretrained_${SIZE}.py" \
  --source "weights/vitb_${SIZE}_mae_32x4_ep300/OSTrack_ep0300.pth.tar"
```

### Fine-tuning

Run either or both training commands in the same shell.

```bash
# Train on Anti-UAV410 for both Anti-UAV410 and Anti-UAV evaluation
python tracking/train.py --script ostrack --config "antiuav410_ReTrackIR_${SIZE}" \
  --save_dir ./output --mode single

# Train on CST Anti-UAV
python tracking/train.py --script ostrack --config "cstantiuav_ReTrackIR_${SIZE}" \
  --save_dir ./output --mode single
```

The [training configurations](experiments/ostrack/) use AdamW, a batch size of 16, and 15 epochs. The trainer saves a checkpoint after each epoch and resumes from the latest one for the selected configuration. The default training configuration is `antiuav410_ReTrackIR_384`.

## Evaluation

Set `SIZE` to `256` or `384` and `EPOCH` to the checkpoint epoch. Run the desired benchmark commands in the same shell. The offsets keep predictions for each benchmark separate. The dataset key `antiuav300_test` selects the Anti-UAV test split.

```bash
SIZE=384
EPOCH=15
ANTI="antiuav410_ReTrackIR_${SIZE}"
CST="cstantiuav_ReTrackIR_${SIZE}"
RESULTS=output/test/tracking_results/ostrack
```

### Anti-UAV410

```bash
python tracking/test.py --tracker_param "$ANTI" --dataset_name antiuav410 \
  --epoch_start "$EPOCH" --epoch_end "$EPOCH" --result_offset 1000 --threads 0
python Evaluation_for_ALL.py --results_dir "$RESULTS/${ANTI}_$((1000 + EPOCH))" \
  --report_dir "reports/AntiUAV410/${SIZE}_ep${EPOCH}" --no_plots
```

### Anti-UAV

```bash
python tracking/test.py --tracker_param "$ANTI" --dataset_name antiuav300_test \
  --epoch_start "$EPOCH" --epoch_end "$EPOCH" --result_offset 4000 --threads 0
python Evaluation_AntiUAV300.py --results_dir "$RESULTS/${ANTI}_$((4000 + EPOCH))" \
  --report_dir "reports/AntiUAV/${SIZE}_ep${EPOCH}" --no_plots
```

### CST Anti-UAV

```bash
python tracking/test.py --tracker_param "$CST" --dataset_name cstantiuav_test \
  --epoch_start "$EPOCH" --epoch_end "$EPOCH" --result_offset 9200 --threads 0
python tracking/eval_cstantiuav.py --split test --tracker-param "$CST" \
  --epoch-start "$EPOCH" --epoch-end "$EPOCH" --csv "reports/CST-AntiUAV/${SIZE}_ep${EPOCH}/summary.csv"
```

### Outputs

Each evaluator writes `reports/<benchmark>/<size>_ep<epoch>/summary.csv`. Anti-UAV and Anti-UAV410 report AUC, precision at 20 pixels, normalized precision at 0.20, and state accuracy (SA). The CST evaluator reports SA as `mSA` alongside AUC and precision at 20 pixels.

The tracker saves predictions under `output/test/tracking_results/ostrack/<config>_<offset + epoch>/`. Each `<sequence>.txt` contains JSON. The `res` field stores `[x, y, width, height]` in pixels or `[]` for target absence. Reruns skip sequences with existing results.

## Acknowledgments

We thank Botao Ye and colleagues for [OSTrack](https://github.com/botaoye/OSTrack). The original MIT license is included in [LICENSE](LICENSE). The ViT implementation builds on [timm](https://github.com/huggingface/pytorch-image-models), copyright 2021 Ross Wightman. [Distributed utilities](lib/utils/misc.py) © Facebook, Inc. and its affiliates. All rights reserved.
