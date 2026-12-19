import argparse
import csv
import glob
import json
import os
from pathlib import Path

import numpy as np


def iou_xywh(a, b):
    ax, ay, aw, ah = [float(x) for x in a]
    bx, by, bw, bh = [float(x) for x in b]
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = max(0.0, aw * ah) + max(0.0, bw * bh) - inter
    return inter / union if union > np.finfo(float).eps else 0.0


def to_box(item):
    if isinstance(item, np.ndarray):
        item = item.tolist()
    if isinstance(item, (list, tuple)) and len(item) == 4:
        vals = [float(x) for x in item]
        if vals[2] > 0 and vals[3] > 0:
            return vals
    return None


def official_rect_iou(pred, gt):
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    pxy2 = pred[:, :2] + pred[:, 2:]
    gxy2 = gt[:, :2] + gt[:, 2:]
    tl = np.maximum(pred[:, :2], gt[:, :2])
    br = np.minimum(pxy2, gxy2)
    wh = np.maximum(br - tl, 0.0)
    inter = wh[:, 0] * wh[:, 1]
    area_p = pred[:, 2] * pred[:, 3]
    area_g = gt[:, 2] * gt[:, 3]
    out = inter / (area_p + area_g - inter + np.finfo(float).eps)
    out = np.clip(out, 0.0, 1.0)
    gt_valid = np.all(gt > 0, axis=1)
    out[~gt_valid] = -1.0
    both_zero = np.all(pred == 0, axis=1) & np.all(gt == 0, axis=1)
    out[both_zero] = 1.0
    return out


def official_center_error(pred, gt):
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    cp = pred[:, :2] + (pred[:, 2:] - 1.0) / 2.0
    cg = gt[:, :2] + (gt[:, 2:] - 1.0) / 2.0
    err = np.sqrt(np.sum((cp - cg) ** 2, axis=1))
    both_zero = np.all(pred == 0, axis=1) & np.all(gt == 0, axis=1)
    err[both_zero] = 0.0
    return err


def load_labels(seq_dir):
    with open(os.path.join(seq_dir, "IR_label.json"), "r", encoding="utf-8") as f:
        label = json.load(f)
    if "gt" not in label or "exist" not in label:
        raise KeyError(f"{seq_dir}/IR_label.json lacks 'gt'/'exist'")
    return label


def load_result(path):
    with open(path, "r", encoding="utf-8") as f:
        try:
            payload = json.load(f)
            if isinstance(payload, dict) and "res" in payload:
                return payload["res"]
            if isinstance(payload, list):
                return payload
        except json.JSONDecodeError:
            pass
    with open(path, encoding="utf-8") as f:
        import io
        arr = np.loadtxt(io.StringIO(f.read().replace(",", " ")))
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr.tolist()


def state_accuracy(preds, label):
    values = []
    for pred, gt, exists in zip(preds, label["gt"], label["exist"]):
        pred_has_box = isinstance(pred, (list, tuple, np.ndarray)) and len(pred) == 4
        if not bool(exists):
            values.append(0.0 if pred_has_box else 1.0)
            continue

        if not isinstance(gt, (list, tuple, np.ndarray)) or len(gt) < 4:
            continue
        gt4 = [float(x) for x in gt[:4]]
        if sum(gt4) == 0:
            continue
        if pred_has_box:
            values.append(iou_xywh([float(x) for x in pred[:4]], gt4))
        else:
            values.append(0.0)
    return float(np.mean(values)) if values else 0.0


def curves(preds, label):
    n = min(len(preds), len(label["gt"]))
    pred_boxes = np.zeros((n, 4), dtype=np.float64)
    gt_boxes = np.zeros((n, 4), dtype=np.float64)
    for i in range(n):
        p = to_box(preds[i])
        g = to_box(label["gt"][i])
        if p is not None:
            pred_boxes[i] = p
        if g is not None:
            gt_boxes[i] = g
    if n:
        pred_boxes[0] = gt_boxes[0]
    ious = official_rect_iou(pred_boxes, gt_boxes)[:, None]
    errors = official_center_error(pred_boxes, gt_boxes)[:, None]
    thr_iou = np.linspace(0.0, 1.0, 21)[None, :]
    thr_ce = np.arange(0, 51)[None, :]
    succ = np.mean(ious > thr_iou, axis=0)
    prec = np.mean(errors <= thr_ce, axis=0)
    return succ, prec


def evaluate(dataset_root, split, result_dir):
    split_dir = Path(dataset_root) / split
    label_files = sorted(split_dir.glob("*/IR_label.json"))
    if not label_files:
        raise FileNotFoundError(f"No CST labels found in {split_dir}")

    seq_rows, sas, succs, precs = [], [], [], []
    for label_path in label_files:
        seq = label_path.parent.name
        result_path = Path(result_dir) / f"{seq}.txt"
        if not result_path.exists():
            raise FileNotFoundError(f"Missing result: {result_path}")
        label = load_labels(str(label_path.parent))
        preds = load_result(str(result_path))
        if len(preds) != len(label["gt"]):
            raise ValueError(
                f"{seq}: result/GT length mismatch {len(preds)} vs {len(label['gt'])}"
            )
        sa = state_accuracy(preds, label)
        succ, prec = curves(preds, label)
        sas.append(sa); succs.append(succ); precs.append(prec)
        seq_rows.append((seq, sa, float(np.mean(succ)), float(prec[20]), float(succ[10])))

    mean_succ = np.mean(np.stack(succs), axis=0)
    mean_prec = np.mean(np.stack(precs), axis=0)
    summary = {
        "mSA": float(np.mean(sas)),
        "Success_AUC": float(np.mean(mean_succ)),
        "Precision_20": float(mean_prec[20]),
        "Success_0.5": float(mean_succ[10]),
        "num_sequences": len(seq_rows),
    }
    return summary, seq_rows


def default_result_dir(project_root, tracker_param, run_id):
    return os.path.join(
        project_root, "output", "test", "tracking_results", "ostrack",
        f"{tracker_param}_{int(run_id):03d}",
    )


def main():
    import cst_eval_config as cfg
    project_root = str(Path(__file__).resolve().parents[1])
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=os.environ.get(
        "CSTANTIUAV_ROOT", cfg.DATASET_ROOT))
    parser.add_argument("--split", choices=["train", "val", "test"], default=cfg.SPLIT)
    parser.add_argument("--result-dir", default=None,
                        help="Evaluate one explicit tracker result directory.")
    parser.add_argument("--tracker-param", default=cfg.CONFIG)
    parser.add_argument("--run-id", type=int, default=None)
    parser.add_argument("--epoch-start", type=int, default=None)
    parser.add_argument("--epoch-end", type=int, default=None)
    parser.add_argument("--result-offset", type=int, default=None)
    parser.add_argument("--csv", default=None)
    args = parser.parse_args()
    if args.result_offset is None:
        args.result_offset = cfg.VAL_OFFSET if args.split == "val" else cfg.TEST_OFFSET
    if args.epoch_start is None and args.epoch_end is None:
        args.epoch_start = cfg.VAL_EPOCH_START if args.split == "val" else cfg.EPOCH
        args.epoch_end = cfg.VAL_EPOCH_END if args.split == "val" else cfg.EPOCH
    elif args.epoch_start is None or args.epoch_end is None or args.epoch_end < args.epoch_start:
        parser.error("Provide an ordered --epoch-start / --epoch-end pair")

    jobs = []
    if args.result_dir:
        jobs.append((None, args.result_dir))
    elif args.run_id is not None:
        jobs.append((None, default_result_dir(project_root, args.tracker_param, args.run_id)))
    elif args.epoch_start is not None and args.epoch_end is not None:
        for epoch in range(args.epoch_start, args.epoch_end + 1):
            run_id = args.result_offset + epoch
            jobs.append((epoch, default_result_dir(project_root, args.tracker_param, run_id)))
    else:
        parser.error("Give --result-dir, --run-id, or --epoch-start/--epoch-end")

    rows = []
    for epoch, result_dir in jobs:
        summary, _ = evaluate(args.root, args.split, result_dir)
        rows.append({"epoch": epoch, "result_dir": result_dir, **summary})
        tag = f"epoch {epoch:02d}" if epoch is not None else os.path.basename(result_dir)
        print(
            f"{tag}: mSA={summary['mSA']:.4f}  "
            f"Success(AUC)={summary['Success_AUC']:.4f}  "
            f"P@20={summary['Precision_20']:.4f}  "
            f"S@0.5={summary['Success_0.5']:.4f}"
        )

    if len(rows) > 1:
        best = max(rows, key=lambda x: x["mSA"])
        print("\nBest by mSA on requested split:")
        print(
            f"  epoch={best['epoch']}  mSA={best['mSA']:.4f}  "
            f"Success(AUC)={best['Success_AUC']:.4f}  P@20={best['Precision_20']:.4f}"
        )

    csv_path = args.csv
    if csv_path is None and len(rows) > 1:
        csv_path = os.path.join(project_root, "output", f"cst_{args.split}_checkpoint_metrics.csv")
    if csv_path:
        os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader(); writer.writerows(rows)
        print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
