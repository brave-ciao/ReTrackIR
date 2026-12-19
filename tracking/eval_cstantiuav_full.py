from __future__ import annotations

import argparse
import csv
import importlib.util
import io
import json
import math
import os
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps, ImageDraw


ATTRIBUTES = OrderedDict([
    ("OC", "Occlusion"),
    ("OV", "Out-of-View"),
    ("SV", "Scale Variation"),
    ("TC", "Thermal Crossover"),
    ("DBC", "Dynamic Background Clutter"),
    ("CDB", "Complex Dynamic Background"),
    ("FM", "Fast Motion"),
    ("TS", "Tiny Size"),
    ("SS", "Small Size"),
    ("MS", "Medium Size"),
    ("NS", "Normal Size"),
])
ATTR_KEYS = list(ATTRIBUTES.keys())
ATTR_NAMES = list(ATTRIBUTES.values())
NBINS_IOU = 21
NBINS_CE = 51
THR_IOU = np.linspace(0.0, 1.0, NBINS_IOU)
THR_CE = np.arange(0, NBINS_CE)


def _load_config(project_root: Path):
    cfg_path = project_root / "tracking" / "cst_eval_config.py"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config: {cfg_path}")
    spec = importlib.util.spec_from_file_location("cst_eval_config", str(cfg_path))
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _as_box(item: Any) -> Optional[List[float]]:
    if isinstance(item, np.ndarray):
        item = item.tolist()
    if isinstance(item, (list, tuple)) and len(item) >= 4:
        try:
            vals = [float(x) for x in item[:4]]
        except (TypeError, ValueError):
            return None
        if all(np.isfinite(vals)):
            return vals
    return None


def _iou_xywh(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay, aw, ah = [float(x) for x in a[:4]]
    bx, by, bw, bh = [float(x) for x in b[:4]]
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = max(0.0, aw * ah) + max(0.0, bw * bh) - inter
    return inter / union if union > np.finfo(float).eps else 0.0


def _rect_iou_official(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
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
    iou = inter / (area_p + area_g - inter + np.finfo(float).eps)
    iou = np.clip(iou, 0.0, 1.0)
    gt_valid = np.all(gt > 0, axis=1)
    iou[~gt_valid] = -1.0
    both_zero = np.all(pred == 0, axis=1) & np.all(gt == 0, axis=1)
    iou[both_zero] = 1.0
    return iou


def _center_error_official(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    cp = pred[:, :2] + (pred[:, 2:] - 1.0) / 2.0
    cg = gt[:, :2] + (gt[:, 2:] - 1.0) / 2.0
    err = np.sqrt(np.sum((cp - cg) ** 2, axis=1))
    both_zero = np.all(pred == 0, axis=1) & np.all(gt == 0, axis=1)
    err[both_zero] = 0.0
    return err


def _curves(preds: Sequence[Any], label: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    n = min(len(preds), len(label["gt"]))
    pred_boxes = np.zeros((n, 4), dtype=np.float64)
    gt_boxes = np.zeros((n, 4), dtype=np.float64)
    for i in range(n):
        p = _as_box(preds[i])
        g = _as_box(label["gt"][i])
        if p is not None:
            pred_boxes[i] = p
        if g is not None:
            gt_boxes[i] = g
    if n:
        pred_boxes[0] = gt_boxes[0]
    ious = _rect_iou_official(pred_boxes, gt_boxes)[:, None]
    errors = _center_error_official(pred_boxes, gt_boxes)[:, None]
    succ = np.mean(ious > THR_IOU[None, :], axis=0)
    prec = np.mean(errors <= THR_CE[None, :], axis=0)
    return succ, prec


def _state_accuracy(preds: Sequence[Any], label: Dict[str, Any]) -> float:
    vals: List[float] = []
    for pred, gt, exists in zip(preds, label["gt"], label["exist"]):
        pred_is_box = isinstance(pred, (list, tuple, np.ndarray)) and len(pred) >= 4
        if not bool(exists):
            vals.append(0.0 if pred_is_box else 1.0)
            continue
        gt4 = _as_box(gt)
        if gt4 is None or sum(gt4) == 0:
            continue
        if pred_is_box:
            p4 = _as_box(pred)
            vals.append(_iou_xywh(p4, gt4) if p4 is not None else 0.0)
        else:
            vals.append(0.0)
    return float(np.mean(vals)) if vals else 0.0


def _load_label(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        label = json.load(f)
    if "gt" not in label or "exist" not in label:
        raise KeyError(f"{path} lacks gt/exist")
    if not label["gt"] or len(label["gt"]) != len(label["exist"]):
        raise ValueError(f"{path}: empty or mismatched gt/exist")
    return label


def _load_text_result(path: Path) -> List[Any]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    arr = np.loadtxt(io.StringIO(text.replace(",", " ")))
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr.tolist()


def _load_result(path: Path, fmt: str = "auto") -> List[Any]:
    if fmt not in {"auto", "json", "text"}:
        raise ValueError(f"Unknown result format: {fmt}")
    if fmt in {"auto", "json"}:
        try:
            with path.open("r", encoding="utf-8") as f:
                payload = json.load(f)
            if isinstance(payload, dict) and "res" in payload:
                return payload["res"]
            if isinstance(payload, list):
                return payload
            if fmt == "json":
                raise ValueError(f"Unsupported JSON result structure: {path}")
        except (json.JSONDecodeError, UnicodeDecodeError):
            if fmt == "json":
                raise
    return _load_text_result(path)


def _convert_box_mode(preds: Sequence[Any], box_mode: str) -> List[Any]:
    if box_mode == "xywh":
        return list(preds)
    if box_mode != "xyxy":
        raise ValueError(f"box_mode must be xywh or xyxy, got {box_mode}")
    out = []
    for p in preds:
        b = _as_box(p)
        if b is None:
            out.append(p)
            continue
        if all(v == 0 for v in b):
            out.append(b)
            continue
        x1, y1, x2, y2 = b
        out.append([x1, y1, x2 - x1 + 1.0, y2 - y1 + 1.0])
    return out


def _discover_annos_root(project_root: Path, dataset_root: Path, configured: Optional[str], split: str = "test") -> Optional[Path]:
    candidates: List[Path] = []
    if configured:
        candidates.append(Path(configured))
    else:
        candidates.extend([
        dataset_root / "annos",
        project_root / "cst_official_annos" / "annos",
        project_root / "cst_official_annos",
        project_root / "annos",
        project_root / "third_party" / "CST-Anti-UAV" / "annos",
    ])
    for p in candidates:
        p = p.expanduser().resolve()
        nested = p / "annos"
        if (nested / split / "att").is_dir():
            return nested
        if (p / split / "att").is_dir():
            return p
    if configured:
        raise FileNotFoundError(f"ANNOS_ROOT={configured} lacks {split}/att (also checked nested annos/)")
    return None


def _load_sequence_attribute_vector(
    seq: str,
    split: str,
    label: Dict[str, Any],
    annos_root: Optional[Path],
    allow_frame_fallback: bool,
) -> Tuple[np.ndarray, str]:
    if annos_root is not None:
        f = annos_root / split / "att" / f"{seq}.txt"
        if f.exists():
            arr = np.loadtxt(io.StringIO(f.read_text(encoding="utf-8").replace(",", " ")))
            arr = np.asarray(arr, dtype=np.float64).reshape(-1)
            if arr.size < len(ATTR_KEYS):
                raise ValueError(f"Attribute file {f} has {arr.size} entries; expected >= {len(ATTR_KEYS)}")
            return arr[:len(ATTR_KEYS)], "official_annos"

    if allow_frame_fallback:
        print(f"WARNING: {seq}: using incomplete IR_label.json attribute fallback; not recommended for paper curves.")
        vals = []
        found = False
        for key in ATTR_KEYS:
            seq_values = label.get(key, [])
            if isinstance(seq_values, (list, tuple, np.ndarray)) and len(seq_values) > 0:
                found = True
                vals.append(float(np.any(np.asarray(seq_values, dtype=np.float64) > 0)))
            else:
                vals.append(0.0)
        if found:
            return np.asarray(vals, dtype=np.float64), "frame_label_fallback"

    raise FileNotFoundError(
        f"No official attribute file for {seq}. Expected annos/{split}/att/{seq}.txt, "
        "and no usable frame-level attribute fallback was found."
    )


def _sequence_result_path(tracker: Dict[str, Any], seq: str) -> Path:
    pattern = tracker.get("pattern", "{seq}.txt")
    return Path(tracker["path"]) / pattern.format(seq=seq)


def _tracker_style_map(tracker_names: Sequence[str]):
    cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    if not cycle:
        cycle = [None]
    styles = ["-", "--", "-.", ":"]
    mapping = {}
    for i, name in enumerate(tracker_names):
        mapping[name] = {
            "color": cycle[i % len(cycle)],
            "linestyle": styles[(i // max(1, len(cycle))) % len(styles)],
        }
    return mapping


def _save_curve(
    out_base: Path,
    tracker_perf: OrderedDict,
    key: str,
    metric: str,
    title: str,
    style_map: Dict[str, Dict[str, Any]],
    trackers_by_name: Dict[str, Dict[str, Any]],
    export_png: bool,
    export_pdf: bool,
    export_svg: bool,
    dpi: int,
) -> None:
    if metric == "success":
        x = THR_IOU
        curve_field = "success_curve"
        score_field = "success_score"
        xlabel = "Overlap threshold"
        ylabel = "Success rate"
        legend_loc = "lower left"
    elif metric == "precision":
        x = THR_CE
        curve_field = "precision_curve"
        score_field = "precision_score"
        xlabel = "Location error threshold"
        ylabel = "Precision"
        legend_loc = "lower right"
    else:
        raise ValueError(metric)

    names = [n for n in tracker_perf.keys() if key in tracker_perf[n] and tracker_perf[n][key]]
    names.sort(key=lambda n: tracker_perf[n][key].get(score_field, -1.0), reverse=True)

    fig = plt.figure(figsize=(6.2, 4.4))
    ax = fig.add_axes([0.12, 0.13, 0.84, 0.80])
    for name in names:
        row = tracker_perf[name][key]
        style = style_map[name]
        highlight = bool(trackers_by_name[name].get("highlight", False))
        label = f"{name} [{row[score_field]:.3f}]"
        ax.plot(
            x,
            np.asarray(row[curve_field]),
            label=label,
            linewidth=2.8 if highlight else 1.55,
            linestyle=style["linestyle"],
            color=style["color"],
            zorder=10 if highlight else 2,
        )
    ax.set_xlim(float(x.min()), float(x.max()))
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    ax.grid(True, alpha=0.35)
    ax.legend(loc=legend_loc, fontsize=7.4, frameon=True, ncol=1)

    out_base.parent.mkdir(parents=True, exist_ok=True)
    if export_png:
        fig.savefig(str(out_base.with_suffix(".png")), dpi=dpi, bbox_inches="tight")
    if export_pdf:
        fig.savefig(str(out_base.with_suffix(".pdf")), bbox_inches="tight")
    if export_svg:
        fig.savefig(str(out_base.with_suffix(".svg")), bbox_inches="tight")
    plt.close(fig)


def _tile_images(image_paths: Sequence[Path], output_path: Path, cols: int = 4, gap: int = 12, pad: int = 12) -> None:
    imgs = [Image.open(str(p)).convert("RGB") for p in image_paths]
    if not imgs:
        return
    cell_w = max(im.width for im in imgs)
    cell_h = max(im.height for im in imgs)
    rows = int(math.ceil(len(imgs) / cols))
    canvas_w = pad * 2 + cols * cell_w + (cols - 1) * gap
    canvas_h = pad * 2 + rows * cell_h + (rows - 1) * gap
    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        fitted = ImageOps.contain(im, (cell_w, cell_h))
        x = pad + c * (cell_w + gap) + (cell_w - fitted.width) // 2
        y = pad + r * (cell_h + gap) + (cell_h - fitted.height) // 2
        canvas.paste(fitted, (x, y))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(output_path), dpi=(300, 300))
    for im in imgs:
        im.close()


def _write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _validate_and_summarize_official_annos(
    seqs: Sequence[str], split: str, annos_root: Path
) -> Dict[str, int]:
    vectors = []
    missing = []
    bad = []
    for seq in seqs:
        f = annos_root / split / "att" / f"{seq}.txt"
        if not f.exists():
            missing.append(str(f))
            continue
        try:
            arr = np.loadtxt(io.StringIO(f.read_text(encoding="utf-8").replace(",", " ")))
            arr = np.asarray(arr, dtype=np.float64).reshape(-1)
        except Exception as e:
            bad.append(f"{f}: {e}")
            continue
        if arr.size < len(ATTR_KEYS):
            bad.append(f"{f}: only {arr.size} entries, need at least {len(ATTR_KEYS)}")
            continue
        vectors.append(arr[:len(ATTR_KEYS)])

    if missing or bad:
        msg = ["CST official attribute annotations are incomplete or invalid."]
        if missing:
            msg.append(f"Missing files: {len(missing)} (first: {missing[0]})")
        if bad:
            msg.append(f"Invalid files: {len(bad)} (first: {bad[0]})")
        msg.append("Run: python tools/fetch_cst_official_annos.py --overwrite")
        raise RuntimeError("\n".join(msg))

    mat = np.stack(vectors, axis=0) if vectors else np.zeros((0, len(ATTR_KEYS)))
    counts = {k: int(np.count_nonzero(mat[:, i] > 0)) for i, k in enumerate(ATTR_KEYS)}
    print("\nOfficial CST sequence-level attribute counts:")
    for k in ATTR_KEYS:
        print(f"  {k:>3s} {ATTRIBUTES[k]:28s}: {counts[k]:3d} sequences")

    if sum(counts[k] for k in ("TS", "SS", "MS", "NS")) == 0:
        raise RuntimeError(
            "Official scale annotations TS/SS/MS/NS are all empty. "
            "The annotation files are wrong or from a different benchmark/version."
        )
    for key, count in counts.items():
        if count == 0:
            print(f"WARNING: {key} has no sequences; its zero placeholder is not a measured score.")
    return counts


def evaluate_all(
    project_root: Path,
    dataset_root: Path,
    split: str,
    trackers: List[Dict[str, Any]],
    annos_root: Optional[Path],
    allow_frame_fallback: bool,
    strict_results: bool,
) -> Tuple[OrderedDict, Dict[str, Any]]:
    split_dir = dataset_root / split
    label_files = sorted(split_dir.glob("*/IR_label.json"))
    if not label_files:
        raise FileNotFoundError(f"No IR_label.json found under {split_dir}")

    seqs = [p.parent.name for p in label_files]
    labels = {p.parent.name: _load_label(p) for p in label_files}

    official_counts = None
    if annos_root is not None:
        official_counts = _validate_and_summarize_official_annos(seqs, split, annos_root)
    elif not allow_frame_fallback:
        raise FileNotFoundError(
            "Official CST annos were not found. Run: python tools/fetch_cst_official_annos.py --overwrite\n"
            "Expected layout: <annos_root>/<split>/att/<sequence>.txt"
        )

    attr_vectors: Dict[str, np.ndarray] = {}
    attr_sources: Dict[str, str] = {}
    for seq in seqs:
        vec, src = _load_sequence_attribute_vector(
            seq, split, labels[seq], annos_root, allow_frame_fallback
        )
        attr_vectors[seq] = vec
        attr_sources[seq] = src

    tracker_perf: OrderedDict[str, Dict[str, Any]] = OrderedDict()
    tracker_names = [str(t["name"]) for t in trackers]
    if len(set(tracker_names)) != len(tracker_names):
        raise ValueError("Tracker names must be unique")

    for tracker in trackers:
        name = str(tracker["name"])
        root = Path(tracker["path"])
        fmt = str(tracker.get("format", "auto"))
        box_mode = str(tracker.get("box_mode", "xywh"))
        print(f"\nEvaluating {name}\n  results: {root}")

        seq_rows = []
        succ_by_seq = []
        prec_by_seq = []
        sa_by_seq = []
        valid_seqs = []

        for seq in seqs:
            rp = _sequence_result_path(tracker, seq)
            if not rp.exists():
                msg = f"Missing result: {rp}"
                if strict_results:
                    raise FileNotFoundError(msg)
                print("  WARNING:", msg)
                continue
            preds = _convert_box_mode(_load_result(rp, fmt), box_mode)
            label = labels[seq]
            if len(preds) != len(label["gt"]):
                msg = f"{name}/{seq}: result/GT length {len(preds)} vs {len(label['gt'])}"
                if strict_results:
                    raise ValueError(msg)
                print("  WARNING:", msg, "-> truncating like official OPE")
            sa = _state_accuracy(preds, label)
            succ, prec = _curves(preds, label)
            valid_seqs.append(seq)
            sa_by_seq.append(sa)
            succ_by_seq.append(succ)
            prec_by_seq.append(prec)
            seq_rows.append({
                "sequence": seq,
                "SA": sa,
                "Success_AUC": float(np.mean(succ)),
                "Precision_20": float(prec[20]),
                "Success_0.5": float(succ[NBINS_IOU // 2]),
                "Precision_AUC": float(np.mean(prec)),
            })

        if not valid_seqs:
            raise RuntimeError(f"No valid result files for tracker {name}")

        all_succ = np.stack(succ_by_seq, axis=0)
        all_prec = np.stack(prec_by_seq, axis=0)
        all_sa = np.asarray(sa_by_seq, dtype=np.float64)
        mean_succ = np.mean(all_succ, axis=0)
        mean_prec = np.mean(all_prec, axis=0)

        perf: Dict[str, Any] = {"seq_wise": {r["sequence"]: r for r in seq_rows}}
        perf["overall"] = {
            "num_sequences": len(valid_seqs),
            "mSA": float(np.mean(all_sa)),
            "success_curve": mean_succ.tolist(),
            "precision_curve": mean_prec.tolist(),
            "success_score": float(np.mean(mean_succ)),
            "precision_score": float(mean_prec[20]),
            "success_rate": float(mean_succ[NBINS_IOU // 2]),
            "precision_auc": float(np.mean(mean_prec)),
        }

        seq_index = {s: i for i, s in enumerate(valid_seqs)}
        for j, key in enumerate(ATTR_KEYS):
            ids = [seq_index[s] for s in valid_seqs if attr_vectors[s][j] > 0]
            if not ids:
                perf[key] = {
                    "num_sequences": 0,
                    "avg_att_sa": 0.0,
                    "success_curve": [0.0] * NBINS_IOU,
                    "precision_curve": [0.0] * NBINS_CE,
                    "success_score": 0.0,
                    "precision_score": 0.0,
                    "success_rate": 0.0,
                    "precision_auc": 0.0,
                }
                continue
            att_succ = np.mean(all_succ[ids, :], axis=0)
            att_prec = np.mean(all_prec[ids, :], axis=0)
            perf[key] = {
                "num_sequences": len(ids),
                "avg_att_sa": float(np.mean(all_sa[ids])),
                "success_curve": att_succ.tolist(),
                "precision_curve": att_prec.tolist(),
                "success_score": float(np.mean(att_succ)),
                "precision_score": float(att_prec[20]),
                "success_rate": float(att_succ[NBINS_IOU // 2]),
                "precision_auc": float(np.mean(att_prec)),
            }

        tracker_perf[name] = perf
        o = perf["overall"]
        print(
            f"  mSA={o['mSA']:.4f}  S(AUC)={o['success_score']:.4f}  "
            f"P@20={o['precision_score']:.4f}  S@0.5={o['success_rate']:.4f}"
        )

    meta = {
        "dataset_root": str(dataset_root),
        "split": split,
        "annos_root": str(annos_root) if annos_root else None,
        "attribute_source_counts": {
            src: sum(1 for x in attr_sources.values() if x == src)
            for src in sorted(set(attr_sources.values()))
        },
        "attributes": ATTRIBUTES,
        "official_attribute_counts": official_counts,
    }
    return tracker_perf, meta


def _print_summary_tables(perf: OrderedDict) -> None:
    print("\n=== Overall ===")
    print(f"{'Tracker':24s} {'mSA':>8s} {'S(AUC)':>8s} {'P@20':>8s} {'S@0.5':>8s}")
    for name, p in perf.items():
        r = p["overall"]
        print(f"{name[:24]:24s} {r['mSA']:8.4f} {r['success_score']:8.4f} {r['precision_score']:8.4f} {r['success_rate']:8.4f}")

    print("\n=== Attributes / target scales ===")
    for key, long_name in ATTRIBUTES.items():
        print(f"\n[{key}] {long_name}")
        print(f"{'Tracker':24s} {'#Seq':>5s} {'SA':>8s} {'S(AUC)':>8s} {'P@20':>8s} {'S@0.5':>8s}")
        for name, p in perf.items():
            r = p[key]
            print(f"{name[:24]:24s} {r['num_sequences']:5d} {r['avg_att_sa']:8.4f} {r['success_score']:8.4f} {r['precision_score']:8.4f} {r['success_rate']:8.4f}")


def _export_tables(perf: OrderedDict, meta: Dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta, "performance": perf}
    with (out_dir / "performance_full.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    overall_rows = []
    for name, p in perf.items():
        r = p["overall"]
        overall_rows.append({
            "Tracker": name,
            "mSA": r["mSA"],
            "Success_AUC": r["success_score"],
            "Precision_20": r["precision_score"],
            "Success_0.5": r["success_rate"],
            "Precision_AUC_extra": r["precision_auc"],
            "Num_Sequences": r["num_sequences"],
        })
    _write_csv(
        out_dir / "overall_metrics.csv",
        overall_rows,
        ["Tracker", "mSA", "Success_AUC", "Precision_20", "Success_0.5", "Precision_AUC_extra", "Num_Sequences"],
    )

    attr_rows = []
    for key, long_name in ATTRIBUTES.items():
        for name, p in perf.items():
            r = p[key]
            attr_rows.append({
                "Attribute": key,
                "Attribute_Name": long_name,
                "Tracker": name,
                "Num_Sequences": r["num_sequences"],
                "SA": r["avg_att_sa"],
                "Success_AUC": r["success_score"],
                "Precision_20": r["precision_score"],
                "Success_0.5": r["success_rate"],
                "Precision_AUC_extra": r["precision_auc"],
            })
    _write_csv(
        out_dir / "attribute_metrics.csv",
        attr_rows,
        ["Attribute", "Attribute_Name", "Tracker", "Num_Sequences", "SA", "Success_AUC", "Precision_20", "Success_0.5", "Precision_AUC_extra"],
    )

    seq_rows = []
    for name, p in perf.items():
        for seq, r in p["seq_wise"].items():
            seq_rows.append({"Tracker": name, **r})
    _write_csv(
        out_dir / "sequence_metrics.csv",
        seq_rows,
        ["Tracker", "sequence", "SA", "Success_AUC", "Precision_20", "Success_0.5", "Precision_AUC"],
    )


def _export_plots(
    perf: OrderedDict,
    trackers: List[Dict[str, Any]],
    out_dir: Path,
    challenge_order: Sequence[str],
    scale_order: Sequence[str],
    export_png: bool,
    export_pdf: bool,
    export_svg: bool,
    dpi: int,
) -> None:
    curves_dir = out_dir / "curves"
    trackers_by_name = {str(t["name"]): t for t in trackers}
    style_map = _tracker_style_map(list(perf.keys()))

    plot_keys = ["overall"] + ATTR_KEYS
    for key in plot_keys:
        long_name = "CST Anti-UAV (Overall)" if key == "overall" else ATTRIBUTES[key]
        key_dir = curves_dir / key
        _save_curve(
            key_dir / "success",
            perf,
            key,
            "success",
            f"Success plots — {long_name}",
            style_map,
            trackers_by_name,
            export_png,
            export_pdf,
            export_svg,
            dpi,
        )
        _save_curve(
            key_dir / "precision",
            perf,
            key,
            "precision",
            f"Precision plots — {long_name}",
            style_map,
            trackers_by_name,
            export_png,
            export_pdf,
            export_svg,
            dpi,
        )

    if export_png:
        challenge_pngs: List[Path] = []
        for key in challenge_order:
            challenge_pngs += [curves_dir / key / "success.png", curves_dir / key / "precision.png"]
        _tile_images(challenge_pngs, out_dir / "CST_challenge_attributes_montage.png", cols=4)

        scale_pngs: List[Path] = []
        for key in scale_order:
            scale_pngs += [curves_dir / key / "success.png", curves_dir / key / "precision.png"]
        _tile_images(scale_pngs, out_dir / "CST_target_scales_montage.png", cols=4)

        overall_pngs = [curves_dir / "overall" / "success.png", curves_dir / "overall" / "precision.png"]
        _tile_images(overall_pngs, out_dir / "CST_overall_montage.png", cols=2)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    cfg = _load_config(project_root)

    parser = argparse.ArgumentParser(description="Full CST Anti-UAV evaluation and plotting")
    parser.add_argument("--root", default=os.environ.get("CSTANTIUAV_ROOT", getattr(cfg, "DATASET_ROOT", "data/CST-AntiUAV")))
    parser.add_argument("--split", choices=["train", "val", "test"], default=getattr(cfg, "SPLIT", "test"))
    parser.add_argument("--annos-root", default=getattr(cfg, "ANNOS_ROOT", None))
    parser.add_argument("--output-dir", default=getattr(cfg, "OUTPUT_DIR", None))
    parser.add_argument("--result-dir", default=None,
                        help="Override the first/highlighted tracker result directory for quick single-model evaluation.")
    parser.add_argument("--epoch", type=int, default=None, help="Override primary result checkpoint epoch.")
    parser.add_argument("--tracker-name", default=None,
                        help="Optional display-name override when --result-dir is used.")
    args = parser.parse_args()

    dataset_root = Path(args.root).expanduser().resolve()
    split = args.split
    trackers = [dict(x) for x in list(getattr(cfg, "TRACKERS", []))]
    if not trackers:
        raise ValueError("TRACKERS is empty in tracking/cst_eval_config.py")
    if args.result_dir is None and (args.epoch is not None or split != cfg.SPLIT):
        args.result_dir = str(cfg.result_dir(split, args.epoch if args.epoch is not None else cfg.EPOCH))
    if args.result_dir:
        primary = next((i for i, tr in enumerate(trackers) if tr.get("highlight", False)), 0)
        trackers[primary]["path"] = str(Path(args.result_dir).expanduser().resolve())
        if args.tracker_name:
            trackers[primary]["name"] = str(args.tracker_name)

    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else (
        project_root / "output" / "cst_full_eval" / split
    )
    annos_root = _discover_annos_root(project_root, dataset_root, args.annos_root, split)
    if annos_root is None:
        print("WARNING: official annos root was not found.")
        print("         Official sequence-level CST attributes are required for paper-quality attribute/scale curves.")
        print("         For exact official attribute curves, run:")
        print("         python tools/fetch_cst_official_annos.py")
    else:
        print(f"Using CST attribute annotations: {annos_root}")

    perf, meta = evaluate_all(
        project_root=project_root,
        dataset_root=dataset_root,
        split=split,
        trackers=trackers,
        annos_root=annos_root,
        allow_frame_fallback=bool(getattr(cfg, "ALLOW_FRAME_LABEL_ATTRIBUTE_FALLBACK", False)),
        strict_results=bool(getattr(cfg, "STRICT_RESULTS", True)),
    )
    _print_summary_tables(perf)
    _export_tables(perf, meta, output_dir)
    _export_plots(
        perf=perf,
        trackers=trackers,
        out_dir=output_dir,
        challenge_order=list(getattr(cfg, "CHALLENGE_ORDER", ["CDB", "DBC", "FM", "SV", "OV", "OC", "TC", "overall"])),
        scale_order=list(getattr(cfg, "SCALE_ORDER", ["TS", "SS", "MS", "NS"])),
        export_png=bool(getattr(cfg, "EXPORT_PNG", True)),
        export_pdf=bool(getattr(cfg, "EXPORT_PDF", True)),
        export_svg=bool(getattr(cfg, "EXPORT_SVG", True)),
        dpi=int(getattr(cfg, "DPI", 300)),
    )

    print(f"\nSaved full report to: {output_dir}")
    print("Key outputs:")
    print(f"  {output_dir / 'overall_metrics.csv'}")
    print(f"  {output_dir / 'attribute_metrics.csv'}")
    print(f"  {output_dir / 'CST_challenge_attributes_montage.png'}")
    print(f"  {output_dir / 'CST_target_scales_montage.png'}")
    print(f"  {output_dir / 'curves'}  (individual PNG/PDF/SVG curves)")


if __name__ == "__main__":
    main()
