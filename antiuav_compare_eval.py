from __future__ import annotations

import csv
import io
import json
import math
import os
import os.path as osp
from collections import defaultdict
from typing import Dict, Iterable, List, Mapping, Optional, Sequence as TypingSequence

import numpy as np

from lib.test.utils.metrics import center_error, normalized_center_error, rect_iou


IOU_THRESHOLDS = np.linspace(0.0, 1.0, 21)
PREC_THRESHOLDS = np.arange(0.0, 51.0, 1.0)
NORM_PREC_THRESHOLDS = np.arange(0.0, 0.51, 0.01)


def valid_box(box) -> bool:
    try:
        arr = np.asarray(box, dtype=float).reshape(-1)
    except Exception:
        return False
    return (
        arr.size == 4
        and np.isfinite(arr).all()
        and float(arr[2]) > 0.0
        and float(arr[3]) > 0.0
    )


def _json_prediction(payload):
    if isinstance(payload, dict) and "res" in payload:
        return payload["res"]
    if isinstance(payload, list):
        return payload
    return None


def load_prediction(path: str) -> List[list]:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    if not text:
        raise ValueError(f"Empty result file: {path}")

    try:
        pred = _json_prediction(json.loads(text))
        if pred is not None:
            return list(pred)
    except json.JSONDecodeError:
        pass

    rows: List[list] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line == "[]":
            rows.append([])
            continue
        vals = np.fromstring(line.replace(",", " "), sep=" ", dtype=float)
        if vals.size:
            rows.append(vals.tolist())
    if not rows:
        raise ValueError(f"Cannot parse result file: {path}")
    return rows


def convert_prediction_mode(predictions: TypingSequence, mode: int) -> List[list]:
    if int(mode) not in (1, 2):
        raise ValueError(f"Unsupported box mode: {mode}; use 1=xywh or 2=xyxy")
    out = []
    for box in predictions:
        try:
            arr = np.asarray(box, dtype=float).reshape(-1)
        except Exception:
            out.append([])
            continue
        if arr.size != 4:
            out.append([] if arr.size == 0 else arr.tolist())
            continue
        if int(mode) == 2:
            arr = np.asarray([
                arr[0], arr[1], arr[2] - arr[0] + 1.0, arr[3] - arr[1] + 1.0
            ], dtype=float)
        out.append(arr.tolist())
    return out


def resolve_record_file(tracker: Mapping, seq_name: str, split: str) -> str:
    pattern = tracker.get("pattern", "{seq}.txt")
    rel = str(pattern).format(seq=seq_name, split=split, subset=split)
    return osp.join(str(tracker["path"]), rel)


def align_prediction_length(
    predictions: List[list],
    eval_length: int,
    *,
    seq_name: str,
    raw_length: Optional[int] = None,
    start_offset: int = 0,
) -> List[list]:
    n = len(predictions)
    if n == eval_length:
        return predictions
    if raw_length is not None and n == int(raw_length):
        aligned = predictions[int(start_offset):]
        if len(aligned) == eval_length:
            print(
                f"[ALIGN] {seq_name}: full raw result {n} -> "
                f"official evaluation segment {len(aligned)} (offset={start_offset})"
            )
            return aligned
    raise ValueError(
        f"Prediction/GT length mismatch for {seq_name}: pred={n}, eval_gt={eval_length}"
        + (f", raw={raw_length}, start_offset={start_offset}" if raw_length is not None else "")
    )


def iou_xywh(a, b) -> float:
    ax, ay, aw, ah = [float(x) for x in a]
    bx, by, bw, bh = [float(x) for x in b]
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0.0 else 0.0


def center_errors(pred, gt):
    px = float(pred[0]) + 0.5 * (float(pred[2]) - 1.0)
    py = float(pred[1]) + 0.5 * (float(pred[3]) - 1.0)
    gx = float(gt[0]) + 0.5 * (float(gt[2]) - 1.0)
    gy = float(gt[1]) + 0.5 * (float(gt[3]) - 1.0)
    dx = px - gx
    dy = py - gy
    err = math.sqrt(dx * dx + dy * dy)
    norm = math.sqrt(
        (dx / max(float(gt[2]), 1e-12)) ** 2
        + (dy / max(float(gt[3]), 1e-12)) ** 2
    )
    return err, norm


def state_accuracy(predictions, gt_boxes, gt_visible) -> float:
    scores = []
    for pred, gt, visible in zip(predictions, gt_boxes, gt_visible):
        visible = bool(visible)
        pred_present = valid_box(pred)
        if not visible:
            scores.append(0.0 if pred_present else 1.0)
        else:
            scores.append(iou_xywh(pred, gt) if pred_present and valid_box(gt) else 0.0)
    if not scores:
        raise ValueError("No frames available for State Accuracy")
    return float(np.mean(scores))


def presence_accuracy(predictions, gt_visible) -> float:
    vals = [float(valid_box(p) == bool(v)) for p, v in zip(predictions, gt_visible)]
    return float(np.mean(vals)) if vals else float("nan")


def _numeric_boxes(predictions) -> np.ndarray:
    arr = np.zeros((len(predictions), 4), dtype=np.float64)
    for i, box in enumerate(predictions):
        if valid_box(box):
            arr[i] = np.asarray(box, dtype=np.float64)
    return arr


def curves_antiuav410_legacy(predictions, gt_boxes):
    pred = _numeric_boxes(predictions)
    gt = np.asarray(gt_boxes, dtype=np.float64).copy()
    if len(pred) != len(gt):
        raise ValueError(f"Prediction/GT mismatch: {len(pred)} vs {len(gt)}")
    if len(pred) > 0:
        pred[0] = gt[0]

    ious = rect_iou(pred.copy(), gt.copy())
    ce = center_error(pred.copy(), gt.copy())
    nce = normalized_center_error(pred.copy(), gt.copy())

    success_curve = np.asarray([(ious > t).mean() for t in IOU_THRESHOLDS], dtype=float)
    precision_curve = np.asarray([(ce <= t).mean() for t in PREC_THRESHOLDS], dtype=float)
    norm_precision_curve = np.asarray(
        [(nce <= t).mean() for t in NORM_PREC_THRESHOLDS], dtype=float
    )
    return success_curve, precision_curve, norm_precision_curve


def curves_present_only(predictions, gt_boxes, gt_visible):
    ious = []
    ce = []
    nce = []
    for pred, gt, visible in zip(predictions, gt_boxes, gt_visible):
        if not bool(visible):
            continue
        if valid_box(pred):
            overlap = iou_xywh(pred, gt)
            err, err_norm = center_errors(pred, gt)
        else:
            overlap = 0.0
            err = float("inf")
            err_norm = float("inf")
        ious.append(overlap)
        ce.append(err)
        nce.append(err_norm)

    if not ious:
        raise ValueError("Sequence contains no GT-present evaluation frames")
    ious = np.asarray(ious, dtype=float)
    ce = np.asarray(ce, dtype=float)
    nce = np.asarray(nce, dtype=float)
    success_curve = np.asarray([(ious > t).mean() for t in IOU_THRESHOLDS], dtype=float)
    precision_curve = np.asarray([(ce <= t).mean() for t in PREC_THRESHOLDS], dtype=float)
    norm_precision_curve = np.asarray(
        [(nce <= t).mean() for t in NORM_PREC_THRESHOLDS], dtype=float
    )
    return success_curve, precision_curve, norm_precision_curve


def evaluate_sequence(predictions, gt_boxes, gt_visible, protocol: str):
    sa = state_accuracy(predictions, gt_boxes, gt_visible)
    pa = presence_accuracy(predictions, gt_visible)
    if protocol == "antiuav410_legacy":
        succ, prec, nprec = curves_antiuav410_legacy(predictions, gt_boxes)
    elif protocol == "present_only":
        succ, prec, nprec = curves_present_only(predictions, gt_boxes, gt_visible)
    else:
        raise ValueError(f"Unknown protocol: {protocol}")
    return {
        "SA": sa,
        "AUC": float(succ.mean()),
        "Precision20": float(prec[20]),
        "NormPrecision20": float(nprec[20]),
        "PresenceAccuracy": pa,
        "success_curve": succ,
        "precision_curve": prec,
        "norm_precision_curve": nprec,
        "total_frames": int(len(gt_boxes)),
        "present_frames": int(np.asarray(gt_visible, dtype=bool).sum()),
    }


def aggregate(items: TypingSequence[Mapping]):
    if not items:
        return None
    return {
        "SA": float(np.mean([x["SA"] for x in items])),
        "AUC": float(np.mean([x["AUC"] for x in items])),
        "Precision20": float(np.mean([x["Precision20"] for x in items])),
        "NormPrecision20": float(np.mean([x["NormPrecision20"] for x in items])),
        "PresenceAccuracy": float(np.mean([x["PresenceAccuracy"] for x in items])),
        "sequence_count": int(len(items)),
        "success_curve": np.mean([x["success_curve"] for x in items], axis=0),
        "precision_curve": np.mean([x["precision_curve"] for x in items], axis=0),
        "norm_precision_curve": np.mean([x["norm_precision_curve"] for x in items], axis=0),
    }


def serializable_metric(metric: Mapping):
    out = {}
    for key, value in metric.items():
        if isinstance(value, np.ndarray):
            out[key] = value.tolist()
        elif isinstance(value, (np.floating, np.integer)):
            out[key] = value.item()
        else:
            out[key] = value
    return out


def _metric_spec(metric: str):
    if metric == "success":
        return IOU_THRESHOLDS, "success_curve", "AUC", "Overlap threshold", "Success rate"
    if metric == "precision":
        return PREC_THRESHOLDS, "precision_curve", "Precision20", "Location error threshold", "Precision"
    if metric == "norm_precision":
        return NORM_PREC_THRESHOLDS, "norm_precision_curve", "NormPrecision20", "Normalized location error threshold", "Norm Precision"
    raise ValueError(metric)


def _legend_loc_for_metric(metric: str) -> str:
    return "lower left" if metric == "success" else "lower right"


def _style_maps(names: TypingSequence[str]):
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap("tab20")
    color_map = {name: cmap(i % 20) for i, name in enumerate(names)}
    line_styles = ["-", "--", "-.", ":"]
    style_map = {name: line_styles[(i // 20) % len(line_styles)] for i, name in enumerate(names)}
    return color_map, style_map


def _apply_vertical_legend(ax, rows, fontsize=None, loc="lower left"):
    if not rows:
        return
    if fontsize is None:
        fontsize = 8 if len(rows) <= 10 else 7
    ax.legend(
        fontsize=fontsize,
        ncol=1,
        loc=loc,
        frameon=False,
        borderaxespad=0.35,
        handlelength=2.4,
        handletextpad=0.6,
        columnspacing=0.8,
    )


def _plot_metric_on_ax(ax, performance, metric: str, scope: str, attr: Optional[str], display_title: str, color_map, style_map, title_fontsize=11):
    thresholds, curve_key, score_key, xlabel, ylabel = _metric_spec(metric)
    rows = []
    for name, perf in performance.items():
        data = perf["overall"] if scope == "overall" else perf["attributes"].get(attr)
        if data is not None:
            rows.append((name, data))
    rows.sort(key=lambda x: x[1][score_key], reverse=True)

    for name, data in rows:
        is_ours = name.lower() in {"ours", "my"} or name.lower().startswith("ours")
        ax.plot(
            thresholds,
            data[curve_key],
            label=f"{name}: [{data[score_key]:.3f}]",
            color=color_map[name],
            linestyle=style_map[name],
            linewidth=2.2 if is_ours else 1.6,
            zorder=5 if is_ours else 2,
        )
    ax.set_xlim(float(thresholds.min()), float(thresholds.max()))
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(display_title, fontweight="bold", fontsize=title_fontsize)
    ax.grid(True, alpha=0.45)
    return rows


def plot_all(report_dir: str, performance: Mapping, attribute_display: Mapping[str, str]):
    import matplotlib.pyplot as plt

    os.makedirs(report_dir, exist_ok=True)
    tracker_names = list(performance.keys())
    color_map, style_map = _style_maps(tracker_names)

    for metric in ("success", "precision", "norm_precision"):
        fig, ax = plt.subplots(figsize=(7.0, 5.0))
        rows = _plot_metric_on_ax(
            ax, performance, metric, "overall", None,
            {
                "success": "Success plots of OPE",
                "precision": "Precision plots of OPE",
                "norm_precision": "Norm Precision plots of OPE",
            }[metric],
            color_map, style_map, title_fontsize=10,
        )
        ncol = 2 if len(rows) <= 10 else 3
        _apply_vertical_legend(ax, rows, fontsize=8 if len(rows) <= 10 else 7, loc=_legend_loc_for_metric(metric))
        fig.tight_layout()
        base = osp.join(report_dir, f"overall_{metric}")
        fig.savefig(base + ".png", dpi=250, bbox_inches="tight")
        fig.savefig(base + ".pdf", bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    for ax, metric in zip(axes, ("success", "precision", "norm_precision")):
        rows = _plot_metric_on_ax(
            ax, performance, metric, "overall", None,
            {
                "success": "Success plots of OPE",
                "precision": "Precision plots of OPE",
                "norm_precision": "Norm Precision plots of OPE",
            }[metric],
            color_map, style_map, title_fontsize=10,
        )
        _apply_vertical_legend(ax, rows, fontsize=7, loc=_legend_loc_for_metric(metric))
    fig.tight_layout()
    fig.savefig(osp.join(report_dir, "overall_3metrics.png"), dpi=250, bbox_inches="tight")
    fig.savefig(osp.join(report_dir, "overall_3metrics.pdf"), bbox_inches="tight")
    plt.close(fig)

    attr_dir = osp.join(report_dir, "attributes")
    os.makedirs(attr_dir, exist_ok=True)
    attributes = [a for a in attribute_display if any(perf["attributes"].get(a) is not None for perf in performance.values())]

    for attr in attributes:
        title = attribute_display[attr]
        count = max(
            (perf["attributes"][attr]["sequence_count"] for perf in performance.values() if perf["attributes"].get(attr) is not None),
            default=0,
        )
        for metric in ("success", "precision", "norm_precision"):
            fig, ax = plt.subplots(figsize=(7.0, 5.0))
            rows = _plot_metric_on_ax(
                ax, performance, metric, "attribute", attr,
                f"{_metric_spec(metric)[4]} plots of OPE - {title}({count})",
                color_map, style_map, title_fontsize=10,
            )
            _apply_vertical_legend(ax, rows, fontsize=8 if len(rows) <= 10 else 7, loc=_legend_loc_for_metric(metric))
            fig.tight_layout()
            base = osp.join(attr_dir, f"{attr}_{metric}")
            fig.savefig(base + ".png", dpi=230, bbox_inches="tight")
            fig.savefig(base + ".pdf", bbox_inches="tight")
            plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
        for ax, metric in zip(axes, ("success", "precision", "norm_precision")):
            rows = _plot_metric_on_ax(
                ax, performance, metric, "attribute", attr,
                f"{_metric_spec(metric)[4]} plots of OPE - {title}({count})",
                color_map, style_map, title_fontsize=10,
            )
            _apply_vertical_legend(ax, rows, fontsize=7, loc=_legend_loc_for_metric(metric))
        fig.tight_layout()
        fig.savefig(osp.join(attr_dir, f"{attr}_3metrics.png"), dpi=230, bbox_inches="tight")
        fig.savefig(osp.join(attr_dir, f"{attr}_3metrics.pdf"), bbox_inches="tight")
        plt.close(fig)

    if attributes:
        ncols = 3 if len(attributes) <= 9 else 4
        nrows = int(math.ceil(len(attributes) / float(ncols)))
        for metric in ("success", "precision", "norm_precision"):
            fig, axes = plt.subplots(nrows, ncols, figsize=(6.4 * ncols, 4.7 * nrows), squeeze=False)
            for index, attr in enumerate(attributes):
                r, c = divmod(index, ncols)
                count = max(
                    (perf["attributes"][attr]["sequence_count"] for perf in performance.values() if perf["attributes"].get(attr) is not None),
                    default=0,
                )
                rows = _plot_metric_on_ax(
                    axes[r][c], performance, metric, "attribute", attr,
                    f"{attribute_display[attr]}({count})",
                    color_map, style_map, title_fontsize=9,
                )
                _apply_vertical_legend(axes[r][c], rows, fontsize=6.5, loc=_legend_loc_for_metric(metric))
            for index in range(len(attributes), nrows * ncols):
                r, c = divmod(index, ncols)
                axes[r][c].axis("off")
            fig.tight_layout()
            fig.savefig(osp.join(report_dir, f"attributes_{metric}_grid.png"), dpi=220, bbox_inches="tight")
            fig.savefig(osp.join(report_dir, f"attributes_{metric}_grid.pdf"), bbox_inches="tight")
            plt.close(fig)

        x = np.arange(len(attributes), dtype=float)
        width = min(0.8 / max(len(tracker_names), 1), 0.18)
        fig, ax = plt.subplots(figsize=(max(10.0, len(attributes) * 1.15), 5.4))
        for i, name in enumerate(tracker_names):
            vals = []
            for attr in attributes:
                d = performance[name]["attributes"].get(attr)
                vals.append(np.nan if d is None else d["SA"])
            offset = (i - (len(tracker_names) - 1) / 2.0) * width
            ax.bar(x + offset, vals, width=width, label=name, color=color_map[name])
        ax.set_xticks(x)
        ax.set_xticklabels([attribute_display[a] for a in attributes], rotation=35, ha="right")
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel("State Accuracy")
        ax.set_title("Attribute State Accuracy", fontweight="bold")
        ax.grid(axis="y", alpha=0.35)
        ax.legend(fontsize=8 if len(tracker_names) <= 10 else 7, ncol=1, loc="lower left", frameon=False)
        fig.tight_layout()
        fig.savefig(osp.join(report_dir, "attribute_SA_bar.png"), dpi=230, bbox_inches="tight")
        fig.savefig(osp.join(report_dir, "attribute_SA_bar.pdf"), bbox_inches="tight")
        plt.close(fig)


def load_tracker_json(path: str, project_root: Optional[str] = None) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    trackers = payload.get("trackers", payload) if isinstance(payload, dict) else payload
    if not isinstance(trackers, list) or not trackers:
        raise ValueError(f"Tracker config must contain a non-empty list: {path}")
    project_root = project_root or os.getcwd()
    result = []
    for item in trackers:
        item = dict(item)
        if "name" not in item or "path" not in item:
            raise ValueError(f"Every tracker needs name/path: {item}")
        p = osp.expanduser(osp.expandvars(str(item["path"])))
        if not osp.isabs(p):
            p = osp.abspath(osp.join(project_root, p))
        item["path"] = p
        item["mode"] = int(item.get("mode", 1))
        item.setdefault("pattern", "{seq}.txt")
        result.append(item)
    return result


def normalize_tracker_specs(trackers: Iterable[Mapping], project_root: str) -> List[dict]:
    result = []
    for tracker in trackers:
        item = dict(tracker)
        p = osp.expanduser(osp.expandvars(str(item["path"])))
        if not osp.isabs(p):
            p = osp.abspath(osp.join(project_root, p))
        item["path"] = p
        item["mode"] = int(item.get("mode", 1))
        item.setdefault("pattern", "{seq}.txt")
        result.append(item)
    return result


def evaluate_trackers(
    dataset,
    trackers: TypingSequence[Mapping],
    *,
    split: str,
    protocol: str,
    attributes_by_sequence: Mapping[str, TypingSequence[str]],
    attribute_display: Mapping[str, str],
    report_dir: str,
    raw_lengths: Optional[Mapping[str, int]] = None,
    start_offsets: Optional[Mapping[str, int]] = None,
    make_plots: bool = True,
):
    os.makedirs(report_dir, exist_ok=True)
    raw_lengths = raw_lengths or {}
    start_offsets = start_offsets or {}

    performance: Dict[str, dict] = {}

    for tracker_index, tracker in enumerate(trackers, start=1):
        name = str(tracker["name"])
        print("\n" + "=" * 88)
        print(f"[{tracker_index}/{len(trackers)}] Evaluating {name}")
        print(f"path    : {tracker['path']}")
        print(f"mode    : {tracker.get('mode', 1)}")
        print(f"pattern : {tracker.get('pattern', '{seq}.txt')}")
        print("=" * 88)

        seq_metrics = {}
        metrics_list = []
        attr_items = defaultdict(list)

        for idx, seq in enumerate(dataset, start=1):
            result_path = resolve_record_file(tracker, seq.name, split)
            if not osp.isfile(result_path):
                raise FileNotFoundError(
                    f"Missing result for tracker={name}, sequence={seq.name}:\n{result_path}"
                )
            predictions = convert_prediction_mode(load_prediction(result_path), tracker.get("mode", 1))
            predictions = align_prediction_length(
                predictions,
                len(seq.ground_truth_rect),
                seq_name=seq.name,
                raw_length=raw_lengths.get(seq.name),
                start_offset=start_offsets.get(seq.name, 0),
            )
            metric = evaluate_sequence(
                predictions,
                seq.ground_truth_rect,
                seq.target_visible,
                protocol=protocol,
            )
            tags = list(attributes_by_sequence.get(seq.name, []))
            metric["attributes"] = tags
            seq_metrics[seq.name] = metric
            metrics_list.append(metric)
            for tag in tags:
                attr_items[tag].append(metric)

            print(
                f"[{idx:03d}/{len(dataset):03d}] {seq.name:30s} "
                f"SA={metric['SA']:.4f} AUC={metric['AUC']:.4f} "
                f"P20={metric['Precision20']:.4f} NP20={metric['NormPrecision20']:.4f}"
            )

        performance[name] = {
            "tracker": dict(tracker),
            "overall": aggregate(metrics_list),
            "attributes": {tag: aggregate(items) for tag, items in sorted(attr_items.items())},
            "sequences": seq_metrics,
        }

    payload = {
        "split": split,
        "protocol": protocol,
        "trackers": [dict(t) for t in trackers],
        "performance": {},
    }
    for name, perf in performance.items():
        payload["performance"][name] = {
            "tracker": perf["tracker"],
            "overall": serializable_metric(perf["overall"]),
            "attributes": {k: serializable_metric(v) for k, v in perf["attributes"].items()},
            "sequences": {k: serializable_metric(v) for k, v in perf["sequences"].items()},
        }
    with open(osp.join(report_dir, "performance.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    scalar_fields = ["SA", "AUC", "Precision20", "NormPrecision20", "PresenceAccuracy"]
    with open(osp.join(report_dir, "summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["tracker"] + scalar_fields)
        for name, perf in performance.items():
            w.writerow([name] + [perf["overall"][k] for k in scalar_fields])

    all_attrs = [a for a in attribute_display if any(a in perf["attributes"] for perf in performance.values())]
    with open(osp.join(report_dir, "attribute_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["attribute", "display_name", "tracker", "sequence_count"] + scalar_fields)
        for attr in all_attrs:
            for name, perf in performance.items():
                m = perf["attributes"].get(attr)
                if m is None:
                    continue
                w.writerow([attr, attribute_display[attr], name, m["sequence_count"]] + [m[k] for k in scalar_fields])

    with open(osp.join(report_dir, "state_accuracy_scores.txt"), "w", encoding="utf-8") as f:
        for name, perf in performance.items():
            line = f"{name:28s} SA={perf['overall']['SA']:.6f}\n"
            f.write(line)
            print(line.rstrip())

    if make_plots:
        plot_all(report_dir, performance, attribute_display)

    print("\n" + "=" * 88)
    print("Overall comparison")
    for name, perf in sorted(performance.items(), key=lambda x: x[1]["overall"]["AUC"], reverse=True):
        m = perf["overall"]
        print(
            f"{name:28s} SA={m['SA']:.4f}  AUC={m['AUC']:.4f}  "
            f"P20={m['Precision20']:.4f}  NP20={m['NormPrecision20']:.4f}"
        )
    print(f"Report: {report_dir}")
    print("=" * 88)
    return performance
