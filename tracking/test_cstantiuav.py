import argparse, json, os, subprocess, sys
import cst_eval_config as cfg

def main(default_split=None):
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["val", "test"], default=default_split or cfg.SPLIT)
    p.add_argument("--epoch-start", type=int, default=None)
    p.add_argument("--epoch-end", type=int, default=None)
    p.add_argument("--threads", type=int, default=cfg.THREADS)
    p.add_argument("--sequence", default=None)
    a = p.parse_args()
    start = a.epoch_start if a.epoch_start is not None else (cfg.VAL_EPOCH_START if a.split == "val" else cfg.EPOCH)
    end = a.epoch_end if a.epoch_end is not None else (cfg.VAL_EPOCH_END if a.split == "val" and a.epoch_start is None else start)
    if start < 1 or end < start:
        p.error("Invalid checkpoint epoch range")
    for epoch in range(start, end + 1):
        checkpoint = cfg.PROJECT_ROOT / "output/checkpoints/train/ostrack" / cfg.CONFIG / f"OSTrack_ep{epoch:04d}.pth.tar"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    offset = cfg.VAL_OFFSET if a.split == "val" else cfg.TEST_OFFSET
    for epoch in range(start, end + 1):
        cfg.result_dir(a.split, epoch).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CSTANTIUAV_ROOT=str(cfg.DATASET_ROOT), CUDA_VISIBLE_DEVICES=cfg.GPU)
    cmd = [sys.executable, str(cfg.PROJECT_ROOT / "tracking/test.py"),
           "--tracker_name", "ostrack", "--tracker_param", cfg.CONFIG,
           "--dataset_name", "cstantiuav_" + a.split, "--epoch_start", str(start), "--epoch_end", str(end),
           "--result_offset", str(offset), "--threads", str(a.threads), "--num_gpus", str(cfg.NUM_GPUS),
           "--track_mode", "LONG", "--ablation_mode", "MAIN"]
    if a.sequence is not None:
        cmd.extend(["--sequence", a.sequence])
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cfg.PROJECT_ROOT, env=env, check=True)
    if a.sequence is None:
        from pathlib import Path
        labels = sorted((Path(cfg.DATASET_ROOT) / a.split).glob("*/IR_label.json"))
        if not labels:
            raise RuntimeError(f"No CST labels found for {a.split}")
        for epoch in range(start, end + 1):
            for label in labels:
                out = cfg.result_dir(a.split, epoch) / (label.parent.name + ".txt")
                if not out.is_file():
                    raise FileNotFoundError(f"Incomplete tracking: {out}")
                pred = json.loads(out.read_text(encoding="utf-8"))["res"]
                gt = json.loads(label.read_text(encoding="utf-8"))["gt"]
                if len(pred) != len(gt):
                    raise ValueError(f"Incomplete tracking: {out}, {len(pred)} vs {len(gt)} frames")
        print("All requested CST sequence results are complete.")

if __name__ == "__main__":
    main()
