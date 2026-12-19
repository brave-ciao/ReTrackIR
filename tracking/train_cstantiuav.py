import argparse, os, subprocess, sys
import cst_eval_config as cfg

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=cfg.SEED)
    a = p.parse_args()
    env = dict(os.environ, CSTANTIUAV_ROOT=str(cfg.DATASET_ROOT), CUDA_VISIBLE_DEVICES=cfg.GPU)
    cmd = [sys.executable, str(cfg.PROJECT_ROOT / "lib/train/run_training.py"),
           "--script", "ostrack", "--config", cfg.CONFIG,
           "--save_dir", str(cfg.PROJECT_ROOT / "output"), "--use_lmdb", "0",
           "--use_wandb", "0", "--seed", str(a.seed)]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cfg.PROJECT_ROOT, env=env, check=True)

if __name__ == "__main__":
    main()
