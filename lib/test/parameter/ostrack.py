import os

from lib.config.ostrack.config import cfg, update_config_from_file
from lib.test.evaluation.environment import env_settings
from lib.test.utils import TrackerParams


def parameters(yaml_name: str, run_id=None):
    params = TrackerParams()
    project_dir = env_settings().prj_dir
    save_dir = env_settings().save_dir

    yaml_file = os.path.join(project_dir, f"experiments/ostrack/{yaml_name}.yaml")
    update_config_from_file(yaml_file)

    epoch = os.environ.get("EVAL_EPOCH", None)
    if epoch is None:
        epoch = run_id
    if epoch is None:
        epoch = cfg.TEST.EPOCH
    epoch = int(epoch)
    cfg.TEST.EPOCH = epoch
    if os.environ.get("TRACK_MODE"):
        cfg.TEST.TRACK_MODE = os.environ["TRACK_MODE"].strip().upper()
    if os.environ.get("ABLATION_MODE"):
        cfg.TEST.ABLATION_MODE = os.environ["ABLATION_MODE"].strip().upper()

    params.cfg = cfg
    params.template_factor = cfg.TEST.TEMPLATE_FACTOR
    params.template_size = cfg.TEST.TEMPLATE_SIZE
    params.search_factor = cfg.TEST.SEARCH_FACTOR
    params.search_size = cfg.TEST.SEARCH_SIZE
    params.checkpoint = os.path.join(
        save_dir,
        f"checkpoints/train/ostrack/{yaml_name}/OSTrack_ep{epoch:04d}.pth.tar",
    )
    params.save_all_boxes = False

    print("test config:", cfg)
    print("test checkpoint:", params.checkpoint)
    return params
