import torch
from torch.utils.data.distributed import DistributedSampler

from lib.train.dataset import (
    AntiUAV410,
    AntiUAV300,
    CSTAntiUAV,
)
from lib.train.data import LTRLoader, opencv_loader, processing, sampler
import lib.train.data.transforms as tfm
from lib.utils.misc import is_main_process


def update_settings(settings, cfg):
    settings.print_interval = cfg.TRAIN.PRINT_INTERVAL
    settings.search_area_factor = {
        "template": cfg.DATA.TEMPLATE.FACTOR,
        "search": cfg.DATA.SEARCH.FACTOR,
    }
    settings.output_sz = {
        "template": cfg.DATA.TEMPLATE.SIZE,
        "search": cfg.DATA.SEARCH.SIZE,
    }
    settings.center_jitter_factor = {
        "template": cfg.DATA.TEMPLATE.CENTER_JITTER,
        "search": cfg.DATA.SEARCH.CENTER_JITTER,
    }
    settings.scale_jitter_factor = {
        "template": cfg.DATA.TEMPLATE.SCALE_JITTER,
        "search": cfg.DATA.SEARCH.SCALE_JITTER,
    }
    settings.grad_clip_norm = cfg.TRAIN.GRAD_CLIP_NORM
    settings.new_module_grad_clip_norm = getattr(
        cfg.TRAIN, "NEW_MODULE_GRAD_CLIP_NORM", cfg.TRAIN.GRAD_CLIP_NORM
    )
    settings.print_stats = None
    settings.batchsize = cfg.TRAIN.BATCH_SIZE
    settings.scheduler_type = cfg.TRAIN.SCHEDULER.TYPE
    settings.fix_bn = getattr(cfg.TRAIN, "FIX_BN", False)
    settings.save_epoch_interval = getattr(cfg.TRAIN, "SAVE_EPOCH_INTERVAL", 1)
    settings.save_last_n_epoch = getattr(cfg.TRAIN, "SAVE_LAST_N_EPOCH", 1)
    settings.recovery_candidates = int(getattr(cfg.TRAIN, "RECOVERY_CANDIDATES", 1))


def names2datasets(name_list, settings, image_loader):
    datasets = []
    for name in name_list:
        if name == "antiuav410":
            datasets.append(
                AntiUAV410(
                    root=settings.env.antiuav410_dir,
                    split="train",
                    image_loader=image_loader,
                )
            )
        elif name in ("antiuav300", "antiuav300_train"):
            datasets.append(
                AntiUAV300(
                    root=settings.env.antiuav300_dir,
                    split="train",
                    image_loader=image_loader,
                )
            )
        elif name == "antiuav300_val":
            datasets.append(
                AntiUAV300(
                    root=settings.env.antiuav300_dir,
                    split="val",
                    image_loader=image_loader,
                )
            )
        elif name in ("cstantiuav", "cstantiuav_train", "cstantiuav_val"):
            datasets.append(CSTAntiUAV(
                split="val" if name == "cstantiuav_val" else "train",
                image_loader=image_loader,
            ))
        else:
            raise ValueError(f"Unsupported dataset: {name}")
    return datasets


def build_dataloaders(cfg, settings):
    transform_joint = tfm.Transform(
        tfm.ToGrayscale(probability=0.05),
        tfm.RandomHorizontalFlip(probability=0.5),
    )
    transform_train = tfm.Transform(
        tfm.ToTensorAndJitter(0.2),
        tfm.RandomHorizontalFlip_Norm(probability=0.5),
        tfm.Normalize(mean=cfg.DATA.MEAN, std=cfg.DATA.STD),
    )
    transform_val = tfm.Transform(
        tfm.ToTensor(),
        tfm.Normalize(mean=cfg.DATA.MEAN, std=cfg.DATA.STD),
    )

    train_processing = processing.STARKProcessing(
        search_area_factor=settings.search_area_factor,
        output_sz=settings.output_sz,
        center_jitter_factor=settings.center_jitter_factor,
        scale_jitter_factor=settings.scale_jitter_factor,
        mode="sequence",
        transform=transform_train,
        joint_transform=transform_joint,
        settings=settings,
    )
    val_processing = processing.STARKProcessing(
        search_area_factor=settings.search_area_factor,
        output_sz=settings.output_sz,
        center_jitter_factor=settings.center_jitter_factor,
        scale_jitter_factor=settings.scale_jitter_factor,
        mode="sequence",
        transform=transform_val,
        joint_transform=transform_joint,
        settings=settings,
    )

    settings.num_template = getattr(cfg.DATA.TEMPLATE, "NUMBER", 1)
    settings.num_search = getattr(cfg.DATA.SEARCH, "NUMBER", 1)
    if settings.num_search != 1:
        raise ValueError(f"ReTrackIR requires DATA.SEARCH.NUMBER=1, got {settings.num_search}")
    sampler_mode = getattr(cfg.DATA, "SAMPLER_MODE", "causal")
    negative_probability = float(getattr(cfg.TRAIN, "PRESENCE_NEG_PROB", 0.20))
    hard_negative_probability = float(getattr(cfg.TRAIN, "PRESENCE_HARD_NEG_PROB", 0.15))

    train_dataset = sampler.TrackingSampler(
        datasets=names2datasets(cfg.DATA.TRAIN.DATASETS_NAME, settings, opencv_loader),
        p_datasets=cfg.DATA.TRAIN.DATASETS_RATIO,
        samples_per_epoch=cfg.DATA.TRAIN.SAMPLE_PER_EPOCH,
        max_gap=cfg.DATA.MAX_SAMPLE_INTERVAL,
        num_search_frames=settings.num_search,
        num_template_frames=settings.num_template,
        processing=train_processing,
        frame_sample_mode=sampler_mode,
        train_cls=False,
        negative_search_prob=negative_probability,
        hard_negative_prob=hard_negative_probability,
        recovery_sample_prob=float(cfg.TRAIN.RECOVERY_SAMPLE_PROB),
        recovery_old_prob=float(cfg.TRAIN.RECOVERY_OLD_PROB),
        recovery_motion_prob=float(cfg.TRAIN.RECOVERY_MOTION_PROB),
        recovery_reappear_prob=float(cfg.TRAIN.RECOVERY_REAPPEAR_PROB),
        recovery_max_lag=int(cfg.TRAIN.RECOVERY_MAX_LAG),
        recovery_train_factors=cfg.TRAIN.RECOVERY_TRAIN_FACTORS,
        recovery_negative_prob=float(cfg.TRAIN.RECOVERY_NEGATIVE_PROB),
        wrong_lock_prob=float(cfg.TRAIN.WRONG_LOCK_PROB),
        thermal_negative_prob=float(cfg.TRAIN.THERMAL_NEGATIVE_PROB),
    )
    train_sampler = DistributedSampler(train_dataset) if settings.local_rank != -1 else None
    train_loader = LTRLoader(
        "train",
        train_dataset,
        training=True,
        batch_size=cfg.TRAIN.BATCH_SIZE,
        shuffle=train_sampler is None,
        num_workers=cfg.TRAIN.NUM_WORKER,
        drop_last=True,
        stack_dim=1,
        sampler=train_sampler,
    )

    loaders = [train_loader]
    val_names = getattr(cfg.DATA.VAL, "DATASETS_NAME", [None])
    if val_names and val_names[0] is not None:
        val_dataset = sampler.TrackingSampler(
            datasets=names2datasets(val_names, settings, opencv_loader),
            p_datasets=cfg.DATA.VAL.DATASETS_RATIO,
            samples_per_epoch=cfg.DATA.VAL.SAMPLE_PER_EPOCH,
            max_gap=cfg.DATA.MAX_SAMPLE_INTERVAL,
            num_search_frames=settings.num_search,
            num_template_frames=settings.num_template,
            processing=val_processing,
            frame_sample_mode=sampler_mode,
            train_cls=False,
            negative_search_prob=negative_probability,
            hard_negative_prob=hard_negative_probability,
            recovery_sample_prob=float(cfg.TRAIN.RECOVERY_SAMPLE_PROB),
            recovery_old_prob=float(cfg.TRAIN.RECOVERY_OLD_PROB),
            recovery_motion_prob=float(cfg.TRAIN.RECOVERY_MOTION_PROB),
            recovery_reappear_prob=float(cfg.TRAIN.RECOVERY_REAPPEAR_PROB),
            recovery_max_lag=int(cfg.TRAIN.RECOVERY_MAX_LAG),
            recovery_train_factors=cfg.TRAIN.RECOVERY_TRAIN_FACTORS,
        )
        val_sampler = DistributedSampler(val_dataset) if settings.local_rank != -1 else None
        loaders.append(
            LTRLoader(
                "val",
                val_dataset,
                training=False,
                batch_size=cfg.TRAIN.BATCH_SIZE,
                num_workers=cfg.TRAIN.NUM_WORKER,
                drop_last=True,
                stack_dim=1,
                sampler=val_sampler,
                epoch_interval=cfg.TRAIN.VAL_EPOCH_INTERVAL,
            )
        )
    return loaders


def get_optimizer_scheduler(net, cfg):
    backbone_parameters = []
    original_head_parameters = []
    new_module_parameters = []
    other_parameters = []

    model = net.module if hasattr(net, "module") else net
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(True)
        if name.startswith("backbone."):
            backbone_parameters.append(parameter)
        elif name.startswith("box_head."):
            original_head_parameters.append(parameter)
        elif name.startswith("recovery_refiner.") or name.startswith("state_head."):
            new_module_parameters.append(parameter)
        else:
            other_parameters.append(parameter)

    new_multiplier = float(getattr(cfg.TRAIN, "NEW_MODULE_MULTIPLIER", 1.0))
    param_groups = [
        {
            "params": backbone_parameters,
            "lr": cfg.TRAIN.LR * cfg.TRAIN.BACKBONE_MULTIPLIER,
            "name": "backbone_all",
        },
        {"params": original_head_parameters, "lr": cfg.TRAIN.LR, "name": "box_head"},
        {
            "params": new_module_parameters,
            "lr": cfg.TRAIN.LR * new_multiplier,
            "name": "recovery_and_state",
        },
    ]
    if other_parameters:
        param_groups.append({"params": other_parameters, "lr": cfg.TRAIN.LR, "name": "other"})

    param_groups = [group for group in param_groups if group["params"]]
    if is_main_process():
        print("Optimizer parameter groups:")
        for group in param_groups:
            count = sum(parameter.numel() for parameter in group["params"])
            print(f"  {group['name']}: lr={group['lr']:.3e}, parameters={count:,}")

    if cfg.TRAIN.OPTIMIZER != "ADAMW":
        raise ValueError(f"Unsupported optimizer: {cfg.TRAIN.OPTIMIZER}")
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=cfg.TRAIN.LR,
        weight_decay=cfg.TRAIN.WEIGHT_DECAY,
    )

    scheduler_type = str(cfg.TRAIN.SCHEDULER.TYPE).lower()
    if scheduler_type == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=cfg.TRAIN.LR_DROP_EPOCH,
            gamma=float(cfg.TRAIN.SCHEDULER.DECAY_RATE),
        )
    elif scheduler_type == "warmup_cosine":
        total_epochs = max(2, int(cfg.TRAIN.EPOCH))
        warmup_epochs = max(1, int(getattr(cfg.TRAIN.SCHEDULER, "WARMUP_EPOCHS", 1)))
        warmup_start = float(getattr(cfg.TRAIN.SCHEDULER, "WARMUP_START_FACTOR", 0.25))
        min_factor = float(getattr(cfg.TRAIN.SCHEDULER, "MIN_LR_FACTOR", 0.05))
        warmup_start = min(max(warmup_start, 1e-3), 1.0)
        min_factor = min(max(min_factor, 0.0), 1.0)

        target_lrs = [group["lr"] for group in optimizer.param_groups]
        for group, target_lr in zip(optimizer.param_groups, target_lrs):
            group["lr"] = target_lr * warmup_start
            group["initial_lr"] = target_lr * warmup_start

        def lr_lambda(epoch_index):
            if epoch_index <= 0:
                return 1.0
            if epoch_index <= warmup_epochs:
                alpha = epoch_index / float(warmup_epochs)
                target_scale = warmup_start + (1.0 - warmup_start) * alpha
            else:
                progress = (epoch_index - warmup_epochs) / float(
                    max(1, total_epochs - warmup_epochs)
                )
                progress = min(max(progress, 0.0), 1.0)
                cosine = 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.141592653589793)).item())
                target_scale = min_factor + (1.0 - min_factor) * cosine
            return target_scale / warmup_start

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    else:
        raise ValueError(f"Unsupported scheduler: {cfg.TRAIN.SCHEDULER.TYPE}")
    return optimizer, scheduler
