from ._model import STAGES, SupProto

# ProtoViT's AdamW learning rates per stage (settings.py warm_optimizer_lrs / joint_optimizer_lrs /
# last_layer_optimizer_lr). warm-up trains the prototypes with the backbone nearly frozen
PROTOVIT_LRS = {
    "warm": {"backbone": 1e-7, "prototypes": 3e-3},
    "joint": {"backbone": 5e-5, "prototypes": 3e-3},
    "last": {"last_layer": 1e-4},
}
# ProtoViT sets weight decay 1e-3 on the backbone only; its other groups take AdamW's default 1e-2
BACKBONE_WEIGHT_DECAY = 1e-3
DEFAULT_WEIGHT_DECAY = 1e-2


def param_groups(model: SupProto, stage: str, lrs: dict[str, dict[str, float]] = PROTOVIT_LRS) -> list[dict]:
    """
    AdamW parameter groups of a stage (see SupProto.set_stage), each named for logging
    """
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage}, expected one of {STAGES}")
    modules = {"backbone": model.backbone, "prototypes": model.bank, "last_layer": model.last_layer}
    decay = {"backbone": BACKBONE_WEIGHT_DECAY}
    return [
        {
            "name": name,
            "params": list(modules[name].parameters()),
            "lr": lr,
            "weight_decay": decay.get(name, DEFAULT_WEIGHT_DECAY),
        }
        for name, lr in lrs[stage].items()
    ]
