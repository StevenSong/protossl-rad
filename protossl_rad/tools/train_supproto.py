"""SupProto MCR pretraining: ProtoViT supervised on a label set's CheXbert report labels, from ImageNet DINOv2 weights
(see protossl_rad.supproto._train). Run one process per GPU through slurm/train_supproto.sh, or a single process:

    python -m protossl_rad.tools.train_supproto --output-dir <empty dir> \\
        --label-set <label set dir> --label-set-sha256 <its images.csv sha256> \\
        --dataset chexpertplus <root> --dataset mimic-cxr <root> --dataset rexgradient <root> \\
        --pretrained <dinov2_vitb14_pretrain.pth> --pretrained-sha256 <its sha256>

Under srun (SLURM_NTASKS > 1, one node) or torchrun the processes train with DDP, one GPU each.

--push-from <pre-push export> --push-from-sha256 <its sha256> instead of --pretrained only pushes that export's bank
(from a train_supproto run on the same label set) over the training images with the current push, writing push.pt and
protossl_export_push.pth (the export's meta plus the push's provenance).
"""

import argparse
import os
from dataclasses import asdict

import torch
import torch.distributed as dist

from protossl_rad.datasets.cxr import CHEXBERT_LABELS, make_pretrain_dataset, open_label_set
from protossl_rad.datasets.cxr._label_set import file_sha256
from protossl_rad.defines import RAD_DINO_MEAN, RAD_DINO_STD
from protossl_rad.models import VisionTransformer, load_pretrained
from protossl_rad.supproto import SupProto
from protossl_rad.supproto._train import TrainConfig, push, train
from protossl_rad.supproto._transforms import IMAGE_SIZE, eval_transform, train_transform

# the released dinov2_vitb14_pretrain.pth, with the ViT kwargs ProtoSSL MCR's export records (dinov2-protossl
# export_protossl.py), so both arms' exports share one ViT config
DINOV2_VITB14 = {
    "img_size": 518,
    "patch_size": 14,
    "embed_dim": 768,
    "depth": 12,
    "num_heads": 12,
    "mlp_ratio": 4.0,
    "in_chans": 3,
    "qkv_bias": True,
    "proj_bias": True,
    "ffn_bias": True,
    "layerscale": 1e-5,
    "interpolate_antialias": False,
    "interpolate_offset": 0.1,
}
# 14 labels x 147 = 2058 prototypes, the nearest multiple of 14 to ProtoSSL MCR's 2048
N_PROTOTYPES_PER_LABEL = 147


def init_distributed() -> torch.device:
    """
    torchrun's env, or one srun task per GPU on one node (SLURM_PROCID / SLURM_NTASKS / SLURM_LOCALID, the GPU
    SLURM_LOCALID among the node's visible GPUs), or a single process. no device_id to init_process_group: with one,
    torch 2.7 creates the NCCL communicators eagerly and nonblocking, which can deadlock the NCCL watchdog (see
    slurm/train_supproto.sh's TORCH_NCCL_USE_COMM_NONBLOCKING)
    """
    if "RANK" in os.environ:
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        dist.init_process_group("nccl")
    elif int(os.environ.get("SLURM_NTASKS", "1")) > 1:
        if int(os.environ["SLURM_JOB_NUM_NODES"]) != 1:
            raise RuntimeError("one node only (see slurm/train_supproto.sh)")
        local = int(os.environ["SLURM_LOCALID"])
        torch.cuda.set_device(local)
        port = 20000 + int(os.environ["SLURM_JOB_ID"]) % 20000
        dist.init_process_group(
            "nccl",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=int(os.environ["SLURM_PROCID"]),
            world_size=int(os.environ["SLURM_NTASKS"]),
        )
    else:
        local = 0
    return torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")


def parse_args() -> argparse.Namespace:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", required=True, help="must not exist or be empty")
    parser.add_argument("--label-set", required=True, help="full path to the label set directory")
    parser.add_argument("--label-set-sha256", required=True, help="sha256 of the label set's images.csv")
    parser.add_argument(
        "--dataset",
        nargs=2,
        action="append",
        required=True,
        metavar=("NAME", "PATH"),
        help="pretraining dataset name and full path to its root, one per dataset of the label set",
    )
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument("--pretrained", help="full path to dinov2_vitb14_pretrain.pth: train, then push")
    start.add_argument("--push-from", help="full path to a train_supproto pre-push export: only push it")
    parser.add_argument("--pretrained-sha256", help="with --pretrained")
    parser.add_argument("--push-from-sha256", help="with --push-from")
    parser.add_argument("--n-prototypes-per-label", type=int, default=N_PROTOTYPES_PER_LABEL)
    parser.add_argument("--chunk-size", type=int, default=256, help="prototypes matched at once (memory bound)")
    parser.add_argument("--warm-epochs", type=int, default=defaults.warm_epochs)
    parser.add_argument("--joint-epochs", type=int, default=defaults.joint_epochs)
    parser.add_argument("--joint-lr-step-epochs", type=int, default=defaults.joint_lr_step_epochs)
    parser.add_argument("--batch-size-per-gpu", type=int, default=defaults.batch_size_per_gpu)
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers, help="per GPU")
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument(
        "--subprototype-max-cos",
        type=lambda v: None if v == "none" else float(v),
        default=defaults.subprototype_max_cos,
        help="cap on the cosine between two subprototypes of a prototype (ProtoSSL MCR's), 'none' = vanilla ProtoViT",
    )
    parser.add_argument(
        "--coherence-margin",
        type=float,
        default=defaults.coherence_margin,
        help="hinge of the coherence loss (ProtoSSL MCR's), 0 = vanilla ProtoViT",
    )
    parser.add_argument("--no-pos-weight", action="store_true", help="unweighted cross entropy (vanilla ProtoViT)")
    parser.add_argument("--float32", action="store_true", help="no bfloat16 autocast")
    parser.add_argument("--log-every", type=int, default=defaults.log_every)
    parser.add_argument("--max-batches", type=int, help="smoke tests: cap the batches of every loop")
    args = parser.parse_args()
    weights, sha = ("pretrained", "pretrained_sha256") if args.pretrained else ("push_from", "push_from_sha256")
    if getattr(args, sha) is None:
        parser.error(f"--{weights.replace('_', '-')} needs --{sha.replace('_', '-')}")
    return args


def push_from(args, label_set, datasets: dict, device: torch.device) -> None:
    """
    the --push-from run: rebuild the SupProto of a pre-push export (checked to come from train_supproto on this label
    set) and push it over the training images
    """
    backbone, bank, info = load_pretrained(args.push_from, chunk_size=args.chunk_size)
    source = info["meta"]
    if source.get("objective") != "supproto" or source.get("pushed") is not False:
        raise ValueError(f"{args.push_from} is not a SupProto pre-push export")
    if source.get("label_set_images_sha256") != label_set.images_sha256:
        raise ValueError(f"{args.push_from} was trained on another label set ({source.get('label_set_images_sha256')})")
    if source["label_names"] != CHEXBERT_LABELS:
        raise ValueError(f"{args.push_from} has labels {source['label_names']}")
    model = SupProto(
        backbone=backbone,
        n_labels=len(CHEXBERT_LABELS),
        n_prototypes_per_label=source["n_prototypes_per_label"],
        n_subprototypes=bank.n_subprototypes,
        radius=bank.radius,
        chunk_size=args.chunk_size,
    )
    model.bank.load_state_dict(bank.state_dict())
    config = TrainConfig(
        batch_size_per_gpu=args.batch_size_per_gpu,
        num_workers=args.num_workers,
        autocast_dtype=None if args.float32 else "bfloat16",
        max_batches=args.max_batches,
    )
    push(
        model,
        label_names=CHEXBERT_LABELS,
        push_dataset=datasets["push"],
        val_dataset=datasets["val"],
        pos_weight=None if source["pos_weight"] is None else torch.tensor(source["pos_weight"]),
        config=config,
        output_dir=args.output_dir,
        device=device,
        vit_config=info["vit"],
        preprocessing=info["preprocessing"],
        meta={
            **source,
            "pushed_from": os.path.abspath(args.push_from),
            "pushed_from_sha256": args.push_from_sha256,
            "push_commit": os.environ.get("PROTOSSL_RAD_COMMIT"),
            "push_slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "push_config": asdict(config),
        },
        image_keys=datasets["image_keys"],
    )


def main() -> None:
    args = parse_args()
    device = init_distributed()
    rank = dist.get_rank() if dist.is_initialized() else 0
    if rank == 0 and os.path.isdir(args.output_dir) and os.listdir(args.output_dir):
        raise FileExistsError(f"{args.output_dir} is not empty")

    label_set = open_label_set(args.label_set, args.label_set_sha256)
    dataset_paths = dict(args.dataset)
    weights, sha = (
        (args.pretrained, args.pretrained_sha256) if args.pretrained else (args.push_from, args.push_from_sha256)
    )
    if file_sha256(weights) != sha:
        raise ValueError(f"{weights} doesn't have sha256 {sha}")

    common = {
        "dataset_paths": dataset_paths,
        "image_manifest": label_set.image_manifest,
        "report_labels_paths": label_set.report_labels_paths,
    }
    train_dataset = make_pretrain_dataset(split="train", transform=train_transform(), **common)
    push_dataset = make_pretrain_dataset(split="train", transform=eval_transform(), **common)
    # CheXpert+ has no val split, its part is empty
    val_dataset = make_pretrain_dataset(split="val", transform=eval_transform(), **common)
    for part in (train_dataset, push_dataset, val_dataset):
        assert all(d.label_names == CHEXBERT_LABELS for d in part.datasets)
    train_labels = torch.cat([d.labels for d in train_dataset.datasets])
    image_keys = [f"{d.name}/{image_id}" for d in push_dataset.datasets for image_id in d._df["image_id"]]
    if args.push_from:
        datasets = {"push": push_dataset, "val": val_dataset if len(val_dataset) else None, "image_keys": image_keys}
        push_from(args, label_set, datasets, device)
        if dist.is_initialized():
            dist.destroy_process_group()
        return

    torch.manual_seed(args.seed)  # the bank init, the same on every rank
    backbone = VisionTransformer(**DINOV2_VITB14)
    backbone.load_state_dict(torch.load(args.pretrained, map_location="cpu", weights_only=True), strict=True)
    model = SupProto(
        backbone=backbone,
        n_labels=len(CHEXBERT_LABELS),
        n_prototypes_per_label=args.n_prototypes_per_label,
        chunk_size=args.chunk_size,
    )
    config = TrainConfig(
        warm_epochs=args.warm_epochs,
        joint_epochs=args.joint_epochs,
        joint_lr_step_epochs=args.joint_lr_step_epochs,
        batch_size_per_gpu=args.batch_size_per_gpu,
        num_workers=args.num_workers,
        seed=args.seed,
        pos_weight=not args.no_pos_weight,
        subprototype_max_cos=args.subprototype_max_cos,
        coherence_margin=args.coherence_margin,
        autocast_dtype=None if args.float32 else "bfloat16",
        log_every=args.log_every,
        max_batches=args.max_batches,
    )
    train(
        model,
        train_dataset=train_dataset,
        train_labels=train_labels,
        label_names=CHEXBERT_LABELS,
        push_dataset=push_dataset,
        val_dataset=val_dataset if len(val_dataset) else None,
        config=config,
        output_dir=args.output_dir,
        device=device,
        vit_config=DINOV2_VITB14,
        preprocessing={"image_size": IMAGE_SIZE, "mean": list(RAD_DINO_MEAN), "std": list(RAD_DINO_STD)},
        meta={
            "label_set": label_set.root,
            "label_set_images_sha256": label_set.images_sha256,
            "datasets": dataset_paths,
            "pretrained": os.path.abspath(args.pretrained),
            "pretrained_sha256": args.pretrained_sha256,
            "commit": os.environ.get("PROTOSSL_RAD_COMMIT"),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        },
        image_keys=image_keys,
    )
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
