"""ProtoSSL's pipeline on chest X-rays, one stage per invocation (as ProtoSSL's protossl.trainer --pipeline-stage):

    learn-prototypes-supervised    SupProto (ProtoViT) training. upstream: warm + joint, from DINOv2 backbone weights
                                   or an export with a labelled bank. downstream (ProtoSSL's -ft arms): from an
                                   assigned export, the joint stage until validation stops improving
    project-prototypes-supervised  class-restricted projection (ProtoViT's push) of an export's labelled bank
    learn-prototype-assignments    n prototypes per label from any export's bank (ilp_effect_size) -> assigned export
    compute-embeddings             a bank's image-level activations on train / val / test -> embeddings.pt

    python -m protossl_rad.trainer --pipeline-stage <stage> --output-dir <empty dir> \\
        --pretrained-weights <weights> <data> [stage options]

<data> is a data manifest and one of its label sets: --data-manifest <dir> --labels <label set> and --dataset NAME ROOT
for each of its datasets (a pretrain manifest: upstream, a downstream one: downstream). Every stage records the sha256
of its weights and of the manifest's provenance.json in its outputs, which protossl_rad.tools.verify_runs checks
later. Every stage but compute-embeddings writes its model as protossl_export.pth, the next stage's
--pretrained-weights. Frozen transfer (pila from a ProtoSSL MCR export, rila from a projected SupProto MCR export) is
learn-prototype-assignments -> project-prototypes-supervised -> compute-embeddings ->
protossl_rad.tools.probe_embeddings (slurm/ila.sh). learn-prototypes-supervised and project-prototypes-supervised run
under DDP (one srun task per GPU on one node, or torchrun); the other stages on one process.
"""

import argparse
import json
import os
from dataclasses import asdict

import torch
import torch.distributed as dist
from torch.utils.data import ConcatDataset, DataLoader

from protossl_rad.datasets import file_sha256
from protossl_rad.datasets.cxr import make_manifest_dataset, open_data_manifest
from protossl_rad.defines import RAD_DINO_MEAN, RAD_DINO_STD
from protossl_rad.downstream import assign_prototypes, assigned_supproto, compute_embeddings, preprocessing_transform
from protossl_rad.models import EXPORT_FORMAT, VisionTransformer, load_pretrained, make_export
from protossl_rad.supproto import EXPORT_NAME, SupProto, TrainConfig, project, train
from protossl_rad.supproto._train import AUTOCAST_DTYPES
from protossl_rad.supproto._transforms import IMAGE_SIZE, train_transform

STAGES = (
    "learn-prototypes-supervised",
    "project-prototypes-supervised",
    "learn-prototype-assignments",
    "compute-embeddings",
)
# stages that run under DDP; the others refuse more than one process
DISTRIBUTED_STAGES = ("learn-prototypes-supervised", "project-prototypes-supervised")
PARTS = ("train", "val", "test")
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
# the only backbone weights that aren't an export: checked, being a third-party release
DINOV2_VITB14_SHA256 = "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73"
DINOV2_PREPROCESSING = {"image_size": IMAGE_SIZE, "mean": list(RAD_DINO_MEAN), "std": list(RAD_DINO_STD)}
# 14 labels x 147 = 2058 prototypes, the nearest multiple of 14 to ProtoSSL MCR's 2048
SUPPROTO_PROTOTYPES_PER_LABEL = 147
# ProtoSSL's ECG experiments (configs/target-guided-14ppl.yaml)
ASSIGNED_PROTOTYPES_PER_LABEL = 14
ASSIGNMENT_STRATEGIES = ("ilp_effect_size",)


def init_distributed() -> torch.device:
    """
    torchrun's env, or one srun task per GPU (SLURM_PROCID / SLURM_NTASKS / SLURM_LOCALID, the GPU SLURM_LOCALID among
    the node's visible GPUs; on several nodes MASTER_ADDR = the first node, which slurm/trainer.sh sets), or a single
    process. no device_id to init_process_group: with one,
    torch 2.7 creates the NCCL communicators eagerly and nonblocking, which can deadlock the NCCL watchdog (see
    slurm/trainer.sh's TORCH_NCCL_USE_COMM_NONBLOCKING)
    """
    if "RANK" in os.environ:
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        dist.init_process_group("nccl")
    elif int(os.environ.get("SLURM_NTASKS", "1")) > 1:
        address = "127.0.0.1"
        if int(os.environ["SLURM_JOB_NUM_NODES"]) > 1:
            address = os.environ.get("MASTER_ADDR", "")
            if not address:
                raise RuntimeError("several nodes need MASTER_ADDR, the first node (see slurm/trainer.sh)")
        local = int(os.environ["SLURM_LOCALID"])
        torch.cuda.set_device(local)
        port = 20000 + int(os.environ["SLURM_JOB_ID"]) % 20000
        dist.init_process_group(
            "nccl",
            init_method=f"tcp://{address}:{port}",
            rank=int(os.environ["SLURM_PROCID"]),
            world_size=int(os.environ["SLURM_NTASKS"]),
        )
    else:
        local = 0
    return torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")


class Data:
    """
    a stage's images and labels: one label set of a data manifest, a pretrain manifest (upstream) or a downstream one
    """

    def __init__(self, args: argparse.Namespace):
        self.paths = dict(args.dataset)
        self.manifest = open_data_manifest(args.data_manifest)
        if sorted(self.paths) != self.manifest.datasets:
            raise ValueError(
                f"{args.data_manifest} lists {self.manifest.datasets}, --dataset gave {sorted(self.paths)}"
            )
        self.upstream = self.manifest.role == "pretrain"
        self.label_set = args.labels
        entry = self.manifest.label_set(self.label_set)
        self.label_subset = args.label_subset
        self.label_names = list(self.label_subset or entry["label_names"])
        self.train_subset = args.train_subset
        if self.train_subset is not None and self.train_subset not in self.manifest.train_subset_sizes:
            raise ValueError(f"--train-subset must be one of {self.manifest.train_subset_sizes}")
        self.provenance = {
            "data_manifest": self.manifest.root,
            "data_manifest_sha256": self.manifest.sha256,
            "datasets": self.paths,
            **self.identity(),
        }

    def identity(self) -> dict:
        # what a bank's labels were learnt on: a later stage on the same bank must use the same (`check_same_data`)
        return {
            "image_set_sha256": self.manifest.image_set_sha256,
            "label_set": self.label_set,
            "label_set_id": self.manifest.label_set_id(self.label_set),
            "label_encoding": self.manifest.label_set(self.label_set)["encoding"],
            "label_subset": self.label_subset,
            "train_subset": self.train_subset,
        }

    def check_same_data(self, source: dict, weights: str) -> None:
        """
        :param source: the meta of an export whose bank is labelled on some data (learn-prototypes-supervised's,
            learn-prototype-assignments', project-prototypes-supervised's)
        """
        # exports from before data manifests recorded their images as the label set's images.csv sha256 and no label
        # set identity (their labels were checked equal to mcr-v2's when it was built)
        recorded = dict(source)
        if "image_set_sha256" not in recorded and "label_set_images_sha256" in recorded:
            recorded = {"image_set_sha256": recorded["label_set_images_sha256"]}
        for key, value in self.identity().items():
            if key in recorded and recorded[key] != value:
                raise ValueError(f"{weights} was labelled on {key} {recorded[key]}, this data has {value}")

    def split(self, split: str, transform) -> ConcatDataset:
        # images missing from this node's cache are built first, by one process at a time (the cache's build lock):
        # no cache preflight per node, concurrent jobs and ranks wait for the first builder
        return make_manifest_dataset(
            self.manifest,
            dataset_paths=self.paths,
            split=split,
            transform=transform,
            build_cache=True,
            label_set=self.label_set,
            label_subset=self.label_subset,
            train_subset=self.train_subset if split == "train" else None,
        )

    @staticmethod
    def labels(data: ConcatDataset) -> torch.Tensor:
        return torch.cat([d.labels for d in data.datasets])

    @staticmethod
    def image_keys(data: ConcatDataset) -> list[str]:
        return [f"{d.name}/{image_id}" for d in data.datasets for image_id in d._df["image_id"]]

    @staticmethod
    def source_ids(data: ConcatDataset) -> torch.Tensor:
        # patients, distinct across datasets (each dataset numbers its own from 0), for the patient bootstrap
        ids, offset = [], 0
        for d in data.datasets:
            ids.append(d.source_ids + offset)
            offset += int(d.source_ids.max()) + 1 if len(d.source_ids) else 0
        return torch.cat(ids)


def _is_export(path: str) -> bool:
    obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return isinstance(obj, dict) and obj.get("format") == EXPORT_FORMAT


def _is_projected(meta: dict) -> bool:
    # exports from before the stage names recorded the projection as "pushed"
    return bool(meta.get("projected", meta.get("pushed", False)))


def resolve_weights(args: argparse.Namespace) -> None:
    """
    sets args.weights_file and args.weights_sha256, the file the stage reads and records (rank 0's on every rank):
    --pretrained-weights may be another stage's latest/, which can move to a new run while this one runs, so every
    load reads the file it pointed to at the start (published files never change)
    """
    resolved = [None]
    if not dist.is_initialized() or dist.get_rank() == 0:
        weights_file = os.path.realpath(args.pretrained_weights)
        resolved = [(weights_file, file_sha256(weights_file))]
    if dist.is_initialized():
        dist.broadcast_object_list(resolved, src=0)
    args.weights_file, args.weights_sha256 = resolved[0]


def _provenance(args: argparse.Namespace, data: Data) -> dict:
    # this stage's: its weights, data, commit and job
    return {
        "pipeline_stage": args.pipeline_stage,
        "pretrained_weights": os.path.abspath(args.pretrained_weights),
        "pretrained_weights_realpath": args.weights_file,
        "pretrained_weights_sha256": args.weights_sha256,
        **data.provenance,
        "commit": os.environ.get("PROTOSSL_RAD_COMMIT"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }


def _config(args: argparse.Namespace, **kwargs) -> TrainConfig:
    return TrainConfig(
        batch_size_per_gpu=args.batch_size_per_gpu,
        num_workers=args.num_workers,
        seed=args.seed,
        autocast_dtype=None if args.float32 else "bfloat16",
        log_every=args.log_every,
        max_batches=args.max_batches,
        **kwargs,
    )


def learn_config(args: argparse.Namespace, upstream: bool) -> TrainConfig:
    # learn-prototypes-supervised's: upstream ProtoViT's warm + joint epochs, downstream ProtoSSL's fine-tuning
    return _config(
        args,
        schedule="protovit" if upstream else "plateau",
        max_epochs=args.max_epochs,
        plateau_patience=args.plateau_patience,
        early_stopping_patience=args.early_stopping_patience,
        drop_path_rate=args.drop_path_rate,
        drop_last=args.drop_last,
        export_epochs=tuple(args.export_epochs or ()),
        warm_epochs=args.warm_epochs,
        joint_epochs=args.joint_epochs,
        joint_lr_step_epochs=args.joint_lr_step_epochs,
        pos_weight=not args.no_pos_weight,
        subprototype_max_cos=args.subprototype_max_cos,
        coherence_margin=args.coherence_margin,
    )


def _log(output_dir: str, record: dict) -> None:
    print(json.dumps(record), flush=True)
    with open(os.path.join(output_dir, "metrics.jsonl"), "a") as f:
        f.write(json.dumps(record) + "\n")


def _save(obj, path: str) -> None:
    torch.save(obj, f"{path}.tmp")
    os.replace(f"{path}.tmp", path)


def _loader(args: argparse.Namespace, dataset, device: torch.device) -> DataLoader:
    # in dataset order, capped by --max-batches (smoke tests)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size_per_gpu,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        shuffle=False,
    )
    for i, batch in enumerate(loader):
        if args.max_batches is not None and i >= args.max_batches:
            return
        yield batch


def _check_labelled(args: argparse.Namespace, source: dict, data: Data) -> None:
    """
    :param source: the meta of an export whose bank must be label-specific (learn-prototypes-supervised's,
        learn-prototype-assignments' or project-prototypes-supervised's) for the data's labels, labelled on the same
        images, label set and subsets as the data
    """
    if "label_names" not in source or "n_prototypes_per_label" not in source:
        raise ValueError(
            f"{args.pretrained_weights} has no label-specific bank (label_names, n_prototypes_per_label): "
            "run learn-prototype-assignments on it first"
        )
    if source["label_names"] != data.label_names:
        raise ValueError(f"{args.pretrained_weights} has labels {source['label_names']}, the data {data.label_names}")
    data.check_same_data(source, args.pretrained_weights)


def _labelled_supproto(args: argparse.Namespace, export: tuple, data: Data) -> SupProto:
    """
    the SupProto of a loaded export (load_pretrained's) whose bank is label-specific for the data (`_check_labelled`),
    matched as its bank
    """
    backbone, bank, info = export
    source = info["meta"]
    _check_labelled(args, source, data)
    model = SupProto(
        backbone=backbone,
        n_labels=len(data.label_names),
        n_prototypes_per_label=source["n_prototypes_per_label"],
        n_subprototypes=bank.n_subprototypes,
        radius=bank.radius,
        chunk_size=args.chunk_size,
    )
    model.bank.load_state_dict(bank.state_dict())
    model.bank.tie_tolerance = bank.tie_tolerance
    return model


def learn_prototypes_supervised(args: argparse.Namespace, data: Data, device: torch.device) -> None:
    """
    from DINOv2 backbone weights (a new bank, --n-prototypes-per-label per label, upstream only), or from an export
    with a bank for the data's labels (its backbone and bank, e.g. an assigned export: ProtoSSL's -ft arms)
    """
    train_dataset = data.split("train", train_transform())
    torch.manual_seed(args.seed)  # the bank init, the same on every rank
    meta = _provenance(args, data)
    if _is_export(args.weights_file):
        export = load_pretrained(args.weights_file, chunk_size=args.chunk_size)
        model, info = _labelled_supproto(args, export, data), export[2]
        if args.n_prototypes_per_label not in (None, model.n_prototypes_per_label):
            raise ValueError(f"{args.pretrained_weights} has {model.n_prototypes_per_label} prototypes per label")
        # train_transform's crop size and normalization are DINOv2_PREPROCESSING's
        if info["preprocessing"] != DINOV2_PREPROCESSING:
            raise ValueError(f"{args.pretrained_weights} has preprocessing {info['preprocessing']}")
        # training matches exactly as ProtoViT, also from a projected bank (its tie tolerance is the projection's)
        model.bank.tie_tolerance = None
        vit_config, preprocessing = info["vit"], info["preprocessing"]
        meta["source_meta"] = info["meta"]
    else:
        if not data.upstream:
            raise ValueError(
                "downstream, learn-prototypes-supervised fine-tunes an assigned export (ProtoSSL's -ft arms); "
                "from DINOv2 weights (ProtoSSL's supproto-direct) isn't built"
            )
        if meta["pretrained_weights_sha256"] != DINOV2_VITB14_SHA256:
            raise ValueError(
                f"{args.pretrained_weights} is neither an export nor the released dinov2_vitb14_pretrain.pth"
            )
        backbone = VisionTransformer(**DINOV2_VITB14)
        state = torch.load(args.weights_file, map_location="cpu", weights_only=True)
        backbone.load_state_dict(state, strict=True)
        model = SupProto(
            backbone=backbone,
            n_labels=len(data.label_names),
            n_prototypes_per_label=args.n_prototypes_per_label or SUPPROTO_PROTOTYPES_PER_LABEL,
            chunk_size=args.chunk_size,
        )
        vit_config, preprocessing = DINOV2_VITB14, DINOV2_PREPROCESSING
    val_dataset = data.split("val", preprocessing_transform(preprocessing))
    config = learn_config(args, data.upstream)
    train(
        model,
        train_dataset=train_dataset,
        train_labels=Data.labels(train_dataset),
        label_names=data.label_names,
        val_dataset=val_dataset if len(val_dataset) else None,
        config=config,
        output_dir=args.output_dir,
        device=device,
        vit_config=vit_config,
        preprocessing=preprocessing,
        meta=meta,
    )


def project_prototypes_supervised(args: argparse.Namespace, data: Data, device: torch.device) -> None:
    export = load_pretrained(args.weights_file, chunk_size=args.chunk_size)
    info = export[2]
    source = info["meta"]
    if _is_projected(source):
        raise ValueError(f"{args.pretrained_weights} is already projected")
    transform = preprocessing_transform(info["preprocessing"])
    train_dataset = data.split("train", transform)
    model = _labelled_supproto(args, export, data)
    # validation cross entropy upstream only (downstream, the linear probe evaluates)
    val_dataset = data.split("val", transform) if data.upstream else None
    config = _config(args)
    pos_weight = source.get("pos_weight")
    project(
        model,
        label_names=data.label_names,
        train_dataset=train_dataset,
        val_dataset=val_dataset if val_dataset is not None and len(val_dataset) else None,
        pos_weight=None if pos_weight is None else torch.tensor(pos_weight),
        config=config,
        output_dir=args.output_dir,
        device=device,
        vit_config=info["vit"],
        preprocessing=info["preprocessing"],
        meta={
            **{k: v for k, v in source.items() if k != "pushed"},
            "pipeline_stage": args.pipeline_stage,
            "projection": {**_provenance(args, data), "config": asdict(config)},
        },
        image_keys=Data.image_keys(train_dataset),
    )


def learn_prototype_assignments(args: argparse.Namespace, data: Data, device: torch.device) -> None:
    backbone, bank, info = load_pretrained(args.weights_file, chunk_size=args.chunk_size)
    backbone.to(device).eval()
    bank.to(device)
    train_dataset = data.split("train", preprocessing_transform(info["preprocessing"]))
    n_per_label = args.n_prototypes_per_label or ASSIGNED_PROTOTYPES_PER_LABEL
    _log(args.output_dir, {"event": "start", "stage": "assign", "train_images": len(train_dataset)})
    autocast = AUTOCAST_DTYPES.get(_config(args).autocast_dtype) if device.type == "cuda" else None
    features = compute_embeddings(backbone, bank, _loader(args, train_dataset, device), device, autocast)
    # on the CPU, as ProtoSSL's: the GPU only runs the forward pass (compute_embeddings returns CPU tensors), so the
    # effect sizes and their negative resamples don't depend on the device
    assignment = assign_prototypes(features["embeddings"], features["labels"], n_per_label, seed=args.seed)
    model = assigned_supproto(backbone, bank, assignment.selected_indices_by_class, args.chunk_size)
    _save(
        {"label_names": data.label_names, **assignment._asdict()},
        os.path.join(args.output_dir, "assignment.pt"),
    )
    _save(
        make_export(
            backbone=backbone.state_dict(),
            prototypes=model.bank.prototypes,
            vit=info["vit"],
            radius=model.bank.radius,
            tie_tolerance=model.bank.tie_tolerance,
            preprocessing=info["preprocessing"],
            meta={
                **_provenance(args, data),
                "objective": "assigned",
                "assignment_strategy": args.assignment_strategy,
                "seed": args.seed,
                "label_names": data.label_names,
                "n_prototypes_per_label": n_per_label,
                "projected": False,
                "source_meta": info["meta"],
            },
        ),
        os.path.join(args.output_dir, EXPORT_NAME),
    )
    chosen = assignment.association_matrix.gather(0, assignment.selected_indices_by_class.T)  # (K, C)
    _log(
        args.output_dir,
        {
            "event": "assign",
            "source_prototypes": bank.n_prototypes,
            "n_prototypes_per_label": n_per_label,
            "objective": float(chosen.sum()),
            "effect_size_mean": dict(zip(data.label_names, chosen.mean(0).tolist())),
            "effect_size_min": dict(zip(data.label_names, chosen.min(0).values.tolist())),
            "n_positive": dict(zip(data.label_names, assignment.n_positive.tolist())),
        },
    )


def compute_embeddings_stage(args: argparse.Namespace, data: Data, device: torch.device) -> None:
    backbone, bank, info = load_pretrained(args.weights_file, chunk_size=args.chunk_size)
    # the probe trains on the bank's training images: the bank was assigned / projected on this data
    _check_labelled(args, info["meta"], data)
    backbone.to(device).eval()
    bank.to(device)
    transform = preprocessing_transform(info["preprocessing"])
    autocast = AUTOCAST_DTYPES.get(_config(args).autocast_dtype) if device.type == "cuda" else None
    out = {"label_names": None, "meta": {**_provenance(args, data), "source_meta": info["meta"]}}
    for part in PARTS:
        dataset = data.split(part, transform)
        if not len(dataset):
            continue
        out[part] = compute_embeddings(backbone, bank, _loader(args, dataset, device), device, autocast)
        n = len(out[part]["labels"])  # all of them unless --max-batches
        out[part]["source_ids"] = Data.source_ids(dataset)[:n]
        out[part]["image_keys"] = Data.image_keys(dataset)[:n]
        _log(args.output_dir, {"event": "embeddings", "part": part, "images": len(out[part]["labels"])})
    out["label_names"] = data.label_names
    _save(out, os.path.join(args.output_dir, "embeddings.pt"))


RUN = {
    "learn-prototypes-supervised": learn_prototypes_supervised,
    "project-prototypes-supervised": project_prototypes_supervised,
    "learn-prototype-assignments": learn_prototype_assignments,
    "compute-embeddings": compute_embeddings_stage,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pipeline-stage", required=True, choices=STAGES)
    parser.add_argument("--output-dir", required=True, help="must not exist or be empty")
    parser.add_argument(
        "--pretrained-weights",
        required=True,
        help="full path: DINOv2 backbone weights (learn-prototypes-supervised) or a protossl-vit-v1 export",
    )
    parser.add_argument("--data-manifest", required=True, help="full path to the data manifest directory")
    parser.add_argument("--labels", required=True, help="the data manifest's label set to use")
    parser.add_argument(
        "--dataset",
        nargs=2,
        action="append",
        metavar=("NAME", "PATH"),
        required=True,
        help="each of the data manifest's datasets and the full path to its root",
    )
    parser.add_argument(
        "--label-subset",
        nargs="+",
        metavar="LABEL",
        help="the label set's labels to keep, in this order (default: all of them)",
    )
    parser.add_argument(
        "--train-subset",
        type=int,
        metavar="N",
        help="the data manifest's nested training subset of N images (ProtoSSL's data subset experiments), "
        "val and test stay whole",
    )
    parser.add_argument(
        "--n-prototypes-per-label",
        type=int,
        help=f"learn-prototypes-supervised (default {SUPPROTO_PROTOTYPES_PER_LABEL}) or "
        f"learn-prototype-assignments (default {ASSIGNED_PROTOTYPES_PER_LABEL})",
    )
    parser.add_argument("--assignment-strategy", choices=ASSIGNMENT_STRATEGIES, default="ilp_effect_size")
    parser.add_argument("--chunk-size", type=int, default=256, help="prototypes matched at once (memory bound)")
    parser.add_argument("--batch-size-per-gpu", type=int, default=defaults.batch_size_per_gpu)
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers, help="per GPU")
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--float32", action="store_true", help="no bfloat16 autocast")
    parser.add_argument("--log-every", type=int, default=defaults.log_every)
    parser.add_argument("--max-batches", type=int, help="smoke tests: cap the batches of every loop")
    training = parser.add_argument_group("learn-prototypes-supervised")
    training.add_argument("--warm-epochs", type=int, default=defaults.warm_epochs)
    training.add_argument("--joint-epochs", type=int, default=defaults.joint_epochs)
    training.add_argument("--joint-lr-step-epochs", type=int, default=defaults.joint_lr_step_epochs)
    training.add_argument(
        "--subprototype-max-cos",
        type=lambda v: None if v == "none" else float(v),
        default=defaults.subprototype_max_cos,
        help="cap on the cosine between two subprototypes of a prototype (ProtoSSL MCR's), 'none' = vanilla ProtoViT",
    )
    training.add_argument(
        "--coherence-margin",
        type=float,
        default=defaults.coherence_margin,
        help="hinge of the coherence loss (ProtoSSL MCR's), 0 = vanilla ProtoViT",
    )
    training.add_argument("--no-pos-weight", action="store_true", help="unweighted cross entropy (vanilla ProtoViT)")
    training.add_argument(
        "--drop-path-rate",
        type=float,
        default=defaults.drop_path_rate,
        help="the backbone's stochastic depth, linear in depth up to this rate (default: ProtoViT's DeiT backbones', "
        "as ProtoSSL MCRN; SupProto MCR trained with 0)",
    )
    training.add_argument(
        "--drop-last",
        action="store_true",
        help="drop each epoch's last partial batch, as ProtoViT and SupProto MCR (default: keep it, ceil(images / "
        "global batch) iterations per epoch, ProtoSSL MCRN's epoch length)",
    )
    training.add_argument(
        "--export-epochs",
        type=int,
        nargs="+",
        metavar="EPOCH",
        help="upstream: also export the model after each of these epochs, protossl_export_epoch<NNN>.pth (e.g. at "
        "ProtoSSL MCRN's trajectory exports)",
    )
    fine_tune = parser.add_argument_group(
        "learn-prototypes-supervised downstream (ProtoSSL's -ft: plateau lr and early stopping on val_loss)"
    )
    fine_tune.add_argument("--max-epochs", type=int, default=defaults.max_epochs)
    fine_tune.add_argument("--plateau-patience", type=int, default=defaults.plateau_patience)
    fine_tune.add_argument("--early-stopping-patience", type=int, default=defaults.early_stopping_patience)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = init_distributed()
    world = dist.get_world_size() if dist.is_initialized() else 1
    if world > 1 and args.pipeline_stage not in DISTRIBUTED_STAGES:
        raise ValueError(f"{args.pipeline_stage} runs on one process, got {world}")
    rank = dist.get_rank() if dist.is_initialized() else 0
    if rank == 0 and os.path.isdir(args.output_dir) and os.listdir(args.output_dir):
        raise FileExistsError(f"{args.output_dir} is not empty")
    os.makedirs(args.output_dir, exist_ok=True)
    resolve_weights(args)
    RUN[args.pipeline_stage](args, Data(args), device)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
