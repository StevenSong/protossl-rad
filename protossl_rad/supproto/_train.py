"""
SupProto (the ProtoViT arm of the MCR comparison), as two stages of ProtoSSL's pipeline:
    learn-prototypes-supervised    train(): ProtoViT's warm and joint stages on binary multi-label targets, or
                                   (schedule "plateau", ProtoSSL's -ft) its joint stage until validation stops improving
    project-prototypes-supervised  project(): one class-restricted push (projection) over the training images
each writing its model as a protossl-vit-v1 export. ProtoViT's slots stage (no slots here) and last-layer stage are
not run: downstream trains its own classifier on the transferred bank.
"""

import json
import math
import os
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Subset

from ..models import make_export
from ..tools.linear_probe import auroc
from ._losses import LossWeights, multilabel_cross_entropy, supproto_losses
from ._model import SupProto
from ._optim import param_groups
from ._project import WithIndex, project_prototypes

AUTOCAST_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16}
# every pipeline stage writes its model as this export in its output dir
EXPORT_NAME = "protossl_export.pth"
# a projected prototype reproduces its projection match when its activation on the source image is within this of 1
REPRODUCED = 1e-3


SCHEDULES = ("protovit", "plateau")


@dataclass(frozen=True)
class TrainConfig:
    # "protovit": warm_epochs + joint_epochs (below). "plateau": ProtoSSL's ECG fine-tuning (configs/
    # target-guided-14ppl.yaml) on ProtoViT's joint stage: from epoch 0 the joint lrs, x plateau_factor after
    # plateau_patience epochs without a lower validation loss, stopping after early_stopping_patience such epochs
    # (or max_epochs); the model of the lowest validation loss is the stage's
    schedule: str = "protovit"
    max_epochs: int = 1000
    plateau_patience: int = 3
    plateau_factor: float = 0.1
    early_stopping_patience: int = 10
    # ProtoViT trains 5 warm + 10 joint epochs, stepping the joint lr x0.1 after 5 of them. the defaults keep those
    # proportions over ProtoSSL MCR's 50 epochs at its global batch of 320 (4 GPUs x 80)
    warm_epochs: int = 17
    joint_epochs: int = 33
    joint_lr_step_epochs: int = 17  # StepLR step_size, stepped after every joint epoch as ProtoViT
    joint_lr_gamma: float = 0.1
    batch_size_per_gpu: int = 80
    num_workers: int = 16
    seed: int = 0
    weights: LossWeights = field(default_factory=LossWeights)
    # ProtoSSL MCR's cap on the cosine between two subprototypes of a prototype (dinov2-protossl
    # proto.subprototype_max_cos), so both arms' banks train under it. None = vanilla ProtoViT, no cap
    subprototype_max_cos: float | None = 0.9
    # ProtoSSL MCR's coherence hinge (dinov2-protossl proto.coherence_margin): pulls a prototype's subprototypes
    # together only down to cosine 0.7, so with the cap they settle in [0.7, 0.9]. 0 = ProtoViT's, pulls toward 1
    coherence_margin: float = 0.3
    pos_weight: bool = True  # weight each label's positives by n_neg / n_pos over the training labels
    # the backbone's stochastic depth, rising linearly with depth to this rate: ProtoViT's DeiT backbones' (timm's
    # drop_path_rate 0.1) and ProtoSSL MCRN's. SupProto MCR trained without
    drop_path_rate: float = 0.1
    # keep each epoch's last partial batch: an epoch is ceil(images / global batch) iterations, ProtoSSL MCRN's epoch
    # length (DistributedSampler pads a rank's share with repeated images when the images don't split evenly over the
    # ranks). True = ProtoViT's training loader, which drops it (SupProto MCR trained so)
    drop_last: bool = False
    # ProtoViT schedule: the epochs after which an extra export of the model so far is written,
    # protossl_export_epoch<NNN>.pth (e.g. at ProtoSSL MCRN's trajectory exports). the final export is always written
    export_epochs: tuple[int, ...] = ()
    autocast_dtype: str | None = "bfloat16"  # the forward pass, None = float32
    log_every: int = 50
    max_batches: int | None = None  # smoke tests: caps the batches of every epoch, validation and the projection


def label_pos_weight(labels: torch.Tensor) -> torch.Tensor:
    # (N, L) binary -> (L,) n_neg / n_pos, as ProtoSSL's ECG PrototypeSupervisor
    pos = labels.sum(dim=0).double()
    if (pos == 0).any():
        raise ValueError("every label needs a positive training image for its pos_weight")
    return ((labels.shape[0] - pos) / pos).float()


def _rank_world() -> tuple[int, int]:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _all_reduce_mean(x: torch.Tensor) -> torch.Tensor:
    if dist.is_available() and dist.is_initialized():
        x = x.clone()
        dist.all_reduce(x)
        x /= dist.get_world_size()
    return x


def _all_gather_rows(x: torch.Tensor) -> torch.Tensor:
    # concatenate every rank's rows in rank order, the ranks may hold different row counts
    if not (dist.is_available() and dist.is_initialized()):
        return x
    world = dist.get_world_size()
    count = torch.tensor([x.shape[0]], device=x.device)
    counts = [torch.empty_like(count) for _ in range(world)]
    dist.all_gather(counts, count)
    n_max = int(max(c.item() for c in counts))
    padded = torch.zeros(n_max, *x.shape[1:], dtype=x.dtype, device=x.device)
    padded[: x.shape[0]] = x
    bufs = [torch.empty_like(padded) for _ in range(world)]
    dist.all_gather(bufs, padded)
    return torch.cat([b[: int(c.item())] for b, c in zip(bufs, counts)])


def _autocast(device: torch.device, dtype: str | None):
    return torch.autocast(device.type, dtype=AUTOCAST_DTYPES.get(dtype, torch.float32), enabled=dtype is not None)


class _Run:
    # the state shared by the stages of one train() call
    def __init__(
        self, model: SupProto, config: TrainConfig, output_dir: str, device: torch.device, label_names: Sequence[str]
    ):
        self.model = model
        self.label_names = list(label_names)
        self.config = config
        self.output_dir = output_dir
        self.device = device
        self.rank, self.world = _rank_world()
        self.is_main = self.rank == 0
        self.metrics_file = os.path.join(output_dir, "metrics.jsonl")

    def log(self, record: dict) -> None:
        if not self.is_main:
            return
        print(json.dumps(record), flush=True)
        with open(self.metrics_file, "a") as f:
            f.write(json.dumps(record) + "\n")

    def memory(self) -> dict:
        # this rank's peak GPU memory so far, in GiB (allocated by tensors; reserved includes the caching allocator)
        if self.device.type != "cuda":
            return {}
        return {
            "max_mem_allocated_gib": torch.cuda.max_memory_allocated(self.device) / 2**30,
            "max_mem_reserved_gib": torch.cuda.max_memory_reserved(self.device) / 2**30,
        }

    def loader(self, dataset: Dataset, *, shuffle: bool, sampler=None, drop_last: bool | None = None) -> DataLoader:
        # drop_last: default shuffle (training drops the last partial batch, evaluation keeps it)
        workers = self.config.num_workers
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size_per_gpu,
            sampler=sampler,
            shuffle=False,
            num_workers=workers,
            pin_memory=self.device.type == "cuda",
            drop_last=shuffle if drop_last is None else drop_last,
            persistent_workers=shuffle and workers > 0,
        )

    def capped(self, loader: DataLoader):
        for i, batch in enumerate(loader):
            if self.config.max_batches is not None and i >= self.config.max_batches:
                return
            yield batch

    def shard(self, dataset: Dataset) -> Dataset:
        # every rank's own images, without DistributedSampler's padding (repeated images would skew the metrics)
        return Subset(dataset, range(self.rank, len(dataset), self.world))  # type: ignore[arg-type]

    def losses(self, logits: torch.Tensor, match, labels: torch.Tensor, pos_weight: torch.Tensor | None) -> dict:
        # the training loss terms, weighted (the loss is their sum)
        return supproto_losses(
            self.model,
            logits.float(),
            match,
            labels,
            weights=self.config.weights,
            pos_weight=pos_weight,
            subprototype_max_cos=self.config.subprototype_max_cos,
            coherence_margin=self.config.coherence_margin,
        )

    @torch.no_grad()
    def validate(self, dataset: Dataset, pos_weight: torch.Tensor | None) -> dict:
        model = self.model
        model.eval()
        scores, labels = [], []
        # the training loss summed over batches, weighted by batch size (as Lightning's val_loss)
        loss_sum = torch.zeros(2, device=self.device)
        for batch in self.capped(self.loader(self.shard(dataset), shuffle=False)):
            images = batch["image"].to(self.device, non_blocking=True)
            batch_labels = batch["label"].to(self.device)
            with _autocast(self.device, self.config.autocast_dtype):
                logits, match = model(images)
            logits = logits.float()
            loss = torch.stack(list(self.losses(logits, match, batch_labels, pos_weight).values())).sum()
            loss_sum += torch.stack([loss * len(images), loss.new_tensor(len(images))])
            # each label's positive-class log-odds
            scores.append(logits[..., 1] - logits[..., 0])
            labels.append(batch_labels)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(loss_sum)
        n_labels = model.n_labels
        scores = torch.cat(scores) if scores else torch.empty(0, n_labels, device=self.device)
        labels = torch.cat(labels) if labels else torch.empty(0, n_labels, dtype=torch.long, device=self.device)
        scores, labels = _all_gather_rows(scores), _all_gather_rows(labels)
        logits = torch.stack([torch.zeros_like(scores), scores], dim=-1)
        per_label = auroc(scores.cpu(), labels.cpu()).float()
        return {
            "val_images": scores.shape[0],
            "val_loss": float(loss_sum[0] / loss_sum[1]),
            "val_crs_ent": float(multilabel_cross_entropy(logits, labels.long(), pos_weight)),
            "val_macro_auroc": float(per_label.nanmean()),
            "val_auroc": dict(zip(self.label_names, per_label.tolist())),
        }


def train(
    model: SupProto,
    *,  # enforce kwargs
    train_dataset: Dataset,
    train_labels: torch.Tensor,
    label_names: Sequence[str],
    val_dataset: Dataset | None,
    config: TrainConfig,
    output_dir: str,
    device: torch.device,
    vit_config: dict,
    preprocessing: dict,
    meta: dict,
) -> dict:
    """
    the learn-prototypes-supervised stage: train a SupProto model in place, under DDP if torch.distributed is
    initialized (each rank passes the same datasets and an identically initialized model on its own device). writes
    to output_dir (on rank 0): metrics.jsonl and protossl_export.pth (protossl-vit-v1 of the latent, not projected
    bank; meta records the objective, labels and training). returns the last epoch's record. under the plateau
    schedule the model (in place and exported) is the epoch of the lowest validation loss, selected_epoch in meta

    :param train_dataset: augmented training images, {"image", "label"} items
    :param train_labels: (N, L) its binary labels, for pos_weight
    :param label_names: (L,) recorded in the export and validation metrics
    :param val_dataset: un-augmented validation images, or None
    :param vit_config: the backbone's VisionTransformer kwargs, for the export
    :param preprocessing: the export's {"image_size", "mean", "std"}
    :param meta: provenance recorded in the export (e.g. label set, pretrained weights, commit)
    """
    if config.schedule not in SCHEDULES:
        raise ValueError(f"unknown schedule {config.schedule}, expected one of {SCHEDULES}")
    if config.schedule == "plateau" and val_dataset is None:
        raise ValueError("the plateau schedule needs validation images")
    if config.export_epochs and (
        config.schedule != "protovit"
        or sorted(set(config.export_epochs)) != list(config.export_epochs)
        or not 0 < config.export_epochs[0] <= config.export_epochs[-1] < config.warm_epochs + config.joint_epochs
    ):
        raise ValueError(
            f"export_epochs {config.export_epochs}: increasing epochs before the last of the protovit schedule's "
            f"{config.warm_epochs + config.joint_epochs} (its final export is always written)"
        )
    if len(label_names) != model.n_labels or train_labels.shape[1] != model.n_labels:
        raise ValueError(
            f"the model has {model.n_labels} labels, got {len(label_names)} names, labels {tuple(train_labels.shape)}"
        )
    run = _Run(model, config, output_dir, device, label_names)
    os.makedirs(output_dir, exist_ok=True)
    # model init (the caller's seed) is the same on every rank, augmentation draws differ per rank
    torch.manual_seed(config.seed + run.rank)
    model.to(device)
    model.backbone.set_drop_path(config.drop_path_rate)
    pos_weight = label_pos_weight(train_labels).to(device) if config.pos_weight else None

    # warm and joint train the same parameters (the last layer stays at its class connections), so one DDP wrapper
    # built after the first set_stage serves both
    model.set_stage("warm")
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    if run.world > 1:
        ddp = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None)
    else:
        ddp = model
    sampler = DistributedSampler(
        train_dataset,
        num_replicas=run.world,
        rank=run.rank,
        shuffle=True,
        seed=config.seed,
        drop_last=config.drop_last,
    )
    loader = run.loader(train_dataset, shuffle=True, sampler=sampler, drop_last=config.drop_last)
    iters_per_epoch = len(loader) if config.max_batches is None else min(len(loader), config.max_batches)
    # a rank's images per epoch: whole batches, or with drop_last off its whole share (the last batch partial)
    rank_images_per_epoch = min(len(sampler), iters_per_epoch * config.batch_size_per_gpu)
    planned_epochs = config.warm_epochs + config.joint_epochs if config.schedule == "protovit" else None
    run.log(
        {
            "event": "start",
            "world_size": run.world,
            "global_batch": run.world * config.batch_size_per_gpu,
            "train_images": len(train_dataset),  # type: ignore[arg-type]
            "iters_per_epoch": iters_per_epoch,
            "images_seen": None if planned_epochs is None else planned_epochs * rank_images_per_epoch * run.world,
            "pos_weight": None if pos_weight is None else pos_weight.tolist(),
            "config": asdict(config),
        }
    )

    epoch, iteration = 0, 0
    start = time.time()

    def train_epoch(stage: str, optimizer: torch.optim.Optimizer) -> dict:
        # one epoch of a stage, then the epoch record (bank statistics, validation)
        nonlocal epoch, iteration
        model.set_stage(stage)
        assert [n for n, p in model.named_parameters() if p.requires_grad] == trainable
        sampler.set_epoch(epoch)
        ddp.train()
        window, window_iters, window_start = None, 0, time.time()
        for batch in run.capped(loader):
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            with _autocast(device, config.autocast_dtype):
                logits, match = ddp(images)
            terms = run.losses(logits, match, labels, pos_weight)
            loss = torch.stack(list(terms.values())).sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            iteration += 1

            values = torch.stack([loss.detach(), *(t.detach() for t in terms.values())]).float()
            window = values if window is None else window + values
            window_iters += 1
            if window_iters == config.log_every or iteration % iters_per_epoch == 0:
                mean = _all_reduce_mean(window / window_iters)
                if not torch.isfinite(mean).all():
                    raise FloatingPointError(f"non-finite loss at iteration {iteration}: {mean.tolist()}")
                elapsed = time.time() - window_start
                run.log(
                    {
                        "event": "train",
                        "stage": stage,
                        "epoch": epoch,
                        "iteration": iteration,
                        **dict(zip(["loss", *terms], mean.tolist())),
                        **{f"lr_{g['name']}": g["lr"] for g in optimizer.param_groups},
                        "images_per_s": window_iters * run.world * config.batch_size_per_gpu / elapsed,
                        **run.memory(),
                        "elapsed_s": time.time() - start,
                    }
                )
                window, window_iters, window_start = None, 0, time.time()
        record = {"event": "epoch", "stage": stage, "epoch": epoch, "iteration": iteration}
        record |= {f"bank_{k}": float(v) for k, v in model.bank.statistics().items()}
        if val_dataset is not None:
            record |= run.validate(val_dataset, pos_weight)
        epoch += 1
        return record

    record: dict = {}
    selected: dict = {}

    def export_meta() -> dict:
        return {
            **meta,
            "pipeline_stage": "learn-prototypes-supervised",
            "objective": "supproto",
            "label_names": run.label_names,
            "n_prototypes_per_label": model.n_prototypes_per_label,
            "projected": False,
            "train_config": asdict(config),
            "pos_weight": None if pos_weight is None else pos_weight.tolist(),
            "epochs": epoch,
            "iterations": iteration,
            **selected,
        }

    if config.schedule == "protovit":
        for stage, n_epochs in (("warm", config.warm_epochs), ("joint", config.joint_epochs)):
            if n_epochs == 0:
                continue
            # a fresh optimizer per stage, as ProtoViT's separate warm and joint optimizers
            optimizer = torch.optim.AdamW(param_groups(model, stage))
            scheduler = None
            if stage == "joint":
                scheduler = torch.optim.lr_scheduler.StepLR(
                    optimizer, step_size=config.joint_lr_step_epochs, gamma=config.joint_lr_gamma
                )
            for _ in range(n_epochs):
                record = train_epoch(stage, optimizer)
                if scheduler is not None:
                    scheduler.step()
                record["elapsed_s"] = time.time() - start
                run.log(record)
                if epoch in config.export_epochs:
                    _export(run, vit_config, preprocessing, export_meta(), name=f"protossl_export_epoch{epoch:03d}.pth")
    else:
        # Lightning's ReduceLROnPlateau, EarlyStopping and ModelCheckpoint on val_loss, as ProtoSSL's fine-tuning.
        # val_loss is all-reduced, so every rank takes the same decisions and keeps the same model
        optimizer = torch.optim.AdamW(param_groups(model, "joint"))
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=config.plateau_factor, patience=config.plateau_patience
        )
        best_loss, best_state, stale = math.inf, None, 0
        while epoch < config.max_epochs and stale < config.early_stopping_patience:
            record = train_epoch("joint", optimizer)
            scheduler.step(record["val_loss"])
            if record["val_loss"] < best_loss:
                best_loss, stale = record["val_loss"], 0
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
                selected = {"selected_epoch": record["epoch"], "selected_val_loss": best_loss}
            else:
                stale += 1
            record |= {**selected, "epochs_without_improvement": stale, "elapsed_s": time.time() - start}
            run.log(record)
        if best_state is None:
            raise FloatingPointError("no epoch had a finite validation loss")
        model.load_state_dict(best_state)
        run.log({"event": "selected", **selected, "epochs": epoch})

    _export(run, vit_config, preprocessing, export_meta())
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    return record


def project(
    model: SupProto,
    *,  # enforce kwargs
    label_names: Sequence[str],
    train_dataset: Dataset,
    val_dataset: Dataset | None,
    pos_weight: torch.Tensor | None,
    config: TrainConfig,
    output_dir: str,
    device: torch.device,
    vit_config: dict,
    preprocessing: dict,
    meta: dict,
    image_keys: Sequence[str] | None = None,
) -> dict:
    """
    the project-prototypes-supervised stage: ProtoViT's class-restricted push (projection) of a trained or assigned
    SupProto over the un-augmented training images (the export preprocessing), under DDP if torch.distributed is
    initialized. writes to output_dir (on rank 0): metrics.jsonl, projection.pt (provenance) and protossl_export.pth,
    whose meta is `meta` (the caller's: the source export's plus this stage's provenance) with "projected" and
    "n_projected". returns the projection record, which checks each projected prototype on its own source image
    (source_activation_min, source_reproduced: the share within REPRODUCED of 1). config gives the loader and autocast
    settings; pos_weight the validation cross entropy's
    """
    if len(label_names) != model.n_labels:
        raise ValueError(f"the model has {model.n_labels} labels, got {len(label_names)} names")
    if image_keys is not None and len(image_keys) != len(train_dataset):  # type: ignore[arg-type]
        raise ValueError("image_keys must name every train_dataset image")
    run = _Run(model, config, output_dir, device, label_names)
    os.makedirs(output_dir, exist_ok=True)
    model.to(device)
    pos_weight = None if pos_weight is None else pos_weight.to(device)
    run.log({"event": "start", "stage": "project", "world_size": run.world, "train_images": len(train_dataset)})  # type: ignore[arg-type]
    record = _projection(run, train_dataset, val_dataset, pos_weight, preprocessing, image_keys)
    _export(run, vit_config, preprocessing, {**meta, "projected": True, "n_projected": record["projected"]})
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    return record


def _export(run: _Run, vit_config: dict, preprocessing: dict, meta: dict, name: str = EXPORT_NAME) -> None:
    # the model as a protossl-vit-v1 export in the output dir (rank 0): the stage's protossl_export.pth by default
    if not run.is_main:
        return
    model = run.model
    export = make_export(
        backbone=model.backbone.state_dict(),
        prototypes=model.bank.prototypes,
        vit=vit_config,
        radius=model.bank.radius,
        tie_tolerance=model.bank.tie_tolerance,
        preprocessing=preprocessing,
        meta=meta,
    )
    path = os.path.join(run.output_dir, name)
    torch.save(export, f"{path}.tmp")
    os.replace(f"{path}.tmp", path)
    run.log({"event": "export", "path": path, "projected": meta["projected"], "epochs": meta.get("epochs")})


@torch.no_grad()
def _source_activations(run: _Run, dataset: Dataset, candidates, projected: torch.Tensor) -> torch.Tensor:
    # each projected prototype's activation on its own source image (rank 0's bank, identical on every rank)
    model = run.model
    protos = projected.nonzero().squeeze(1)
    sources = candidates.indices[protos]
    images, slot = sources.unique(return_inverse=True)
    acts = []
    for batch in run.loader(Subset(dataset, images.tolist()), shuffle=False):
        x = batch["image"].to(run.device, non_blocking=True)
        with _autocast(run.device, run.config.autocast_dtype):
            tokens = model.tokens(x)
        acts.append(model.bank(tokens.float(), model.grid_size(x)).activations.float())
    acts = torch.cat(acts) if acts else torch.empty(0, model.bank.n_prototypes, device=run.device)
    return acts[slot, protos]


def _projection(
    run: _Run,
    train_dataset: Dataset,
    val_dataset: Dataset | None,
    pos_weight: torch.Tensor | None,
    preprocessing: dict,
    image_keys: Sequence[str] | None,
) -> dict:
    # every rank searches its shard, project_prototypes merges the candidates, so the banks stay identical. writes
    # projection.pt (rank 0), logs and returns the projection record (with the validation after the projection)
    model, device = run.model, run.device
    projection_start = time.time()
    model.eval()
    indexed = WithIndex(train_dataset)
    # DistributedSampler pads with repeated images, which can't change a prototype's best image
    sampler = DistributedSampler(indexed, num_replicas=run.world, rank=run.rank, shuffle=False)
    loader = run.loader(indexed, shuffle=False, sampler=sampler)
    autocast_dtype = AUTOCAST_DTYPES.get(run.config.autocast_dtype) if device.type == "cuda" else None
    candidates, projected = project_prototypes(model, run.capped(loader), autocast_dtype=autocast_dtype)
    n_projected = int(projected.sum())
    record = {
        "event": "project",
        "projected": n_projected,
        "n_prototypes": model.bank.n_prototypes,
        "mean_activation": float(candidates.activations[projected].mean()) if n_projected else math.nan,
        "tie_tolerance": model.bank.tie_tolerance,
    }
    if run.is_main:
        source = _source_activations(run, train_dataset, candidates, projected)
        record["source_activation_min"] = float(source.min()) if n_projected else math.nan
        record["source_reproduced"] = float((source >= 1 - REPRODUCED).float().mean()) if n_projected else math.nan
        provenance = {
            "activations": candidates.activations.cpu(),
            "indices": candidates.indices.cpu(),
            "patches": candidates.patches.cpu(),
            "projected": projected.cpu(),
            "source_activations": torch.full((model.bank.n_prototypes,), math.nan).index_put_(
                (projected.nonzero().squeeze(1).cpu(),), source.cpu()
            ),
            "image_keys": None
            if image_keys is None
            else [image_keys[i] if i >= 0 else None for i in candidates.indices.tolist()],
            "grid_size": [preprocessing["image_size"] // model.backbone.patch_size] * 2,
        }
        path = os.path.join(run.output_dir, "projection.pt")
        torch.save(provenance, f"{path}.tmp")
        os.replace(f"{path}.tmp", path)
    record |= {"projection_s": time.time() - projection_start, **run.memory()}
    record |= {f"bank_{k}": float(v) for k, v in model.bank.statistics().items()}
    if val_dataset is not None:
        record |= run.validate(val_dataset, pos_weight)
    run.log(record)
    return record
