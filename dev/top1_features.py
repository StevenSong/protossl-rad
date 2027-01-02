"""Dev diagnostic (branch dev/top1-features, not a stage run): PadChest (padchest-v3) and VinDr (vindr-v3) features of
the MCR-era and usage-screen banks, for the top-1 prototype / interaction / readout tests (slicing vs salience: are a
bank's single prototypes cohesive for scanner / sex rather than findings, and is it the usage term?). Submitted by
experiments/top1-features.sh, one GPU.

Per model, image set and split (train / val / test, no test for the sets in NO_TEST): final-norm CLS and mean patch token after block 12 (fp16), each
bank's image activations (latent; SupProto MCR also its push), image keys, source ids, the overlap and non-overlap
labels. Same transform and bank call as decompose.py of the 12-20 overlap-gap decomposition (CLS subtracted from the
patch tokens, chunk 256, bf16 autocast; the rotated-bank control in fp32).

Bank-free models (DINOv2 MCRNB, the bank-vs-regime control): a plain backbone state dict, read with REFERENCE's ViT config
and preprocessing (the CXR mean / std it trained with); where a teacher checkpoint is given, also "head" = its DINO
head's L2-normalized bottleneck of the CLS token (as decompose.py does for RAD-DINO's released head).

Rotated-bank control (models in ROTATED): the trained bank plus the same bank under ROTATIONS random rotations
("rotated-<seed>"), on the same backbone, i.e. what prototypes read off these tokens without having been trained on them.
In fp32: bf16 changes which patches a prototype matches when neighbouring patch tokens are nearly unrelated (B) but hardly
when they are smooth (B without the token KoLeo), so comparing those two at bf16 alone would favour the smooth one.

Writes to node-local disk, then copies each file once at the end to OUT (atomic rename); a file already in OUT is
skipped, so a rerun only does what is missing. OUT/meta.json records the commit and each export's realpath + sha256.
"""

import argparse
import copy
import hashlib
import json
import os
import shutil

import torch
from torch.utils.data import DataLoader

from protossl_rad.downstream import preprocessing_transform
from protossl_rad.models import VisionTransformer, load_pretrained
from protossl_rad.prototypes import subtract_cls
from protossl_rad.trainer import Data, parse_args as trainer_args

OUT = "/shared/gpudata/songs1/protossl-rad-shared/dev/2026-12-21-top1-features"
M = "/shared/gpudata/songs1/protossl-rad-shared/data-manifests/"
RUNS = "/shared/gpudata/songs1/protossl-rad-shared/runs/seed0/pretrain/"
DINO = "/shared/gpudata/songs1/protossl-dino-shared/runs/seed0/pretrain/"
# model -> (export: backbone + latent bank, {extra bank name: export on the same backbone})
MODELS = {
    "protossl-mcr": (DINO + "protossl-mcr/learn-prototypes/v2-31982/protossl_export.pth", {}),
    "pclr-mcr": (DINO + "protossl-mcr-pclr/learn-prototypes/v1-32212/protossl_export.pth", {}),
    "supproto-mcr": (RUNS + "supproto-mcr/learn-prototypes-supervised/v1-31564/protossl_export.pth",
                     {"pushed": RUNS + "supproto-mcr/project-prototypes-supervised/v1-31735/protossl_export.pth"}),
    # 12-14 usage screen (mcr-v2, bank -> projector, per-source SK on the projector), usage term weight 0 / 0.1 / 1
    "screen-projector-9209": (DINO + "protossl-mcr-screen-projector/learn-prototypes/v1-32620/protossl_export.pth", {}),
    "screen-usage-0.1-9209": (DINO + "protossl-mcr-screen-usage-0.1/learn-prototypes/v1-32622/protossl_export.pth", {}),
    "screen-usage-1-9209": (DINO + "protossl-mcr-screen-usage-1/learn-prototypes/v1-32624/protossl_export.pth", {}),
    "screen-projector-24559": (DINO + "protossl-mcr-screen-projector/learn-prototypes/v3-32830/protossl_export.pth", {}),
    "screen-usage-1-24559": (DINO + "protossl-mcr-screen-usage-1/learn-prototypes/v3-32828/protossl_export.pth", {}),
}
# trajectories at matched epochs (full passes over each manifest; exports every 2 epochs, iteration = epoch x its/epoch - 1):
# ProtoSSL MCRNB v2-33744 (mcrnb-v1, batch 640, 1,295 its/epoch, 100 epochs; ep066 = the val-selected checkpoint, already
# extracted by the 12-20 decomposition) and ProtoSSL MCRN v1-33107 (mcrn-v1 frontal only, batch 320, 1,885 its/epoch, 50)
for _ep in (2, 4, 6, 10, 16, 24, 34, 50, 80):
    MODELS[f"protossl-mcrnb-ep{_ep:03d}"] = (
        DINO + f"protossl-mcrnb/trajectory-exports/v2-33744/protossl_export_training_{_ep * 1295 - 1}.pth", {})
MODELS["protossl-mcrnb-ep100"] = (DINO + "protossl-mcrnb/learn-prototypes/v2-33744/protossl_export.pth", {})
for _ep in (2, 4, 6, 10, 16, 24, 34):
    MODELS[f"protossl-mcrn-ep{_ep:03d}"] = (
        DINO + f"protossl-mcrn/trajectory-exports/v1-33107/protossl_export_training_{_ep * 1885 - 1}.pth", {})
MODELS["protossl-mcrn-ep050"] = (DINO + "protossl-mcrn/learn-prototypes/v1-33107/protossl_export.pth", {})
# DINOv2 MCRNB v1-34054: ProtoSSL MCRNB v2-33744's recipe with the bank off (DINO + iBOT heads), same exports schedule;
# trajectory exports are plain backbones, the final also has the teacher with its DINO head
REFERENCE = DINO + "protossl-mcrnb/learn-prototypes/v2-33744/protossl_export.pth"
for _ep in (2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 34, 50, 66, 80):
    MODELS[f"dinov2-mcrnb-ep{_ep:03d}"] = (
        DINO + f"dinov2-mcrnb/trajectory-exports/v1-34054/backbone_training_{_ep * 1295 - 1}.pth", {})
MODELS["dinov2-mcrnb-ep100"] = (DINO + "dinov2-mcrnb/learn-backbone/v1-34054/backbone.pth",
                                {"head": DINO + "dinov2-mcrnb/learn-backbone/v1-34054/teacher_checkpoint.pth"})
# the four 20-epoch DINOv2 MCRNB arms (mcrnb-frontal-v1, batch 640, 973 its/epoch; one recipe change each against base),
# plain backbones every 2 epochs; ep020 = the run's final. Their per-epoch DINO heads are applied on CPU to cls12
SCREEN_ARMS = {"base": "v1-34068", "centering": "v1-34069", "momentum": "v1-34070", "lr": "v1-34071"}
for _arm, _v in SCREEN_ARMS.items():
    for _ep in range(2, 21, 2):
        MODELS[f"dinov2-mcrnb-screen-{_arm}-ep{_ep:03d}"] = (
            DINO + f"dinov2-mcrnb-screen-{_arm}/trajectory-exports/{_v}/backbone_training_{_ep * 973 - 1}.pth", {})
# ProtoSSL MCRNB with complete short schedules (mcrnb-frontal-v1, batch 640, 973 its/epoch; otherwise v2-33744's recipe):
# run A = 20 epochs at teacher momentum 0.992, B = 20 at 0.998, C = 10 at 0.992 (is B only less training?). Every 2 epochs;
# the last epoch is the run's published bank (same tensors as its last trajectory export)
SHORT_RUNS = {"20ep-m0.992": ("v1-34104", 20), "20ep-m0.998": ("v1-34106", 20), "10ep-m0.992": ("v1-34108", 10)}
for _run, (_v, _last) in SHORT_RUNS.items():
    _dir = DINO + f"protossl-mcrnb-frontal-{_run}/"
    for _ep in range(2, _last, 2):
        MODELS[f"protossl-mcrnb-frontal-{_run}-ep{_ep:03d}"] = (
            _dir + f"trajectory-exports/{_v}/protossl_export_training_{_ep * 973 - 1}.pth", {})
    MODELS[f"protossl-mcrnb-frontal-{_run}-ep{_last:03d}"] = (_dir + f"learn-prototypes/{_v}/protossl_export.pth", {})
# one change each against run B (20 epochs at 0.998), same manifest and length: no token KoLeo (518 px); 224 / 98 px crops;
# those at batch 1,280 (487 its/epoch, momentum 0.996). Each export's preprocessing sets the image size it is read at
for _run, (_v, _its) in {"20ep-m0.998-no-token-koleo": ("v1-34118", 973), "20ep-m0.998-224px": ("v1-34122", 973),
                         "20ep-m0.996-224px-b1280": ("v1-34124", 487)}.items():
    _dir = DINO + f"protossl-mcrnb-frontal-{_run}/"
    for _ep in range(2, 20, 2):
        MODELS[f"protossl-mcrnb-frontal-{_run}-ep{_ep:03d}"] = (
            _dir + f"trajectory-exports/{_v}/protossl_export_training_{_ep * _its - 1}.pth", {})
    MODELS[f"protossl-mcrnb-frontal-{_run}-ep020"] = (_dir + f"learn-prototypes/{_v}/protossl_export.pth", {})
# one change each against the run without the token KoLeo (8 x 196 px local crops): 4 x 294 px, and 4 x 196 px as its control
# for the number of crops; finals only
for _crops, _v in {"4x294": "v1-34136", "4x196": "v1-34138"}.items():
    _run = f"protossl-mcrnb-frontal-20ep-m0.998-no-token-koleo-local{_crops}"
    MODELS[f"{_run}-ep020"] = (DINO + f"{_run}/learn-prototypes/{_v}/protossl_export.pth", {})
# one change against the run without the token KoLeo: style augmentation (a random tone curve and random gains per frequency
# band on the training crops), aimed at the scanner; final only
MODELS["protossl-mcrnb-frontal-20ep-m0.998-no-token-koleo-style-aug-ep020"] = (
    DINO + "protossl-mcrnb-frontal-20ep-m0.998-no-token-koleo-style-aug/learn-prototypes/v1-34168/protossl_export.pth", {})
# one change against the run without the token KoLeo: global crops of 80 to 100% of the image instead of 50 to 100%, aimed
# at the edges of the lungs; final only
MODELS["protossl-mcrnb-frontal-20ep-m0.998-no-token-koleo-global-scale-0.8-ep020"] = (
    DINO + "protossl-mcrnb-frontal-20ep-m0.998-no-token-koleo-global-scale-0.8/learn-prototypes/v1-34169/protossl_export.pth", {})
# SupProto MCRNB's val-selected checkpoint, latent bank (the 12-20 decomposition has it in bf16)
MODELS["supproto-mcrnb-ep038"] = (
    RUNS + "supproto-mcrnb/learn-prototypes-supervised/v1-33746/protossl_export_epoch038.pth", {})
# SupProto MCRNB = the 20-epoch run on mcrnb-frontal-v1, its final, latent bank
MODELS["supproto-mcrnb-frontal-20ep-ep020"] = (
    RUNS + "supproto-mcrnb-frontal-20ep/learn-prototypes-supervised/v1-34159/protossl_export.pth", {})
# rotated-bank control, fp32: same exports as the models they are named after, under their own names because those models'
# bf16 files can exist too
ROTATIONS = 3
ROTATED = []
for _name in ("protossl-mcrnb-frontal-20ep-m0.998-ep020", "protossl-mcrnb-frontal-20ep-m0.998-no-token-koleo-ep020",
              "protossl-mcrnb-frontal-20ep-m0.998-no-token-koleo-local4x294-ep020",
              "protossl-mcrnb-frontal-20ep-m0.998-no-token-koleo-local4x196-ep020",
              "protossl-mcrnb-frontal-20ep-m0.998-no-token-koleo-style-aug-ep020",
              "protossl-mcrnb-frontal-20ep-m0.998-no-token-koleo-global-scale-0.8-ep020", "supproto-mcrnb-ep038",
              "supproto-mcrnb-frontal-20ep-ep020"):
    MODELS[f"{_name}-rotated"] = MODELS[_name]
    ROTATED.append(f"{_name}-rotated")
# image set -> (manifest, dataset, root, label sets)
IMAGE_SETS = {
    "padchest": (M + "padchest-v3", "padchest", "/opt/gpudata/cxr/padchest", ["padchest-overlap", "padchest-non-overlap"]),
    "vindr": (M + "vindr-v3", "vindr-cxr", "/opt/gpudata/cxr/vindr-cxr", ["vindr-overlap", "vindr-non-overlap"]),
    # the semantically non-overlapping pair, only when asked for (--sets)
    "chexchonet": (M + "chexchonet-v1", "chexchonet", "/opt/gpudata/cxr/chexchonet", ["chexchonet"]),
    "midrc-sccm-virus": (M + "midrc-sccm-virus-v1", "midrc-sccm-virus", "/opt/gpudata/cxr/midrc-sccm-virus",
                         ["midrc-sccm-virus"]),
}
DEFAULT_SETS = ("padchest", "vindr")
PARTS = ("train", "val", "test")
# the sets dev readouts only score on val: their test features aren't made, so nothing can be tuned on them
NO_TEST = ("chexchonet", "midrc-sccm-virus")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def dino_head(teacher_checkpoint):
    """DINOHead MLP (Linear-GELU-Linear-GELU-Linear) -> L2-normalized bottleneck, the last layer's input"""
    t = torch.load(teacher_checkpoint, map_location="cpu", weights_only=False, mmap=True)["teacher"]
    sd = {k[len("dino_head."):]: v.float() for k, v in t.items() if k.startswith("dino_head.mlp.")}
    assert sorted(sd) == [f"mlp.{i}.{w}" for i in (0, 2, 4) for w in ("bias", "weight")], sorted(sd)
    mlp = torch.nn.Sequential(torch.nn.Linear(*sd["mlp.0.weight"].shape[::-1]), torch.nn.GELU(),
                              torch.nn.Linear(*sd["mlp.2.weight"].shape[::-1]), torch.nn.GELU(),
                              torch.nn.Linear(*sd["mlp.4.weight"].shape[::-1]))
    mlp.load_state_dict({k[len("mlp."):]: v for k, v in sd.items()}, strict=True)

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = mlp

        def forward(self, x):
            return torch.nn.functional.normalize(self.mlp(x), dim=-1)
    return Head()


def rotated(bank, seed):
    """a copy of the bank with one random rotation (Haar, up to a reflection) applied to all its subprototypes: keeps every
    cosine between subprototypes, loses their alignment with the tokens"""
    gen = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(bank.dim, bank.dim, generator=gen, dtype=torch.float64))
    q = q * torch.sign(torch.diagonal(r))  # QR alone is not uniform
    out = copy.deepcopy(bank)
    with torch.no_grad():
        out.prototypes.copy_(bank.prototypes.double() @ q)
    return out


def load(model):
    """-> backbone, {bank name: bank}, head or None, preprocessing"""
    path, extra = MODELS[model]
    obj = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if not obj.get("format"):  # plain backbone state dict
        ref = torch.load(REFERENCE, map_location="cpu", weights_only=False, mmap=True)
        vit = VisionTransformer(**ref["vit"])
        vit.load_state_dict(obj, strict=True)
        head = dino_head(extra["head"]) if "head" in extra else None
        return vit, {}, head, ref["preprocessing"]
    vit, bank, info = load_pretrained(path, chunk_size=256)
    banks = {"bank": bank}
    for name, p in extra.items():
        v2, b2, info2 = load_pretrained(p, chunk_size=256)
        sd1, sd2 = vit.state_dict(), v2.state_dict()
        assert sd1.keys() == sd2.keys() and all(torch.equal(sd1[k], sd2[k]) for k in sd1), f"{p}: other backbone"
        assert info2["preprocessing"] == info["preprocessing"]
        banks[name] = b2
    if model in ROTATED:
        banks.update({f"rotated-{seed}": rotated(bank, seed) for seed in range(ROTATIONS)})
    return vit, banks, None, info["preprocessing"]


def final_norm_tokens(vit, x):
    """final-norm tokens after the last block, (B, 1 + patches, D); as decompose.py's layer_features at block 12"""
    _, _, h, w = x.shape
    x = vit.patch_embed(x)
    x = torch.cat((vit.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
    x = x + vit.interpolate_pos_encoding(x.shape[1] - 1, h, w, x.dtype)
    for block in vit.blocks:
        x = block(x)
    return vit.norm(x)


@torch.no_grad()
def extract_part(vit, banks, head, ds, device, args, bf16=True):
    out = {"cls12": [], "mean12": [], **{name: [] for name in banks}, "head": []}
    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    for i, batch in enumerate(loader):
        if args.max_batches is not None and i >= args.max_batches:
            break
        x = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda"):
            xn = final_norm_tokens(vit, x)
        xn = xn.float()
        out["cls12"].append(xn[:, 0].half().cpu())
        out["mean12"].append(xn[:, 1:].mean(1).half().cpu())
        grid = (x.shape[-2] // vit.patch_size, x.shape[-1] // vit.patch_size)
        for name, bank in banks.items():
            out[name].append(bank(subtract_cls(xn[:, 0], xn[:, 1:]), grid).activations.float().cpu())
        if head is not None:
            out["head"].append(head(xn[:, 0]).half().cpu())
    return {k: torch.cat(v) for k, v in out.items() if v}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--sets", nargs="+", choices=list(IMAGE_SETS), default=list(DEFAULT_SETS))
    p.add_argument("--out", default=OUT)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", 8)) - 2))
    p.add_argument("--max-batches", type=int, help="smoke: batches per split")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # cpu: smoke only
    run_root = os.environ.get("PROTOSSL_RAD_RUN_ROOT", os.path.expanduser("~/protossl-rad-run"))
    stage = os.path.join(run_root, "dev", "top1-features", os.environ.get("SLURM_JOB_ID", "local"))
    os.makedirs(stage, exist_ok=True)
    datas = {name: {ls: Data(trainer_args(["--pipeline-stage", "compute-embeddings", "--output-dir", stage,
                                            "--pretrained-weights", "unused", "--data-manifest", manifest,
                                            "--labels", ls, "--dataset", dataset, root]))
                    for ls in label_sets}
             for name, (manifest, dataset, root, label_sets) in IMAGE_SETS.items() if name in args.sets}
    meta = {"commit": os.environ.get("PROTOSSL_RAD_COMMIT"), "job": os.environ.get("SLURM_JOB_ID"),
            "max_batches": args.max_batches, "exports": {}}
    done = []
    for model in args.models:
        todo = [n for n in datas if not os.path.exists(os.path.join(args.out, f"{model}--{n}.pt"))]
        if not todo:
            continue
        path, extra = MODELS[model]
        meta["exports"][model] = {k: {"path": os.path.realpath(q), "sha256": sha256(q)}
                                  for k, q in [("export", path), *extra.items()]}
        vit, banks, head, prep = load(model)
        vit.to(device).eval()
        for b in banks.values():
            b.to(device)
        if head is not None:
            head.to(device).eval()
        tf = preprocessing_transform(prep)
        for name in todo:
            by_ls = datas[name]
            first = next(iter(by_ls.values()))
            feats = {}
            for part in [p for p in PARTS if p != "test" or name not in NO_TEST]:
                ds = first.split(part, tf)
                f = extract_part(vit, banks, head, ds, device, args, bf16=model not in ROTATED)
                n = len(f["cls12"])
                f["source_ids"] = Data.source_ids(ds)[:n]
                f["image_keys"] = Data.image_keys(ds)[:n]
                for ls, data in by_ls.items():
                    f[f"labels:{ls}"] = Data.labels(data.split(part, None))[:n]
                feats[part] = f
                print(f"{model} {name} {part}: {n}", flush=True)
            feats["label_names"] = {ls: d.label_names for ls, d in by_ls.items()}
            local = os.path.join(stage, f"{model}--{name}.pt")
            torch.save(feats, local)
            done.append(local)
        del vit, banks, head
        torch.cuda.empty_cache()
    # publish: one copy per file, atomic rename
    os.makedirs(args.out, exist_ok=True)
    for local in done:
        dest = os.path.join(args.out, os.path.basename(local))
        shutil.copyfile(local, dest + ".tmp")
        os.replace(dest + ".tmp", dest)
        print("published", dest, flush=True)
    meta_path = os.path.join(args.out, f"meta-{meta['job']}.json")
    with open(meta_path + ".tmp", "w") as fh:
        json.dump(meta, fh, indent=1)
    os.replace(meta_path + ".tmp", meta_path)
    shutil.rmtree(stage)


if __name__ == "__main__":
    main()
