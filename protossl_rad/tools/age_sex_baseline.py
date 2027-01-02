"""The age and sex baseline of a downstream readout: how well each label of a label set is told from the patient's age
and sex alone, without the image. A model can partly read both from a chest X-ray, so a label that depends on them (most
of MIDRC's comorbidities) scores above chance without any finding. For the datasets of DEMOGRAPHICS.

One logistic regression per label on age, age^2, sex and their products, fitted on the manifest's train split and scored
on one part as protossl_rad.tools.probe_embeddings scores a bank: same images in the same order, same AUROC / AUPRC and
patient-bootstrap draws, so the two can be compared pairwise. Only the L2 strength differs: weak here (--C), since
ProtoSSL's C is for a bank's hundreds of features and would mostly shrink these. On the CPU.

    python -m protossl_rad.tools.age_sex_baseline --data-manifest <manifest> --labels <label set> \\
        --dataset <name> <its root> --output-path <dir, must not exist> [--part val]

writes report.json and probs.pt, as probe_embeddings.
"""

import argparse
import json
import os

import pandas as pd
import torch

from protossl_rad.datasets.cxr import ManifestCXRDataset, open_data_manifest
from protossl_rad.datasets.cxr._chexchonet_dataset import read_chexchonet_images
from protossl_rad.datasets.cxr._midrc_dataset import read_midrc_images
from protossl_rad.datasets.cxr._nysbu_dataset import read_nysbu_images
from protossl_rad.downstream import probe

# dataset -> full path to its root -> a row per image with image_id, age (years) and sex, as its recipe splits on
DEMOGRAPHICS = {
    "chexchonet": read_chexchonet_images,
    "midrc-sccm-virus": read_midrc_images,
    "covid-19-ny-sbu": read_nysbu_images,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-manifest", required=True, help="full path to a downstream data manifest")
    parser.add_argument("--labels", required=True, help="one of its label sets")
    parser.add_argument(
        "--dataset", nargs=2, required=True, metavar=("NAME", "PATH"), help="name, full path to its root"
    )
    parser.add_argument("--output-path", required=True, help="directory, must not exist")
    parser.add_argument("--part", choices=("test", "val"), default="test", help="the part scored")
    parser.add_argument("--random-seed", type=int, default=0, help="the bootstrap's")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--C", type=float, default=1.0, help="inverse L2 strength, as sklearn's LogisticRegression")
    args = parser.parse_args(argv)
    if args.dataset[0] not in DEMOGRAPHICS:
        parser.error(f"no age and sex for {args.dataset[0]}, expected one of {sorted(DEMOGRAPHICS)}")
    return args


def age_sex_features(age: pd.Series, sex: pd.Series) -> torch.Tensor:
    """(N, 5): age and age^2 (in decades from 60), male (1, female 0, other halfway), and male times each"""
    if age.isna().any():
        raise ValueError(f"{int(age.isna().sum())} images have no age")
    sex = sex.astype("string").str.upper().str[:1]
    male = {"M": 1.0, "F": 0.0, "O": 0.5}
    if not sex.isin(list(male)).all():
        unexpected = sorted(sex[~sex.isin(list(male))].dropna().unique())
        raise ValueError(f"expected male, female or other, got {unexpected} or none")
    a = torch.tensor(((age - 60) / 10).to_numpy(dtype="float32"))
    m = torch.tensor(sex.map(male).to_numpy(dtype="float32"))
    return torch.stack([a, a**2, m, m * a, m * a**2], dim=1)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if os.path.exists(args.output_path):
        raise FileExistsError(args.output_path)
    name, path = args.dataset
    manifest = open_data_manifest(args.data_manifest)
    parts = ("train", args.part)
    data = {
        p: ManifestCXRDataset(
            manifest=manifest, name=name, dataset_path=path, split=p, label_set=args.labels, use_cache=False
        )
        for p in parts
    }
    people = DEMOGRAPHICS[name](path).set_index("image_id")
    rows = {p: people.loc[ds._df["image_id"]] for p, ds in data.items()}
    report, logits = probe(
        {p: age_sex_features(r["age"], r["sex"]) for p, r in rows.items()},
        {p: ds.labels for p, ds in data.items()},
        {p: ds.source_ids for p, ds in data.items()},
        data["train"].label_names,
        part=args.part,
        c=args.C,
        n_boot=args.n_boot,
        seed=args.random_seed,
    )
    report = {
        "features": "age, age^2, male, male x age, male x age^2",
        "data_manifest": os.path.abspath(args.data_manifest),
        "data_manifest_sha256": manifest.sha256,
        "label_set": args.labels,
        "label_names": data["train"].label_names,
        "part": args.part,
        "n_images": {p: len(ds.labels) for p, ds in data.items()},
        "commit": os.environ.get("PROTOSSL_RAD_COMMIT"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        **report,
    }
    x, ds = logits[args.part], data[args.part]
    probs = {
        "probs": torch.sigmoid(x),
        "logits": x,
        "labels": ds.labels,
        "image_keys": [f"{name}/{i}" for i in ds._df["image_id"]],
        "source_ids": ds.source_ids,
    }
    # a directory that exists is complete
    tmp = f"{args.output_path.rstrip('/')}.tmp-{os.environ.get('SLURM_JOB_ID', os.getpid())}"
    os.makedirs(tmp)
    with open(os.path.join(tmp, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    torch.save({args.part: probs}, os.path.join(tmp, "probs.pt"))
    os.rename(tmp, args.output_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
