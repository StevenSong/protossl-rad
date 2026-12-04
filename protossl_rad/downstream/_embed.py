# the compute-embeddings stage of ProtoSSL's pipeline: a bank's image-level activations, the features of the linear
# probe (protossl_rad.tools.probe_embeddings)

from collections.abc import Iterable

import torch
from torchvision import transforms

from ..models import VisionTransformer
from ..prototypes import PrototypeBank, subtract_cls


def preprocessing_transform(preprocessing: dict) -> transforms.Compose:
    # an export's preprocessing as linear_probe applies it: short edge to the training crop size, center crop
    size = preprocessing["image_size"]
    return transforms.Compose(
        [
            transforms.Resize(size),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(preprocessing["mean"], preprocessing["std"]),
        ]
    )


@torch.no_grad()
def compute_embeddings(
    backbone: VisionTransformer,
    bank: PrototypeBank,
    batches: Iterable[dict],
    device: torch.device,
    autocast_dtype: torch.dtype | None = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """
    over batches of {"image", "label", "source_id"}: "embeddings" (N, P) float32 image-level activations (the
    backbone under autocast, the tokens matched in float32, as linear_probe and the projection), "labels" (N, C),
    "source_ids" (N,)
    """
    rows = {"embeddings": [], "labels": [], "source_ids": []}
    for batch in batches:
        images = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=autocast_dtype or torch.float32, enabled=autocast_dtype is not None):
            out = backbone.forward_features(images)
        tokens = subtract_cls(out["x_norm_clstoken"].float(), out["x_norm_patchtokens"].float())
        grid = (images.shape[-2] // backbone.patch_size, images.shape[-1] // backbone.patch_size)
        rows["embeddings"].append(bank(tokens, grid).activations.float().cpu())
        rows["labels"].append(batch["label"].cpu())
        rows["source_ids"].append(batch["source_id"].cpu())
    return {k: torch.cat(v) for k, v in rows.items()}
