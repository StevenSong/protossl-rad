import torch
from torch import nn

from ..models import VisionTransformer
from ..prototypes import GreedyMatch, PrototypeBank, subtract_cls

STAGES = ("warm", "joint", "last")


class SupProto(nn.Module):
    """
    ProtoViT supervised on binary multi-label targets (SupProto): ViT -> CLS-subtracted final-norm patch tokens ->
    class-specific prototype bank (the same PrototypeBank as ProtoSSL pretraining) -> last layer with 2 logits
    (negative, positive) per label. label l owns the contiguous block of prototypes
    [l * n_prototypes_per_label, (l + 1) * n_prototypes_per_label)
    """

    def __init__(
        self,
        *,  # enforce kwargs
        backbone: VisionTransformer,
        n_labels: int,
        n_prototypes_per_label: int,
        n_subprototypes: int = 4,
        radius: int = 1,
        chunk_size: int | None = None,
        incorrect_strength: float = -0.5,
    ):
        super().__init__()
        self.backbone = backbone
        self.n_labels = n_labels
        self.n_prototypes_per_label = n_prototypes_per_label
        n_prototypes = n_labels * n_prototypes_per_label
        self.bank = PrototypeBank(
            n_prototypes=n_prototypes,
            n_subprototypes=n_subprototypes,
            dim=backbone.embed_dim,
            radius=radius,
            chunk_size=chunk_size,
        )
        # rows 2l and 2l + 1 are label l's negative and positive logits. no bias, as ProtoViT
        self.last_layer = nn.Linear(n_prototypes, 2 * n_labels, bias=False)
        self.register_buffer(
            "prototype_labels", torch.arange(n_labels).repeat_interleave(n_prototypes_per_label), persistent=False
        )
        self.reset_last_layer(incorrect_strength)

    def class_identity(self) -> torch.Tensor:
        # (L, P) bool, whether prototype p belongs to label l
        labels = torch.arange(self.n_labels, device=self.prototype_labels.device)
        return labels[:, None] == self.prototype_labels[None]

    @torch.no_grad()
    def reset_last_layer(self, incorrect_strength: float = -0.5) -> None:
        # ProtoViT's class connections on each label's positive logit: 1 from its own prototypes, incorrect_strength
        # from every other prototype. the negative logit starts at 0, so the label's log-odds start as ProtoViT's
        # class logit
        identity = self.class_identity().float()
        weight = torch.zeros_like(self.last_layer.weight)
        weight[1::2] = identity + incorrect_strength * (1 - identity)
        self.last_layer.weight.copy_(weight)

    def wrong_class_mask(self) -> torch.Tensor:
        # (2L, P) last-layer entries connecting a label's logits to other labels' prototypes, what ProtoViT's L1 covers
        return (~self.class_identity()).repeat_interleave(2, dim=0)

    def grid_size(self, images: torch.Tensor) -> tuple[int, int]:
        patch = self.backbone.patch_size
        return images.shape[-2] // patch, images.shape[-1] // patch

    def tokens(self, images: torch.Tensor) -> torch.Tensor:
        # (B, C, H, W) -> (B, N, D) the CLS-subtracted patch tokens the bank matches (unnormalized, as the projection copies them)
        out = self.backbone.forward_features(images)
        return subtract_cls(out["x_norm_clstoken"], out["x_norm_patchtokens"])

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, GreedyMatch]:
        """
        (B, C, H, W) -> logits (B, L, 2) as (negative, positive) per label, and the image-level greedy match
        """
        match = self.bank(self.tokens(images), self.grid_size(images))
        logits = self.last_layer(match.activations)
        return logits.view(logits.shape[0], self.n_labels, 2), match

    def set_stage(self, stage: str) -> None:
        """
        ProtoViT's training stages: "warm" and "joint" train backbone and prototypes with the last layer fixed at its
        class connections (ProtoViT keeps it out of those optimizers), "last" trains only the last layer
        """
        if stage not in STAGES:
            raise ValueError(f"unknown stage {stage}, expected one of {STAGES}")
        train_features = stage in ("warm", "joint")
        self.backbone.requires_grad_(train_features)
        self.bank.requires_grad_(train_features)
        self.last_layer.requires_grad_(not train_features)
