from torchvision import transforms

from ..defines import RAD_DINO_MEAN, RAD_DINO_STD

# ProtoSSL MCR's global crop size and scale range (dinov2-protossl vitb14_cxr.yaml crops.global_crops_*)
IMAGE_SIZE = 518
GLOBAL_CROPS_SCALE = (0.5, 1.0)
# ProtoSSL MCR blurs its first global crop with probability 0.5 and its second with 0.9: DINOv2's GaussianBlur(p)
# applies the blur with probability 1 - p, and RAD-DINO's CXRAugmentationDINO passes p=0.5 and p=0.1. a SupProto view
# is one global crop, so it takes their mean
BLUR_P = 0.7


def normalize() -> transforms.Compose:
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(RAD_DINO_MEAN, RAD_DINO_STD)])


def train_transform(
    image_size: int = IMAGE_SIZE, scale: tuple[float, float] = GLOBAL_CROPS_SCALE
) -> transforms.Compose:
    """
    one ProtoSSL MCR global crop (RAD-DINO's CXRAugmentationDINO, global crops only) of an RGB-replicated CXR:
    random resized crop + flip, color jitter, blur, RAD-DINO normalization
    """
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=scale, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(p=0.5),
            # saturation, hue and grayscale are no-ops on grayscale images, kept to match ProtoSSL MCR
            transforms.RandomApply(
                [transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)],
                p=0.8,
            ),
            transforms.RandomGrayscale(p=0.2),
            # DINOv2's GaussianBlur kernel and sigma range
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=9, sigma=(0.1, 2.0))], p=BLUR_P),
            normalize(),
        ]
    )


def eval_transform(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    # the export's preprocessing as linear_probe applies it: short edge to image_size, center crop
    return transforms.Compose([transforms.Resize(image_size), transforms.CenterCrop(image_size), normalize()])
