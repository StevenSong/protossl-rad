# SupProto: ProtoViT supervised on binary multi-label targets, the label-supervised counterpart of ProtoSSL pretraining
from ._losses import LossWeights, cluster_separation, multilabel_cross_entropy, orthogonality, supproto_losses
from ._model import STAGES, SupProto
from ._optim import PROTOVIT_LRS, param_groups
from ._push import PushCandidates, WithIndex, push_prototypes
from ._train import TrainConfig, label_pos_weight, push, train
from ._transforms import eval_transform, train_transform
