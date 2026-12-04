# downstream transfer of pretrained prototype banks (ProtoSSL MCR, SupProto MCR) to CXR datasets never seen in
# pretraining, as stages of ProtoSSL's pipeline (learn-prototype-assignments, compute-embeddings, the linear probe; the
# projection is supproto's)
from ._assign import (
    Assignment,
    assign_prototypes,
    assigned_supproto,
    association_matrix,
    solve_assignment,
    trimmed_mean_and_robust_std,
)
from ._embed import compute_embeddings, preprocessing_transform
from ._probe import PROBE_C, probe
