from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

# ProtoSSL's (the ECG line of work) data preparation for datasets without author splits, see its
# data-preprocessing/README.md and create-zzu-subsets.ipynb (github.com/StevenSong/ProtoSSL):
# - splits: patient-level multilabel stratification (`stratify_groups`, its PTB-XL stratifier) on binned age, sex and
#   the labels, patient-level variables = max over the patient's records (a patient can be in several age bins)
# - nested training subsets (`nested_train_subsets`): one random positive record per label is held out and added to
#   every subset, the rest subsampled stratified by age bin x sex, each subset from the previous (larger) one
AGE_BINS = [0, 20, 40, 60, 80, 300]  # ProtoSSL's 20-year bins, right edge 300 (ages are censored, e.g. "85 or more")
SUBSET_SEED = 42


def age_bin(age: pd.Series) -> pd.Series:
    # ProtoSSL's pd.cut codes: (0, 20], (20, 40], ... -> 0, 1, ...; age 0 (and missing) -> -1, a bin of its own
    return pd.Series(pd.cut(age, bins=AGE_BINS).cat.codes, index=age.index)


def demographic_classes(age: pd.Series, sex: pd.Series) -> pd.DataFrame:
    # ProtoSSL's stratification classes besides the labels: 20-year age bins (`age_bin`) and sex, one-hot
    return pd.concat([pd.get_dummies(age_bin(age), prefix="age"), pd.get_dummies(sex, prefix="sex")], axis=1)


def stratified_group_splits(
    classes: pd.DataFrame,
    groups: pd.Series,
    fractions: Mapping[str, float],
    *,  # enforce kwargs
    seed: int,
) -> pd.Series:
    """
    ProtoSSL's split of groups (patients) by `stratify_groups`, a group's classes = the max over its rows (images). a
    group with no class gets a class of its own, as ProtoSSL's no-label class
    :param classes: (rows, classes) bool, e.g. the label positives then `demographic_classes`; column order breaks
        ties between equally rare classes
    :param groups: (rows,) the group of each row, same index
    :returns: group -> split, for every group, sorted by group
    """
    membership = classes.groupby(groups).max().sort_index()
    none = ~membership.any(axis=1)
    if none.any():
        membership = membership.assign(no_class=none)
    sizes = groups.value_counts().loc[membership.index]
    splits = stratify_groups(membership.to_numpy(), sizes.to_numpy(), fractions, seed=seed)
    return pd.Series(splits, index=membership.index)


def stratify_groups(
    membership: np.ndarray,
    sizes: np.ndarray,
    fractions: Mapping[str, float],
    *,  # enforce kwargs
    seed: int = 0,
) -> np.ndarray:
    """
    ProtoSSL's PTB-XL stratifier (Sechidis et al. 2011, from Strodthoff et al. 2020's PTB-XL code), groups (patients)
    never split: each class is split close to `fractions` in groups, and the records (images) overall.
    classes are taken rarest first (fewest groups not yet placed); its groups, last first, each go to the split still
    missing the most groups of that class, ties to the split missing the most records, then a seeded random one
    :param membership: (G, K) bool, the group has the class (a label, an age bin, a sex); every group has >= 1 class
    :param sizes: (G,) records per group
    :param fractions: split name -> fraction, summing to 1
    :return: (G,) split names
    """
    names = list(fractions)
    frac = np.array([fractions[n] for n in names], dtype=float)
    if not np.isclose(frac.sum(), 1) or (frac <= 0).any():
        raise ValueError(f"fractions must be positive and sum to 1, got {dict(fractions)}")
    membership = np.asarray(membership, dtype=bool)
    sizes = np.asarray(sizes, dtype=float)
    if not membership.any(axis=1).all():
        raise ValueError("every group needs a class (ProtoSSL adds a no-label class)")
    rng = np.random.RandomState(seed)
    class_need = frac[:, None] * membership.sum(axis=0)[None]  # (S, K) groups each split still misses
    record_need = frac * sizes.sum()  # (S,) records each split still misses
    split = np.full(len(sizes), -1)
    remaining = membership.copy()
    while remaining.any():
        counts = remaining.sum(axis=0)
        k = np.where(counts > 0, counts, np.iinfo(counts.dtype).max).argmin()
        for g in np.flatnonzero(remaining[:, k])[::-1]:
            best = np.flatnonzero(class_need[:, k] == class_need[:, k].max())
            if len(best) > 1:
                best = best[record_need[best] == record_need[best].max()]
            s = best[0] if len(best) == 1 else rng.choice(best)
            split[g] = s
            class_need[s] -= membership[g]
            record_need[s] -= sizes[g]
            remaining[g] = False
    return np.array(names)[split]


def pool_rare_strata(strata: pd.Series) -> pd.Series:
    # a stratified split needs >= 2 rows per stratum: the rows of a stratum with fewer join the largest stratum (e.g.
    # PadChest's 2 training images of sex "O", ChestX-ray14's 1 of age 0 and sex M). no stratum that rare: unchanged
    counts = strata.value_counts()
    rare = counts.index[counts < 2]
    if rare.empty:
        return strata
    return strata.where(~strata.isin(rare), counts.index[0])


def nested_train_subsets(
    labels: pd.DataFrame,
    strata: pd.Series,
    sizes: Sequence[int],
    *,  # enforce kwargs
    seed: int = SUBSET_SEED,
) -> dict[int, pd.Index]:
    """
    ProtoSSL's nested training subsets, its notebooks' code: one random positive row per label is held out (the same
    row can serve several labels) and added to every subset, so each subset has every label; the other rows are
    subsampled stratified by `strata` (sklearn's train_test_split), each subset from the next larger one, a stratum
    with < 2 rows left pooled into the largest (`pool_rare_strata`)
    :param labels: (N, C) the training rows' labels (1 = positive), indexed by row id, in a fixed order
    :param strata: (N,) stratum per row (ProtoSSL: age bin x sex), same index
    :param sizes: subset sizes in rows, held-out rows included
    :return: size -> the subset's row ids, in `labels`' order
    """
    from sklearn.model_selection import train_test_split

    rng = np.random.default_rng(seed)
    held_out = set()
    for label in labels.columns:
        positives = labels.index[(labels[label] == 1).to_numpy()]
        if positives.empty:
            raise ValueError(f"no training positives for {label}")
        held_out.add(rng.choice(positives, 1).item())
    held = labels.index.isin(list(held_out))
    current = labels.index[~held]
    out = {}
    for size in sorted(sizes, reverse=True):
        if not len(held_out) < size < len(current) + len(held_out):
            raise ValueError(f"subset size {size} must be within ({len(held_out)}, {len(current) + len(held_out)})")
        stratify = pool_rare_strata(strata.loc[current]).to_numpy(dtype=object)
        # positions, as sklearn can't index the strings pandas keeps in pyarrow where that is installed
        _, chosen = train_test_split(
            np.arange(len(current)), test_size=size - len(held_out), stratify=stratify, random_state=seed
        )
        current = current[chosen]
        out[size] = labels.index[held | labels.index.isin(current)]
    return out


def train_subset_column(positives: pd.DataFrame, strata: pd.Series, sizes: Sequence[int]) -> pd.Series:
    """
    a data manifest's train_subset column from `nested_train_subsets` over the training images, in image id order
    :param positives: (N, C) the training images' labels (True / 1 = positive), indexed by image id
    :param strata: (N,) stratum per training image, same index
    :param sizes: subset sizes in images
    :return: (N,) Int64, the smallest subset each training image is in (missing: in none), same index
    """
    order = positives.index.sort_values()
    subsets = nested_train_subsets(positives.astype(int).loc[order], strata.loc[order], sizes)
    smallest = pd.Series(pd.NA, index=positives.index, dtype="Int64")
    for size in sorted(subsets):
        smallest[smallest.index.isin(subsets[size]) & smallest.isna().to_numpy()] = size
    # the subsets must nest for "train_subset <= N" to select subset N
    for size, ids in subsets.items():
        if set(smallest.index[(smallest <= size).fillna(False).to_numpy()]) != set(ids):
            raise ValueError(f"the training subsets don't nest at {size}")
    return smallest


def demographic_train_subsets(images: pd.DataFrame, positives: pd.DataFrame, sizes: Sequence[int]) -> np.ndarray:
    """
    ProtoSSL's nested training subsets stratified by age bin x sex (`train_subset_column`)
    :param images: one row per image: image_id, split, age, sex
    :param positives: (N, C) the images' labels (True = positive), same index
    :param sizes: subset sizes in images
    :return: the train_subset column, one value per row of `images`, missing outside the subsets
    """
    train = images["split"] == "train"
    ids = images.loc[train, "image_id"]
    strata = age_bin(images.loc[train, "age"]).astype(str) + "_" + images.loc[train, "sex"]
    column = train_subset_column(positives[train].set_axis(ids), strata.set_axis(ids), sizes)
    return column.reindex(images["image_id"]).to_numpy()
