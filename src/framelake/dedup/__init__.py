"""Near-duplicate detection: perceptual hash + low-frequency descriptor + union-find."""

from framelake.dedup.cluster import (
    ClusterResult,
    UnionFind,
    cluster_hashes,
    cluster_items,
    run_dedup,
)
from framelake.dedup.descriptor import (
    DEFAULT_COSINE_THRESHOLD,
    DESCRIPTOR_DIM,
    cosine,
    cosine_matrix,
    descriptor_from_gray,
    descriptor_from_image,
    descriptor_from_list,
    descriptor_from_path,
    descriptor_to_list,
)
from framelake.dedup.phash import (
    HASH_SIZE,
    HIGHRF_FACTOR,
    dct2,
    dct_matrix,
    hamming,
    hamming_matrix,
    phash_from_gray,
    phash_from_image,
    phash_from_path,
)

__all__ = [
    "HASH_SIZE",
    "HIGHRF_FACTOR",
    "dct_matrix",
    "dct2",
    "phash_from_gray",
    "phash_from_image",
    "phash_from_path",
    "hamming",
    "hamming_matrix",
    "DESCRIPTOR_DIM",
    "DEFAULT_COSINE_THRESHOLD",
    "descriptor_from_gray",
    "descriptor_from_image",
    "descriptor_from_path",
    "descriptor_to_list",
    "descriptor_from_list",
    "cosine",
    "cosine_matrix",
    "UnionFind",
    "ClusterResult",
    "cluster_hashes",
    "cluster_items",
    "run_dedup",
]
