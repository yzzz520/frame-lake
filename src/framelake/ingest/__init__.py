"""Content-addressed ingest: hashing, media probing, incremental directory scan."""

from framelake.ingest.hashing import hash_bytes, hash_file, hamming_distance
from framelake.ingest.media import (
    MediaInfo,
    load_image_gray,
    load_image_rgb,
    probe_image,
    probe_media,
    probe_video,
)
from framelake.ingest.scanner import ScannedFile, ScanResult, scan_directory

__all__ = [
    "hash_bytes",
    "hash_file",
    "hamming_distance",
    "MediaInfo",
    "probe_image",
    "probe_video",
    "probe_media",
    "load_image_rgb",
    "load_image_gray",
    "ScannedFile",
    "ScanResult",
    "scan_directory",
]
