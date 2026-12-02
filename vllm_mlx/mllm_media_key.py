# SPDX-License-Identifier: Apache-2.0
"""(#142) Content-keyed prefix-cache keys for image requests (vision phase B).

The batched MLLM prefix cache (``MemoryAwarePrefixCache``) is keyed on token
ids. An image enters the prompt as placeholder tokens that say nothing about
its pixels, so #56 (phase A) kept every media request out of the cache: two
different images behind an identical prompt would have served each other's
KV. This module makes the key carry the content instead. Every image
placeholder token is replaced, IN THE KEY ONLY, by a negative value derived
from the SHA-256 of that image's bytes:

* same images + same prompt  -> identical key (follow-up turns and re-asks hit);
* a different image          -> the keys part at that image's first placeholder,
                                so the text before it is still shared;
* negative values never collide with real token ids (vocab ids are >= 0), so
  text-only keys - unchanged - can never match an image span.

Per-image fingerprints need the k-th contiguous placeholder run to be the k-th
image (Qwen, GLM, gemma). Layouts that split an image into several runs
(Pixtral/mistral3 rows separated by ``[IMG_BREAK]``) fall back to one
order-sensitive digest of all images on every placeholder: still content-keyed,
it just gives up reuse when a later turn adds an image.

Images are hashed over their full bytes (files) or the full string (data URLs,
base64). An ``http(s)`` URL string is not a content key (the same URL can
serve new content), so :func:`image_digest` returns ``None`` for it; (#195)
the engines download it for processing anyway, and
:func:`fetched_image_digest` digests the bytes they fetched, so URL images
key like local files.

(#195) This module is the one home of the digest, the fingerprint and the
placeholder-run scan: ``vision_unified.media_cache_key`` (#181) and the
in-memory pixel / MLLM caches' 16-hex image hash build on it.
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

_URL_PREFIXES = ("http://", "https://")


def is_remote_url(image: object) -> bool:
    return isinstance(image, str) and image.startswith(_URL_PREFIXES)


def image_digest(image: object) -> Optional[bytes]:
    """Full SHA-256 of an image's content, or ``None`` when it has none we
    can trust (remote URLs, unreadable inputs)."""
    if isinstance(image, (bytes, bytearray)):
        return hashlib.sha256(bytes(image)).digest()
    if not isinstance(image, str):
        return None
    if image.startswith(_URL_PREFIXES):
        return None
    return _content_digest(image)


def _content_digest(image: str) -> Optional[bytes]:
    """SHA-256 of a local file's bytes, else of the string itself; ``None``
    when a file exists but cannot be read."""
    try:
        # (#154) A short inline base64 image is no path: past the filename
        # limit is_file() raises ENAMETOOLONG, which is not a read failure.
        is_file = len(image) < 4096 and Path(image).is_file()
    except (OSError, ValueError):
        is_file = False
    if not is_file:
        return hashlib.sha256(image.encode()).digest()
    try:
        h = hashlib.sha256()
        with open(image, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.digest()
    except OSError:
        return None


def fetched_image_digest(image: object, local_path: Optional[str]) -> Optional[bytes]:
    """(#195) The digest of ``image`` as the engine processed it.

    ``local_path`` is what ``process_image_input`` returned for it. A remote
    URL keys on the bytes downloaded to ``local_path`` (the bytes the
    processor reads), never on the URL string; ``None`` when there is no
    such file. Any other input keeps :func:`image_digest` unchanged, so
    persisted keys of data-URL images do not move."""
    if is_remote_url(image):
        if not local_path or not isinstance(local_path, str):
            return None
        try:
            if not Path(local_path).is_file():
                return None
        except (OSError, ValueError):
            return None
        return _content_digest(local_path)
    return image_digest(image)


def short_image_hash(image: object) -> str:
    """(#195) The 16-hex per-image hash of the in-memory pixel cache
    (``vision_embedding_cache``) and ``mllm_cache``: the same digest, read
    as a file when it is one, else the string (URLs included)."""
    text = image if isinstance(image, str) else str(image)
    digest = _content_digest(text)
    if digest is None:  # unreadable file: hash its name, as before
        digest = hashlib.sha256(text.encode()).digest()
    return digest.hex()[:16]


def fingerprint(digest: bytes, length: int) -> List[int]:
    """``length`` negative int32 values spread over the whole digest, so two
    runs differing anywhere in the digest differ at their first token."""
    words = struct.unpack(">8I", digest)
    return [
        -(1 + ((words[j % 8] ^ (j * 0x9E3779B1)) & 0x7FFFFFFE)) for j in range(length)
    ]


def placeholder_runs(ids: Sequence[int], placeholders: frozenset) -> List[tuple]:
    """``(start, end)`` of every contiguous run of placeholder tokens."""
    out, start = [], None
    for i, tok in enumerate(ids):
        if tok in placeholders:
            if start is None:
                start = i
        elif start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(ids)))
    return out


def media_prefix_key(
    ids: Sequence[int],
    placeholder_ids: Iterable[int],
    images: Sequence[object],
    digests: Optional[Sequence[Optional[bytes]]] = None,
) -> Optional[List[int]]:
    """The prefix-cache key for a prompt carrying ``images``; ``None`` when it
    must not be cached (no placeholders, an image without a content digest,
    or nothing to fingerprint). ``digests`` (#195), one per image, replaces
    the per-image :func:`image_digest` (the engine's fetched-bytes digests)."""
    placeholders = frozenset(int(p) for p in placeholder_ids if p is not None)
    if not images or not placeholders:
        return None
    if digests is not None and len(digests) != len(images):
        return None
    maybe = (
        list(digests) if digests is not None else [image_digest(img) for img in images]
    )
    digests: List[bytes] = [d for d in maybe if d is not None]
    if len(digests) != len(maybe):
        return None
    runs = placeholder_runs(ids, placeholders)
    if not runs:
        return None
    key = list(ids)
    if len(runs) == len(digests):
        for (start, end), digest in zip(runs, digests):
            key[start:end] = fingerprint(digest, end - start)
    else:
        combined = hashlib.sha256(b"".join(digests)).digest()
        fp = fingerprint(combined, sum(end - start for start, end in runs))
        k = 0
        for start, end in runs:
            key[start:end] = fp[k : k + end - start]
            k += end - start
    return key
