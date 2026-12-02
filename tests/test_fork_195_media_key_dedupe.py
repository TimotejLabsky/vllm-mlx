# SPDX-License-Identifier: Apache-2.0
"""Fork #195: one image digest, one fingerprint, one placeholder-run scan.

The MLLM media prefix cache (#142) and ``--vision-unified`` (#181) build
their keys from the shared helpers in ``mllm_media_key``; the in-memory
pixel / MLLM caches take their 16-hex image hash from the same digest.
Persisted RAM/SSD entries are keyed on these values, so the first block pins
the values computed BEFORE the dedupe: a refactor that moves any key by one
bit fails here. ``http(s)`` image URLs now key on the bytes actually fetched.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from vllm_mlx import mllm_media_key as mk
from vllm_mlx.mllm_cache import compute_image_hash as mllm_image_hash
from vllm_mlx.mllm_cache import compute_images_hash as mllm_images_hash
from vllm_mlx.mllm_media_key import (
    fetched_image_digest,
    image_digest,
    media_prefix_key,
)
from vllm_mlx.vision_embedding_cache import compute_image_hash as pixel_image_hash
from vllm_mlx.vision_embedding_cache import compute_images_hash as pixel_images_hash
from vllm_mlx.vision_unified import media_cache_key

A, B = "data:image/png;base64,AAAA", "data:image/png;base64,BBBB"
IDS = [1, 2, 9, 9, 9, 3, 9, 9, 4]
PNG = b"\x89PNG pinned bytes"


@pytest.fixture
def png(tmp_path):
    path = tmp_path / "img.png"
    path.write_bytes(PNG)
    return str(path)


# ----------------------------------------------------- pinned pre-#195 values


def test_195_image_digest_pinned():
    assert image_digest(A).hex() == (
        "bde6da8e9d3902a86a1452ec62648cd07cb1cfbae0ec8dd5142ad881c7aa2ba0"
    )
    assert image_digest(b"raw") == hashlib.sha256(b"raw").digest()


def test_195_media_prefix_key_pinned(png):
    assert media_prefix_key(IDS, [9], [A, B]) == [
        1, 2, -1038539407, -51280665, -1450877327, 3, -1372690007, -929474089, 4,
    ]  # fmt: skip
    # one image, two runs -> the combined order-sensitive digest
    assert media_prefix_key([1, 9, 9, 5, 9, 6], [9], [A]) == [
        1, -862612305, -2056735869, 5, -85105675, 6,
    ]  # fmt: skip
    assert media_prefix_key(IDS, [9], [b"raw"]) == [
        1, 2, -715170087, -882523933, -1119332315, 3, -560605089, -148103675, 4,
    ]  # fmt: skip
    # a 10-token run wraps the 8 digest words
    assert media_prefix_key([7] + [9] * 10 + [8], [9], [png]) == [
        7, -1912885691, -1097729043, -548267195, -1324137045, -1597564381,
        -272374789, -1226028791, -1418384443, -62889011, -1353333403, 8,
    ]  # fmt: skip


def test_195_vision_unified_key_pinned(png):
    digests = [image_digest(A), image_digest(B)]
    grids = np.array([[1, 2, 4], [1, 4, 2]])
    assert media_cache_key(IDS, 9, digests, grids) == [
        1, 2, -969220513, -170380705, -718349067, 3, -602931941, -1578611097, 4,
    ]  # fmt: skip
    ids = [7] + [9] * 10 + [8]
    assert media_cache_key(ids, 9, [image_digest(png)], np.array([[1, 4, 10]])) == [
        7, -6752735, -703126725, -1587155187, -756558625, -1177656333,
        -1436724689, -184433511, -251547421, -1910293591, -942465613, 8,
    ]  # fmt: skip


def test_195_short_image_hashes_pinned(png):
    for h in (pixel_image_hash, mllm_image_hash):
        assert h(A) == "bde6da8e9d3902a8"
        assert h(png) == "720451bb5f597da2"
        assert h("https://x/y.png") == "3a814af6b264e817"
    for h in (pixel_images_hash, mllm_images_hash):
        assert h([A, B]) == "eed8d354c5505dbd"
        assert h([]) == "no_images"


def test_195_short_hash_of_unreadable_file_hashes_the_string(tmp_path):
    folder = str(tmp_path)  # a directory: not a file, hashed as its string
    want = hashlib.sha256(folder.encode()).hexdigest()[:16]
    assert pixel_image_hash(folder) == want
    assert mllm_image_hash(folder) == want


# ------------------------------------------------------------- shared helpers


def test_195_runs_and_fingerprint_are_the_shared_ones():
    import vllm_mlx.vision_unified as vu

    assert not hasattr(vu, "_fingerprint")
    assert mk.placeholder_runs([9, 9, 1, 9], frozenset({9})) == [(0, 2), (3, 4)]
    fp = mk.fingerprint(b"\x00" * 32, 9)
    assert len(fp) == 9 and all(v < 0 for v in fp)


def test_195_vision_unified_rejects_run_count_mismatch():
    digests = [image_digest(A)]
    assert media_cache_key(IDS, 9, digests, np.array([[1, 2, 4]])) is None
    assert media_cache_key(IDS, 9, [None, None], np.zeros((2, 3))) is None


# --------------------------------------------------------- http(s) image URLs


URL = "https://example.com/cat.png"


def test_195_url_without_fetch_has_no_digest():
    assert image_digest(URL) is None
    assert fetched_image_digest(URL, None) is None
    assert media_prefix_key(IDS[:5], [9], [URL]) is None


def test_195_url_digest_is_of_the_fetched_bytes(tmp_path):
    one, two = tmp_path / "a.png", tmp_path / "b.png"
    one.write_bytes(PNG)
    two.write_bytes(PNG + b"!")
    d1 = fetched_image_digest(URL, str(one))
    assert d1 == hashlib.sha256(PNG).digest()
    # the same URL serving new bytes is a new key
    assert fetched_image_digest(URL, str(two)) != d1
    # a vanished download -> no digest -> uncached, as before
    assert fetched_image_digest(URL, str(tmp_path / "gone.png")) is None


def test_195_non_url_digest_ignores_the_fetched_path(tmp_path):
    other = tmp_path / "x.png"
    other.write_bytes(b"something else")
    assert fetched_image_digest(A, str(other)) == image_digest(A)
    assert fetched_image_digest({"url": A}, str(other)) is None


def test_195_media_prefix_key_takes_precomputed_digests(tmp_path):
    path = tmp_path / "a.png"
    path.write_bytes(PNG)
    digest = fetched_image_digest(URL, str(path))
    key = media_prefix_key([1, 9, 9, 2], [9], [URL], digests=[digest])
    assert key is not None and key[1] < 0 and key[2] < 0
    # identical to the same bytes sent as a local file
    assert key == media_prefix_key([1, 9, 9, 2], [9], [str(path)])
    assert media_prefix_key([1, 9, 9, 2], [9], [URL], digests=[None]) is None


# ------------------------------------------- both engines digest what they fetch


def _fake_download(folder, payloads):
    """A ``process_image_input`` stand-in: each URL call 'downloads' the next
    payload to a fresh temp file, as ``download_image`` does."""
    calls = iter(payloads)
    count = [0]

    def process(image):
        if not image.startswith("https://"):
            raise ValueError("unsupported")
        payload = next(calls)
        if isinstance(payload, Exception):
            raise payload
        count[0] += 1
        path = folder / f"dl-{count[0]}.png"
        path.write_bytes(payload)
        return str(path)

    return process


def _mllm_generator():
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import mlx.core as mx

    from vllm_mlx.mllm_batch_generator import MLLMBatchGenerator

    gen = MLLMBatchGenerator.__new__(MLLMBatchGenerator)
    gen._media_prefix_enabled = True
    gen._media_placeholder_ids = (9,)
    gen.vision_cache = MagicMock()
    gen.vision_cache.get_pixel_cache.return_value = SimpleNamespace(
        input_ids=mx.array([[1, 9, 9, 2]]),
        pixel_values=mx.zeros((1, 3)),
        attention_mask=None,
        image_grid_thw=None,
        extra_kwargs={},
        processing_time=0.0,
    )
    gen._check_prompt_ceiling = lambda req: None
    return gen


def _mllm_request(uid, images):
    from vllm_mlx.mllm_batch_generator import MLLMBatchRequest

    return MLLMBatchRequest(uid=uid, request_id=f"r{uid}", prompt="p", images=images)


def _mllm_key(gen, uid, images):
    req = _mllm_request(uid, images)
    gen._preprocess_request(req)
    return req, gen._prefix_cache_key(req)


def test_195_mllm_path_keys_url_images_on_fetched_bytes(monkeypatch, tmp_path):
    from vllm_mlx.models import mllm

    dl = tmp_path / "dl"
    dl.mkdir()
    monkeypatch.setattr(
        mllm, "process_image_input", _fake_download(dl, [PNG, PNG, PNG + b"!"])
    )
    gen = _mllm_generator()
    req, k1 = _mllm_key(gen, 1, [URL])
    assert req.image_digests == [hashlib.sha256(PNG).digest()]
    _, k2 = _mllm_key(gen, 2, [URL])
    _, k3 = _mllm_key(gen, 3, [URL])
    assert k1 is not None and k1 == k2  # same bytes -> the follow-up hits
    assert k3 != k1  # the URL now serves other bytes -> other key
    local = tmp_path / "same.png"
    local.write_bytes(PNG)
    assert k1 == media_prefix_key([1, 9, 9, 2], [9], [str(local)])


def test_195_mllm_path_fetch_failure_raises_as_before(monkeypatch, tmp_path):
    from vllm_mlx.models import mllm

    monkeypatch.setattr(
        mllm, "process_image_input", _fake_download(tmp_path, [OSError("dns")])
    )
    req = _mllm_request(1, [URL])
    with pytest.raises(OSError, match="dns"):
        _mllm_generator()._preprocess_request(req)
    assert req.image_digests is None


def test_195_mllm_path_disabled_computes_no_digest(monkeypatch, tmp_path):
    from vllm_mlx.models import mllm

    monkeypatch.setattr(mllm, "process_image_input", _fake_download(tmp_path, [PNG]))
    gen = _mllm_generator()
    gen._media_prefix_enabled = False
    req, key = _mllm_key(gen, 1, [URL])
    assert req.image_digests is None and key is None


def test_195_mllm_data_url_key_unchanged_by_preprocess(monkeypatch, tmp_path):
    from vllm_mlx.models import mllm

    saved = tmp_path / "saved.png"
    saved.write_bytes(b"decoded bytes")
    monkeypatch.setattr(mllm, "process_image_input", lambda img: str(saved))
    req, key = _mllm_key(_mllm_generator(), 1, [A])
    assert req.image_digests == [image_digest(A)]  # the string, as before
    assert key == media_prefix_key([1, 9, 9, 2], [9], [A])


def test_195_vision_unified_keys_url_images_on_fetched_bytes(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import mlx_vlm.utils

    from vllm_mlx.models import mllm
    from vllm_mlx.vision_unified_engine import VisionUnifiedEngine

    monkeypatch.setattr(mllm, "process_image_input", _fake_download(tmp_path, [PNG]))
    monkeypatch.setattr(
        mlx_vlm.utils,
        "prepare_inputs",
        lambda *a, **k: {
            "input_ids": np.array([[1, 9, 9, 2]]),
            "image_grid_thw": np.array([[1, 2, 4]]),
            "pixel_values": np.zeros((1, 3)),
        },
    )
    eng = VisionUnifiedEngine.__new__(VisionUnifiedEngine)
    eng._vlm_model = SimpleNamespace(config=SimpleNamespace(image_token_id=9))
    eng._vlm_processor = None
    eng._tokenizer = SimpleNamespace(encode=lambda s: [1, 9, 2])
    eng._image_cap = None
    media = eng._preprocess_media("rendered", [URL])
    digest = hashlib.sha256(PNG).digest()
    assert media.image_digests == (digest,)
    assert media.cache_key is not None
    assert media.cache_key == media_cache_key(
        [1, 9, 9, 2], 9, [digest], np.array([[1, 2, 4]])
    )
