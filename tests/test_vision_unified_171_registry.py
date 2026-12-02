# SPDX-License-Identifier: Apache-2.0
"""Issue #171 — the media-row uid registry the text drafter reads (#181,
``text_mtp._bypass_reason`` "media_row") is emptied when a media row
finishes, so a text row left running alone is not bypassed afterwards.
The abort path is pinned in test_vision_unified_181_chunked.py."""

from tests.test_vision_unified_181_chunked import _media, _req, _sched, _tiny_outer
from tests.test_vision_unified_181_scheduler import batch_patch  # noqa: F401
from vllm_mlx import vision_unified as vu


def test_171_media_row_finish_clears_the_registry(
    monkeypatch, batch_patch  # noqa: F811
):
    model = _tiny_outer()
    vu.install_mrope(model, [3, 3, 2])
    s, _ = _sched(monkeypatch, model)
    vu._MEDIA_UIDS.clear()
    media = _media(prefix=8)
    s.add_request(_req("m", list(media.input_ids), media, n=4))
    s.add_request(_req("t", [5, 6, 7, 8], n=40))
    media_uid = None
    for _ in range(300):
        s.step()
        if vu._MEDIA_UIDS:
            media_uid = next(iter(vu._MEDIA_UIDS))
        if media_uid is not None and "m" not in s.running:
            break
    assert media_uid is not None, "the media row never joined the batch"
    assert "m" not in s.running and "t" in s.running  # text row alone
    assert vu._MEDIA_UIDS == set()
    text_uid = s.request_id_to_uid["t"]
    assert not vu.batch_has_media_row(type("B", (), {"uids": [text_uid]})())
