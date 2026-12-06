# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from vllm_omni.watermarking.metrics import count_finished_requests_watermark_status

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_finished_requests_counted_once_by_watermark_status(prom_metrics, watermark_count) -> None:
    """Ensure each finished request is counted once by status, and released requests not at all."""
    count_finished_requests_watermark_status(
        prom_metrics,
        modalities=("audio",),
        request_watermarking={"opted-out": False, "failed": True, "ok": True},
        finished_request_ids=["opted-out", "failed", "ok", "released"],
        failed_request_ids={"failed"},
    )

    for status in ("not_watermarked", "skipped", "watermarked"):
        assert watermark_count(status) == 1
