# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Prometheus metrics fixtures; counters are process-global, so each test gets its own model name."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from prometheus_client import REGISTRY

from vllm_omni.metrics import OmniPrometheusMetrics
from vllm_omni.metrics import definitions as defs


@pytest.fixture
def prom_metrics(request: pytest.FixtureRequest) -> OmniPrometheusMetrics:
    """Omni metrics named after the test, so its counts never mix with another test's."""
    return OmniPrometheusMetrics(model_name=request.node.nodeid)


@pytest.fixture
def watermark_count(request: pytest.FixtureRequest) -> Callable[[str], float | None]:
    """Read this test's audio vllm_omni:watermark_requests count for a status."""

    def count(status: str) -> float | None:
        labels = {"model_name": request.node.nodeid, "modality": "audio", "status": status}
        return REGISTRY.get_sample_value(defs.WATERMARK_REQUESTS + "_total", labels)

    return count
