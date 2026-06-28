"""Pytest configuration and shared fixtures."""

from __future__ import annotations

import pytest

from discopy_workflow.schema import (
    Workflow,
    diamond_workflow,
    linear_workflow,
)
from discopy_workflow.tasks import OpRegistry, default_registry


@pytest.fixture
def ops() -> OpRegistry:
    return default_registry


@pytest.fixture
def small_linear() -> Workflow:
    return linear_workflow(5)


@pytest.fixture
def medium_linear() -> Workflow:
    return linear_workflow(20)


@pytest.fixture
def small_diamond() -> Workflow:
    return diamond_workflow(depth=2)
