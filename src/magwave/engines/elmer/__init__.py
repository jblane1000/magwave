"""Tier 2 Elmer 3D subprocess adapter package."""

from __future__ import annotations

from . import engine as _engine
from . import runtime as _runtime

DEFAULT_IMAGE = _runtime.DEFAULT_IMAGE
ElmerEngine = _engine.ElmerEngine
ElmerUnavailableError = _runtime.ElmerUnavailableError
ensure_docker_image = _runtime.ensure_docker_image

__all__ = [
    "DEFAULT_IMAGE",
    "ElmerEngine",
    "ElmerUnavailableError",
    "ensure_docker_image",
]
