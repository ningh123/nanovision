"""ReID subsystem: person appearance embeddings + search.

Modules:
- :mod:`nanovision.reid.embedder` — embedders (:class:`ColorHistEmbedder`,
  :class:`OsNetEmbedder`) and :func:`build_embedder` resolution.
- :mod:`nanovision.reid.store` — :class:`ReidStore` (bounded in-memory vector
  index + SQLite persistence + crop JPEG writer).
- :mod:`nanovision.reid.collector` — :class:`ReIDCollector`, a pipeline
  post-tick hook that samples person tracks into the store.
- :mod:`nanovision.reid.download` — ``python -m nanovision.reid.download``
  CLI fetching OSNet x0.25 weights (user-invoked only, never auto-run).

Heavy imports (torch) stay lazy so ``import nanovision.reid`` is cheap.
"""

from __future__ import annotations

from .embedder import (
    ColorHistEmbedder,
    OsNetEmbedder,
    PersonEmbedder,
    build_embedder,
    embed_batch,
    osnet_status,
)
from .store import ReidStore

__all__ = [
    "ColorHistEmbedder",
    "OsNetEmbedder",
    "PersonEmbedder",
    "ReidStore",
    "build_embedder",
    "embed_batch",
    "osnet_status",
]
