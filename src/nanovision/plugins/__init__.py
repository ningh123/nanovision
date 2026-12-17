"""Capability packs.

``loader`` parses manifests + template documents from the builtin packs and
from ``NV_PLUGIN_DIR``; ``api_packs`` exposes them and implements apply.
"""

from .loader import Pack, get_pack, load_pack, load_packs

__all__ = ["Pack", "get_pack", "load_pack", "load_packs"]
