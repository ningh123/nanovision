# Reference sources

Third-party reference code kept OUT of the product source tree, for reuse by
`src/nanovision/reid/embedder.py` (ReID subsystem).

- `osnet_torchreid_reference.py` — OSNet architecture from
  [KaiyangZhou/deep-person-reid](https://github.com/KaiyangZhou/deep-person-reid)
  (`torchreid/models/osnet.py`, MIT license — see `LICENSE.torchreid`).
  The in-repo implementation is adapted from this file with attribution.
  Pretrained weights (`osnet_x0_25.pth`) are hosted on Google Drive
  (unreachable from some networks): the product ships the architecture and
  loads weights from `data/models/osnet_x0_25.pth` when present; the
  downloader (`python -m nanovision.reid.download`) tries the public URL and
  fails gracefully. Without weights the default embedder is the dependency-free
  `ColorHistEmbedder`.
- `osnet_model_reference.py` — boxmot variant, kept ONLY as an API-shape
  comparison. **AGPL-3.0 — never copy into the product.**
