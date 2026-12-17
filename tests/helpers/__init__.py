"""Test-only helpers: synthetic scenes, mock detectors and the frame sources
that plug them into the product through its plugin seams.

Nothing in this package ships with ``nanovision``; ``tests/conftest.py`` imports
:mod:`helpers.registration` once per session so every test can create
``synthetic``/``file`` cameras and use ``model: "mock"``.
"""
