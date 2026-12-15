"""Shared settings for every layer.

``config.py`` reads ``default.yaml`` (at the repo root) and turns the paths in it into absolute
paths. ``constants.py`` holds the names of the keys in that file, so no layer writes a key as a
string. Start with ``load_config`` and ``path_setting`` in ``config.py``.
"""
