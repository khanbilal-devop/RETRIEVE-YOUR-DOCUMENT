"""Run the ingestion layer: register every dataset file and print a short summary.

It reads the dataset and registry folders from ``default.yaml``, calls ``ingest()`` and prints how
many files were registered and rejected (with the reasons). A missing or empty dataset folder, or a
registry folder that cannot be written, prints a clear error and exits with code 1.

Run: ``python -m src.ingestion.runner`` (paths come from ``default.yaml``).
"""

from __future__ import annotations

import sys
from collections import Counter

from src.config.config import load_config, path_setting
from src.config.constants import DATASET_DIR, REGISTRY_DIR
from src.ingestion.ingest import ingest


def main() -> int:
    """The command-line entry point. Returns 0, or 1 if the dataset or registry folder is unusable."""
    config = load_config()
    dataset_dir = path_setting(config, DATASET_DIR)
    registry_dir = path_setting(config, REGISTRY_DIR)
    # A missing dataset folder or an unwritable registry folder is a clear message and exit code 1, not a crash.
    try:
        result = ingest(dataset_dir, registry_dir)
    except OSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    # A dataset folder with no files at all is almost always a wrong path, so it counts as a failure.
    if result.registered == 0 and not result.rejected:
        print(f"error: no files found under {dataset_dir}", file=sys.stderr)
        return 1

    print(f"dataset:  {dataset_dir}")
    print(f"registry: {registry_dir}")
    print(f"registered {result.registered}, rejected {len(result.rejected)}")
    kinds = Counter(r["reason"].split(" of ", 1)[0].split(":", 1)[0] for r in result.rejected)
    for kind, count in sorted(kinds.items()):
        print(f"  {kind}: {count}")
    if result.format_mismatches:
        print(f"{len(result.format_mismatches)} files sit in a folder that differs from their detected format")
    return 0


# True only when the file is started directly (python -m ...), not when another file imports it.
if __name__ == "__main__":
    raise SystemExit(main())
