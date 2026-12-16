"""Keys used in default.yaml.

Each string must match the YAML exactly. Layers import these constants instead of
writing the key strings, so renaming a key means changing it here and in the YAML.
"""

# Section
PATHS = "paths"

# Keys under `paths`
DATASET_DIR = "dataset_dir"
REGISTRY_DIR = "registry_dir"
PARSED_DIR = "parsed_dir"
CHUNKS_DIR = "chunks_dir"
MODELS_DIR = "models_dir"
ENRICHED_CHUNKS_DIR = "enriched_chunks_dir"
VECTORS_DIR = "vectors_dir"
RETRIEVAL_DIR = "retrieval_dir"
