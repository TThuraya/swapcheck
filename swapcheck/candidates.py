"""The fixed candidate list. Two families, each judged against its own reference."""

REFERENCES = {"b5": "b5_ref", "b2": "b2_ref"}

CANDIDATES = [
    # family B5: reference + architecture downsizing + compression recipes
    {"name": "b5_ref", "arch": "b5", "family": "b5", "kind": "reference", "recipe": {}},
    {"name": "b5_sham", "arch": "b5", "family": "b5", "kind": "sham", "recipe": {"jpeg_q": 95}},
    {"name": "b0", "arch": "b0", "family": "b5", "kind": "architecture", "recipe": {}},
    {"name": "b1", "arch": "b1", "family": "b5", "kind": "architecture", "recipe": {}},
    {"name": "b2", "arch": "b2", "family": "b5", "kind": "architecture", "recipe": {}},
    {"name": "b3", "arch": "b3", "family": "b5", "kind": "architecture", "recipe": {}},
    {"name": "b4", "arch": "b4", "family": "b5", "kind": "architecture", "recipe": {}},
    {"name": "b5_fp16", "arch": "b5", "family": "b5", "kind": "precision", "recipe": {"fp16": True}},
    {"name": "b5_w8", "arch": "b5", "family": "b5", "kind": "quantisation", "recipe": {"w_bits": 8}},
    {"name": "b5_w8a8", "arch": "b5", "family": "b5", "kind": "quantisation", "recipe": {"w_bits": 8, "a_bits": 8}},
    {"name": "b5_w4g128", "arch": "b5", "family": "b5", "kind": "quantisation", "recipe": {"w_bits": 4, "w_group": 128}},
    {"name": "b5_w4g32", "arch": "b5", "family": "b5", "kind": "quantisation", "recipe": {"w_bits": 4, "w_group": 32}},
    {"name": "b5_p20", "arch": "b5", "family": "b5", "kind": "pruning", "recipe": {"sparsity": 0.20}},
    {"name": "b5_p30", "arch": "b5", "family": "b5", "kind": "pruning", "recipe": {"sparsity": 0.30}},
    {"name": "b5_p50", "arch": "b5", "family": "b5", "kind": "pruning", "recipe": {"sparsity": 0.50}},
    {"name": "b5_r512", "arch": "b5", "family": "b5", "kind": "resolution", "recipe": {"input_size": 512}},
    {"name": "b5_r384", "arch": "b5", "family": "b5", "kind": "resolution", "recipe": {"input_size": 384}},
    # family B2: a mid-size reference and its compressions
    {"name": "b2_ref", "arch": "b2", "family": "b2", "kind": "reference", "recipe": {}},
    {"name": "b2_sham", "arch": "b2", "family": "b2", "kind": "sham", "recipe": {"jpeg_q": 95}},
    {"name": "b2_fp16", "arch": "b2", "family": "b2", "kind": "precision", "recipe": {"fp16": True}},
    {"name": "b2_w8a8", "arch": "b2", "family": "b2", "kind": "quantisation", "recipe": {"w_bits": 8, "a_bits": 8}},
    {"name": "b2_w4g128", "arch": "b2", "family": "b2", "kind": "quantisation", "recipe": {"w_bits": 4, "w_group": 128}},
    {"name": "b2_p30", "arch": "b2", "family": "b2", "kind": "pruning", "recipe": {"sparsity": 0.30}},
    {"name": "b2_r384", "arch": "b2", "family": "b2", "kind": "resolution", "recipe": {"input_size": 384}},
]

BY_NAME = {c["name"]: c for c in CANDIDATES}
