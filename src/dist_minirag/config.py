"""Frozen experimental hyperparameters matching the Dist-MiniRAG study."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentConfig:
    # Reproducibility seeds
    sample_seed: int = 2026
    kmeans_seed: int = 42
    bootstrap_resamples: int = 2000

    # Embedding & SLM defaults
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_dim: int = 384
    slm_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    slm_max_new_tokens: int = 48

    # Retrieval & routing defaults (frozen from Stage II development split)
    top_k: int = 10
    score_mass_theta: float = 0.80
    score_mass_tau_m8: float = 0.20
    score_mass_tau_large_m: float = 0.05  # Exploratory cosine-calibrated tau for M >= 16

    # Coordinator entity weighting modes
    unbounded_entity_weight: float = 0.35
    normalized_entity_alpha: float = 0.20

    # Local graph bonuses
    default_b1: float = 0.10
    default_b2: float = 0.05
    calibrated_b1: float = 0.02
    calibrated_b2: float = 0.01
    hub_prune_percentile: float = 95.0

    # Partitioning & replication
    balance_slack_gamma: float = 1.15
    replica_digest_chars: int = 220
    replica_max_per_bridge: int = 3

    # gRPC controlled delay emulation
    grpc_delay_ms: float = 30.0
