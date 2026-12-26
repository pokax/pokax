"""Static Dex feature lookup tables for zero-shot generalizing JAX models.

Every table has shape `(vocab_size + 1, feat_dim)` where index `0` is all-zeros
(`unknown / pad`) and indices `1..=vocab_size` align 1:1 with `obs["pokemon_ids"]`
and `obs["move_ids"]` produced by the Rust simulator and Tracker.

Because species/move/item/ability vocab sizes are read dynamically from the loaded
`Dex` (never hardcoded to Reg M-D counts), adding a new regulation (Reg M-E+) requires
only swapping the format JSON and re-exporting static tables; previously unseen entities
immediately receive rich continuous/compositional representations.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax.numpy as jnp
import numpy as np


class DexStaticTables(NamedTuple):
    """Immutable JAX PyTree holding static Dex attribute tables."""

    species_features: jnp.ndarray  # (num_species + 1, SPECIES_STATIC_DIM)
    move_features: jnp.ndarray  # (num_moves + 1, MOVE_STATIC_DIM)
    item_features: jnp.ndarray  # (num_items + 1, ITEM_STATIC_DIM)
    ability_features: jnp.ndarray  # (num_abilities + 1, ABILITY_STATIC_DIM)
    type_chart: jnp.ndarray  # (18, 18)


class DexVocabSizes(NamedTuple):
    """Entity vocabulary counts including index 0 (unknown / padding)."""

    species_vocab: int
    ability_vocab: int
    item_vocab: int
    move_vocab: int


def build_dex_tables(dex: Any) -> tuple[DexStaticTables, DexVocabSizes]:
    """Extract immutable JAX static feature tables + vocab sizes from a Rust `pokax._core.Dex`."""
    raw = dex.static_feature_tables_raw()
    n_sp = int(raw["num_species"])
    n_mv = int(raw["num_moves"])
    n_it = int(raw["num_items"])
    n_ab = int(raw["num_abilities"])

    sp_dim = int(raw["species_dim"])
    mv_dim = int(raw["move_dim"])
    it_dim = int(raw["item_dim"])
    ab_dim = int(raw["ability_dim"])
    n_types = int(raw["num_types"])

    sp = np.frombuffer(raw["species_features"], dtype=np.float32).reshape(n_sp + 1, sp_dim)
    mv = np.frombuffer(raw["move_features"], dtype=np.float32).reshape(n_mv + 1, mv_dim)
    it = np.frombuffer(raw["item_features"], dtype=np.float32).reshape(n_it + 1, it_dim)
    ab = np.frombuffer(raw["ability_features"], dtype=np.float32).reshape(n_ab + 1, ab_dim)
    tc = np.frombuffer(raw["type_chart"], dtype=np.float32).reshape(n_types, n_types)

    tables = DexStaticTables(
        species_features=jnp.asarray(sp),
        move_features=jnp.asarray(mv),
        item_features=jnp.asarray(it),
        ability_features=jnp.asarray(ab),
        type_chart=jnp.asarray(tc),
    )
    vocab = DexVocabSizes(
        species_vocab=n_sp + 1,
        ability_vocab=n_ab + 1,
        item_vocab=n_it + 1,
        move_vocab=n_mv + 1,
    )
    return tables, vocab


__all__ = ["DexStaticTables", "DexVocabSizes", "build_dex_tables"]
