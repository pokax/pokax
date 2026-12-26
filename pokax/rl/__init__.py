"""Pure-JAX R-NaD (Regularized Nash Dynamics) training stack for pokax."""

from pokax.rl.dex_features import DexStaticTables, DexVocabSizes, build_dex_tables
from pokax.rl.model import (
    BattleNetConfig,
    PreviewNetConfig,
    actor_scan,
    actor_step,
    critic_forward,
    init_battle_params,
    init_carry,
    init_preview_params,
    preview_forward,
)
from pokax.rl.nn import AdamWState, adamw_init, count_params, load_checkpoint, save_checkpoint
from pokax.rl.rnad import (
    RNaDConfig,
    RNaDState,
    RolloutBatch,
    init_rnad_state,
    preview_update_step,
    rnad_update,
    sample_battle_step,
)
from pokax.rl.runner import (
    DoubleBufferedVecRunner,
    PreviewExperienceBuffer,
    PreviewQREActor,
    RNaDBattleActor,
)

__all__ = [
    "AdamWState",
    "BattleNetConfig",
    "DexStaticTables",
    "DexVocabSizes",
    "DoubleBufferedVecRunner",
    "PreviewExperienceBuffer",
    "PreviewNetConfig",
    "PreviewQREActor",
    "RNaDBattleActor",
    "RNaDConfig",
    "RNaDState",
    "RolloutBatch",
    "actor_scan",
    "actor_step",
    "adamw_init",
    "build_dex_tables",
    "count_params",
    "critic_forward",
    "init_battle_params",
    "init_carry",
    "init_preview_params",
    "init_rnad_state",
    "load_checkpoint",
    "preview_forward",
    "preview_update_step",
    "rnad_update",
    "sample_battle_step",
    "save_checkpoint",
]
