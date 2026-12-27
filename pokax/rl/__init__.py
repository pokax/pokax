"""Pure-JAX R-NaD (Regularized Nash Dynamics) training stack for pokax."""

from pokax.rl.dex_features import DexStaticTables, DexVocabSizes, build_dex_tables
from pokax.rl.eval import (
    EVAL_BASE_SEED,
    build_eval_pairs,
    evaluate_agent,
    evaluate_checkpoint_league,
    load_team_dir,
    make_actor_from_checkpoint,
)
from pokax.rl.model import (
    VALID_CRITIC_HISTORY_MODES,
    BattleNetConfig,
    actor_scan,
    actor_step,
    critic_forward,
    critic_scan,
    critic_step,
    init_battle_params,
    init_carry,
    init_critic_carry,
)
from pokax.rl.nn import AdamWState, adamw_init, count_params, load_checkpoint, save_checkpoint
from pokax.rl.rnad import (
    CHECKPOINT_VERSION,
    RNaDConfig,
    RNaDState,
    RolloutBatch,
    init_rnad_state,
    load_rnad_checkpoint,
    rnad_update,
    sample_step,
    save_rnad_checkpoint,
)
from pokax.rl.runner import (
    DoubleBufferedVecRunner,
    RNaDActor,
    RNaDBattleActor,
)

__all__ = [
    "AdamWState",
    "BattleNetConfig",
    "CHECKPOINT_VERSION",
    "DexStaticTables",
    "DexVocabSizes",
    "DoubleBufferedVecRunner",
    "EVAL_BASE_SEED",
    "RNaDActor",
    "RNaDBattleActor",
    "RNaDConfig",
    "RNaDState",
    "RolloutBatch",
    "VALID_CRITIC_HISTORY_MODES",
    "actor_scan",
    "actor_step",
    "adamw_init",
    "build_dex_tables",
    "build_eval_pairs",
    "count_params",
    "critic_forward",
    "critic_scan",
    "critic_step",
    "evaluate_agent",
    "evaluate_checkpoint_league",
    "init_battle_params",
    "init_carry",
    "init_critic_carry",
    "init_rnad_state",
    "load_checkpoint",
    "load_rnad_checkpoint",
    "load_team_dir",
    "make_actor_from_checkpoint",
    "rnad_update",
    "sample_step",
    "save_checkpoint",
    "save_rnad_checkpoint",
]
