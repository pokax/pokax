"""Named rule presets for 6-choose-3 Singles, analogous to `mahjax/mahjong_4p/config.py`."""

from __future__ import annotations

from pokax.common.config import SINGLES_63_SHAPE, RulesetConfig

# Official Pokémon Champions Ranked Singles: Regulation Set M-D (Closed Team Sheets)
CHAMPIONS_REG_MD = RulesetConfig(
    format_id="gen9championsbssregmd",
    shape=SINGLES_63_SHAPE,
    stat_system="champions_sp",
    status_ruleset="champions",
    gimmick="mega_only",
    pp_ruleset="champions_cap20",
    open_team_sheets=False,
    level_cap=50,
    species_clause=True,
    item_clause=True,
    max_turns=200,
)

# Open Team Sheets variant of Reg M-D (for ablations / tournament Bo3 OTS)
CHAMPIONS_REG_MD_OTS = RulesetConfig(
    format_id="gen9championsbssregmdots",
    shape=SINGLES_63_SHAPE,
    stat_system="champions_sp",
    status_ruleset="champions",
    gimmick="mega_only",
    pp_ruleset="champions_cap20",
    open_team_sheets=True,
    level_cap=50,
    species_clause=True,
    item_clause=True,
    max_turns=200,
)

# Forward-compatible preset illustrating zero-effort switching to mainline SV BSS rules
SV_BSS = RulesetConfig(
    format_id="gen9battlestadiumsingles",
    shape=SINGLES_63_SHAPE,
    stat_system="mainline_ev_iv",
    status_ruleset="gen9_mainline",
    gimmick="tera_only",
    pp_ruleset="standard",
    open_team_sheets=False,
    level_cap=50,
    species_clause=True,
    item_clause=True,
    max_turns=200,
)
