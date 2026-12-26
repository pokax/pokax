"""Static frozen ruleset configuration, modeled after `mahjax/common/config.py`.

Every rule switch is a plain immutable Python value serialized 1:1 to Rust's
`RulesetConfig`. No hidden global state exists anywhere in the engine.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Literal


@dataclasses.dataclass(frozen=True)
class FormatShape:
    """Structural battle dimensions (shared across format families)."""

    active_slots: int = 1
    team_size: int = 6
    bring_size: int = 3

    def __post_init__(self) -> None:
        if self.active_slots not in (1, 2):
            raise ValueError(f"active_slots must be 1 or 2, got {self.active_slots}")
        if not (1 <= self.bring_size <= self.team_size <= 6):
            raise ValueError(
                f"invalid team/bring sizes: bring={self.bring_size}, team={self.team_size}"
            )


SINGLES_63_SHAPE = FormatShape(active_slots=1, team_size=6, bring_size=3)
DOUBLES_64_SHAPE = FormatShape(active_slots=2, team_size=6, bring_size=4)
SINGLES_66_SHAPE = FormatShape(active_slots=1, team_size=6, bring_size=6)


@dataclasses.dataclass(frozen=True)
class RulesetConfig:
    """Static rule switches controlling mechanics, stat formulas, gimmicks, and CTS/OTS."""

    format_id: str = "gen9championsbssregmd"
    shape: FormatShape = SINGLES_63_SHAPE
    stat_system: Literal["champions_sp", "mainline_ev_iv"] = "champions_sp"
    status_ruleset: Literal["champions", "gen9_mainline"] = "champions"
    gimmick: Literal["mega_only", "tera_only", "mega_and_tera", "none"] = "mega_only"
    pp_ruleset: Literal["champions_cap20", "standard"] = "champions_cap20"
    open_team_sheets: bool = False
    level_cap: int = 50
    species_clause: bool = True
    item_clause: bool = True
    max_turns: int = 200

    def to_json(self) -> str:
        """Serialize to exact JSON matching Rust `pokax::ruleset::RulesetConfig`."""
        return json.dumps(dataclasses.asdict(self))
