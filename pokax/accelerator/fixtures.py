"""Fixed opposing teams for device parity tests and microbenchmarks."""

from .matchup import Member

LEFT = (
    Member("charizard", "solarpower", ("aerialace", "brickbreak", "dragonclaw", "earthquake")),
    Member("blastoise", "raindish", ("aquajet", "surf", "dragonpulse", "earthquake")),
    Member("snorlax", "immunity", ("brickbreak", "hypervoice", "earthquake", "seedbomb")),
    Member("garchomp", "sandveil", ("dragonclaw", "stoneedge", "earthquake", "surf")),
    Member("scizor", "lightmetal", ("xscissor", "bulletpunch", "nightslash", "psychocut")),
    Member("sceptile", "unburden", ("leafblade", "dragonpulse", "quickattack", "xscissor")),
)
RIGHT = (
    Member("dragonite", "innerfocus", ("dragonclaw", "extremespeed", "stoneedge", "surf")),
    Member("lucario", "innerfocus", ("crosschop", "bulletpunch", "dragonpulse", "extremespeed")),
    Member("heracross", "guts", ("megahorn", "brickbreak", "smartstrike", "earthquake")),
    Member("excadrill", "sandrush", ("drillrun", "smartstrike", "xscissor", "shadowclaw")),
    Member("tyranitar", "unnerve", ("stoneedge", "powergem", "earthquake", "dragonclaw")),
    Member("baxcalibur", "icebody", ("iceshard", "brickbreak", "dragonclaw", "earthquake")),
)

# Keep the original non-pivot pair for direct comparison with earlier benchmarks.
PIVOT_LEFT = (
    LEFT[0],
    LEFT[1]._replace(moves=("flipturn", "surf", "dragonpulse", "earthquake")),
    LEFT[2],
    LEFT[3],
    LEFT[4]._replace(moves=("uturn", "bulletpunch", "nightslash", "psychocut")),
    LEFT[5],
)
PIVOT_RIGHT = (
    Member("heliolisk", "solarpower", ("voltswitch", "dragonpulse", "surf", "quickattack")),
    *RIGHT[1:],
)

# Distinct tables and both orientations exercise matchup selection after refill.
MIXED_PAIRS = [(LEFT, RIGHT), (PIVOT_LEFT, PIVOT_RIGHT), (RIGHT, LEFT), (PIVOT_RIGHT, PIVOT_LEFT)]

ITEM_LEFT = (
    PIVOT_LEFT[0]._replace(item="focussash"),
    PIVOT_LEFT[1]._replace(item="sitrusberry"),
    PIVOT_LEFT[2]._replace(item="oranberry"),
    *PIVOT_LEFT[3:],
)
ITEM_RIGHT = (
    PIVOT_RIGHT[0]._replace(item="focussash"),
    PIVOT_RIGHT[1]._replace(item="oranberry"),
    PIVOT_RIGHT[2]._replace(item="sitrusberry"),
    PIVOT_RIGHT[3],
    Member("goodra", "hydration", ("dragonclaw", "dragonpulse", "earthquake", "surf")),
    PIVOT_RIGHT[5],
)

# Give each team both reactive and end-of-turn effects. The pivot users
# can strike a helmet before switching or hand the field to a healer.
HELD_LEFT = (
    *ITEM_LEFT[:3],
    ITEM_LEFT[3]._replace(item="rockyhelmet"),
    ITEM_LEFT[4]._replace(item="shellbell"),
    ITEM_LEFT[5]._replace(item="leftovers"),
)
HELD_RIGHT = (
    *ITEM_RIGHT[:3],
    ITEM_RIGHT[3]._replace(item="leftovers"),
    ITEM_RIGHT[4]._replace(item="rockyhelmet"),
    ITEM_RIGHT[5]._replace(item="shellbell"),
)

# Preserve the legal moves and held items, changing only Champions stat builds.
STAT_LEFT = (
    HELD_LEFT[0]._replace(nature="timid", sp=(2, 0, 0, 32, 0, 32)),
    HELD_LEFT[1]._replace(nature="modest", sp=(32, 0, 2, 32, 0, 0)),
    HELD_LEFT[2]._replace(nature="careful", sp=(32, 2, 0, 0, 32, 0)),
    HELD_LEFT[3]._replace(nature="jolly", sp=(2, 32, 0, 0, 0, 32)),
    HELD_LEFT[4]._replace(nature="adamant", sp=(32, 32, 0, 0, 2, 0)),
    HELD_LEFT[5]._replace(nature="timid", sp=(2, 0, 0, 32, 0, 32)),
)
STAT_RIGHT = (
    HELD_RIGHT[0]._replace(nature="timid", sp=(2, 0, 0, 32, 0, 32)),
    HELD_RIGHT[1]._replace(nature="jolly", sp=(2, 32, 0, 0, 0, 32)),
    HELD_RIGHT[2]._replace(nature="adamant", sp=(2, 32, 0, 0, 0, 32)),
    HELD_RIGHT[3]._replace(nature="jolly", sp=(2, 32, 0, 0, 0, 32)),
    HELD_RIGHT[4]._replace(nature="modest", sp=(32, 0, 2, 32, 0, 0)),
    HELD_RIGHT[5]._replace(nature="adamant", sp=(2, 32, 0, 0, 0, 32)),
)

ABILITY_LEFT = (*STAT_LEFT[:3], STAT_LEFT[3]._replace(ability="roughskin"), *STAT_LEFT[4:])
ABILITY_RIGHT = (
    *STAT_RIGHT[:2],
    STAT_RIGHT[2]._replace(species="dragonite", ability="multiscale", moves=RIGHT[0].moves),
    STAT_RIGHT[3],
    STAT_RIGHT[4]._replace(species="flygon", ability="levitate", moves=("uturn", "earthquake", "dragonclaw", "stoneedge")),
    STAT_RIGHT[5],
)
