"""Validated Pokémon Champions Reg M-D (6-choose-3 Singles, Lv.50, 66/32 SP) test teams."""

# Team A: Reg M-D Showcase (Mega Charizard Y, Heatran, Latios, Scizor, Garchomp, Gholdengo)
TEAM_REGMD_A = """\
Charizard @ Charizardite Y
Ability: Blaze
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Flamethrower
- Air Slash
- Solar Beam
- Protect

Heatran @ Leftovers
Ability: Flash Fire
Level: 50
EVs: 32 HP / 32 SpA / 2 SpD
Modest Nature
- Flamethrower
- Flash Cannon
- Earth Power
- Stealth Rock

Latios @ Choice Specs
Ability: Levitate
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Psychic
- Ice Beam
- Thunderbolt
- Surf

Scizor @ Choice Band
Ability: Technician
Level: 50
EVs: 32 HP / 32 Atk / 2 Def
Adamant Nature
- Bullet Punch
- Iron Head
- Close Combat
- Knock Off

Garchomp @ Focus Sash
Ability: Rough Skin
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Earthquake
- Dragon Claw
- Rock Slide
- Swords Dance

Gholdengo @ Life Orb
Ability: Good as Gold
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Shadow Ball
- Flash Cannon
- Thunderbolt
- Recover
"""

# Team B: Reg M-D Showcase (Mega Heatran, Mega Latios/Dragonite, Tyranitar, Excadrill, Porygon-Z, Blastoise)
TEAM_REGMD_B = """\
Heatran @ Heatranite
Ability: Flash Fire
Level: 50
EVs: 32 HP / 32 SpA / 2 SpD
Modest Nature
- Flamethrower
- Flash Cannon
- Dark Pulse
- Protect

Dragonite @ Choice Band
Ability: Multiscale
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Adamant Nature
- Dragon Claw
- Earthquake
- Ice Spinner
- Iron Head

Tyranitar @ Assault Vest
Ability: Sand Stream
Level: 50
EVs: 32 HP / 32 Atk / 2 SpD
Adamant Nature
- Crunch
- Rock Slide
- Earthquake
- Ice Beam

Excadrill @ Life Orb
Ability: Sand Rush
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Earthquake
- Iron Head
- Rock Slide
- Swords Dance

Porygon-Z @ Choice Scarf
Ability: Adaptability
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Ice Beam
- Thunderbolt
- Shadow Ball
- Dark Pulse

Blastoise @ Leftovers
Ability: Torrent
Level: 50
EVs: 32 HP / 32 SpA / 2 Def
Modest Nature
- Surf
- Ice Beam
- Flash Cannon
- Dark Pulse
"""

# Parity-focused pure M1-exact 6-mon Reg M-D teams (strictly zero unimplemented callbacks)
TEAM_PARITY_1 = """\
Charizard @ Charizardite Y
Ability: Blaze
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Flamethrower
- Dragon Claw
- Earthquake
- Protect

Latios @ Choice Specs
Ability: Levitate
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Psychic
- Ice Beam
- Thunderbolt
- Surf

Scizor @ Choice Band
Ability: Technician
Level: 50
EVs: 32 HP / 32 Atk / 2 Def
Adamant Nature
- Bullet Punch
- Iron Head
- Close Combat
- Swords Dance

Dragonite @ Leftovers
Ability: Multiscale
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Adamant Nature
- Dragon Claw
- Earthquake
- Iron Head
- Dragon Dance

Blastoise @ Assault Vest
Ability: Torrent
Level: 50
EVs: 32 HP / 32 SpA / 2 Def
Modest Nature
- Surf
- Ice Beam
- Flash Cannon
- Dark Pulse

Porygon-Z @ Choice Scarf
Ability: Adaptability
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Ice Beam
- Thunderbolt
- Shadow Ball
- Dark Pulse
"""

TEAM_PARITY_2 = """\
Heatran @ Heatranite
Ability: Flash Fire
Level: 50
EVs: 32 HP / 32 SpA / 2 SpD
Modest Nature
- Flamethrower
- Flash Cannon
- Dark Pulse
- Protect

Garchomp @ Focus Sash
Ability: Rough Skin
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Earthquake
- Dragon Claw
- Iron Head
- Swords Dance

Tyranitar @ Assault Vest
Ability: Sand Stream
Level: 50
EVs: 32 HP / 32 Atk / 2 SpD
Adamant Nature
- Earthquake
- Rock Slide
- Ice Beam
- Flamethrower

Excadrill @ Life Orb
Ability: Sand Rush
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Earthquake
- Iron Head
- Rock Slide
- Swords Dance

Snorlax @ Leftovers
Ability: Thick Fat
Level: 50
EVs: 32 HP / 32 Atk / 2 Def
Adamant Nature
- Earthquake
- Iron Head
- Crunch
- Ice Beam

Gyarados @ Sitrus Berry
Ability: Intimidate
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Earthquake
- Iron Head
- Dragon Dance
- Protect
"""

# M2.1 parity teams exercising U-turn, Volt Switch, Flip Turn, Parting Shot, Fire/Ice Fang,
# Knock Off vs Mega Stones, Regenerator, Clear Body, Good as Gold, and Stealth Rock.
TEAM_PIVOT_1 = """\
Scizor @ Choice Band
Ability: Technician
Level: 50
EVs: 32 HP / 32 Atk / 2 Def
Adamant Nature
- U-turn
- Bullet Punch
- Knock Off
- Iron Head

Incineroar @ Leftovers
Ability: Intimidate
Level: 50
EVs: 32 HP / 32 Def / 2 SpD
Impish Nature
- Parting Shot
- Darkest Lariat
- Flare Blitz
- Fire Fang

Rotom-Wash @ Choice Scarf
Ability: Levitate
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Volt Switch
- Hydro Pump
- Thunderbolt
- Shadow Ball

Garchomp @ Focus Sash
Ability: Rough Skin
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Earthquake
- Dragon Claw
- Fire Fang
- Stealth Rock

Charizard @ Charizardite Y
Ability: Blaze
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Flamethrower
- Air Slash
- Dragon Pulse
- Protect

Slowbro @ Sitrus Berry
Ability: Regenerator
Level: 50
EVs: 32 HP / 32 Def / 2 SpA
Bold Nature
- Surf
- Psychic
- Ice Beam
- Slack Off
"""

TEAM_PIVOT_2 = """\
Dragapult @ Choice Specs
Ability: Clear Body
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- U-turn
- Shadow Ball
- Draco Meteor
- Flamethrower

Heatran @ Heatranite
Ability: Flash Fire
Level: 50
EVs: 32 HP / 32 SpA / 2 SpD
Modest Nature
- Flamethrower
- Flash Cannon
- Earth Power
- Stealth Rock

Gyarados @ Sitrus Berry
Ability: Intimidate
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Waterfall
- Ice Fang
- Earthquake
- Dragon Dance

Greninja @ Life Orb
Ability: Torrent
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Flip Turn
- Surf
- Ice Beam
- Dark Pulse

Gholdengo @ Leftovers
Ability: Good as Gold
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Shadow Ball
- Flash Cannon
- Thunderbolt
- Recover

Tyranitar @ Assault Vest
Ability: Sand Stream
Level: 50
EVs: 32 HP / 32 Atk / 2 SpD
Adamant Nature
- Crunch
- Rock Slide
- Ice Fang
- Earthquake
"""

