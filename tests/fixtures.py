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

# M2.2 parity teams exercising all categories of the 52 newly implemented Reg M-D items
TEAM_ITEMS_1 = """\
Heatran @ Air Balloon
Ability: Flash Fire
Level: 50
EVs: 32 HP / 32 SpA / 2 SpD
Modest Nature
- Flamethrower
- Flash Cannon
- Earth Power
- Protect

Garchomp @ Yache Berry
Ability: Rough Skin
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Earthquake
- Dragon Claw
- Swords Dance
- Rock Slide

Latios @ White Herb
Ability: Levitate
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Draco Meteor
- Psychic
- Ice Beam
- Thunderbolt

Incineroar @ Mental Herb
Ability: Intimidate
Level: 50
EVs: 32 HP / 32 Def / 2 SpD
Impish Nature
- Flare Blitz
- Darkest Lariat
- Parting Shot
- Taunt

Dragonite @ Mirror Herb
Ability: Multiscale
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Adamant Nature
- Dragon Claw
- Earthquake
- Extreme Speed
- Dragon Dance

Scizor @ Muscle Band
Ability: Technician
Level: 50
EVs: 32 HP / 32 Atk / 2 Def
Adamant Nature
- Bullet Punch
- Close Combat
- U-turn
- Swords Dance
"""

TEAM_ITEMS_2 = """\
Gyarados @ Adrenaline Orb
Ability: Intimidate
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Waterfall
- Earthquake
- Dragon Dance
- Taunt

Slowbro @ Eject Button
Ability: Regenerator
Level: 50
EVs: 32 HP / 32 Def / 2 SpA
Bold Nature
- Surf
- Ice Beam
- Psychic
- Slack Off

Tyranitar @ Red Card
Ability: Sand Stream
Level: 50
EVs: 32 HP / 32 Atk / 2 SpD
Adamant Nature
- Crunch
- Earthquake
- Rock Slide
- Ice Beam

Porygon-Z @ Chilan Berry
Ability: Adaptability
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Dark Pulse
- Ice Beam
- Shadow Ball
- Thunderbolt

Rillaboom @ Grassy Seed
Ability: Grassy Surge
Level: 50
EVs: 32 HP / 32 Atk / 2 Spe
Adamant Nature
- Grassy Glide
- Wood Hammer
- U-turn
- Swords Dance

Gholdengo @ Wise Glasses
Ability: Good as Gold
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Shadow Ball
- Flash Cannon
- Thunderbolt
- Recover
"""

TEAM_ITEMS_3 = """\
Pikachu @ Light Ball
Ability: Static
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Thunderbolt
- Surf
- Quick Attack
- Grass Knot

Snorlax @ Normal Gem
Ability: Thick Fat
Level: 50
EVs: 32 HP / 32 Atk / 2 Def
Adamant Nature
- Body Slam
- Earthquake
- Crunch
- Protect

Venusaur @ Big Root
Ability: Overgrow
Level: 50
EVs: 32 HP / 32 SpA / 2 SpD
Modest Nature
- Giga Drain
- Sludge Bomb
- Earth Power
- Leech Seed

Blastoise @ Shell Bell
Ability: Torrent
Level: 50
EVs: 32 HP / 32 SpA / 2 Def
Modest Nature
- Surf
- Ice Beam
- Dark Pulse
- Flash Cannon

Excadrill @ Metronome
Ability: Sand Rush
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Earthquake
- Iron Head
- Rock Slide
- Swords Dance

Charizard @ Iron Ball
Ability: Blaze
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Flamethrower
- Air Slash
- Earthquake
- Protect
"""

TEAM_ITEMS_4 = """\
Garchomp @ Bright Powder
Ability: Rough Skin
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Earthquake
- Dragon Claw
- Fire Fang
- Protect

Tyranitar @ Zoom Lens
Ability: Sand Stream
Level: 50
EVs: 32 HP / 32 Atk / 2 SpD
Adamant Nature
- Stone Edge
- Crunch
- Earthquake
- Ice Beam

Scizor @ Quick Claw
Ability: Technician
Level: 50
EVs: 32 HP / 32 Atk / 2 Def
Adamant Nature
- Bullet Punch
- Iron Head
- Close Combat
- U-turn

Dragonite @ Focus Band
Ability: Multiscale
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Adamant Nature
- Dragon Claw
- Earthquake
- Iron Head
- Dragon Dance

Greninja @ King's Rock
Ability: Torrent
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Surf
- Ice Beam
- Dark Pulse
- Flip Turn

Heatran @ Rawst Berry
Ability: Flash Fire
Level: 50
EVs: 32 HP / 32 SpA / 2 SpD
Modest Nature
- Flamethrower
- Flash Cannon
- Earth Power
- Will-O-Wisp
"""

# M2.3 parity teams exercising ~24 Champions/Z-A Mega & high-impact Reg M-D abilities
TEAM_ABILITIES_1 = """\
Mimikyu @ Life Orb
Ability: Disguise
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Shadow Claw
- Play Rough
- Shadow Sneak
- Swords Dance

Kingambit @ Black Glasses
Ability: Supreme Overlord
Level: 50
EVs: 32 HP / 32 Atk / 2 Def
Adamant Nature
- Kowtow Cleave
- Iron Head
- Swords Dance
- Low Kick

Cinderace @ Focus Sash
Ability: Libero
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Pyro Ball
- U-turn
- Gunk Shot
- Zen Headbutt

Farigiraf @ Sitrus Berry
Ability: Armor Tail
Level: 50
EVs: 32 HP / 32 SpA / 2 Def
Modest Nature
- Psychic
- Hyper Voice
- Dazzling Gleam
- Protect

Archaludon @ Assault Vest
Ability: Stamina
Level: 50
EVs: 32 HP / 32 SpA / 2 Def
Modest Nature
- Flash Cannon
- Draco Meteor
- Aura Sphere
- Thunderbolt

Feraligatr @ Feraligite
Ability: Sheer Force
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Liquidation
- Crunch
- Body Slam
- Dragon Dance
"""

TEAM_ABILITIES_2 = """\
Corviknight @ Leftovers
Ability: Mirror Armor
Level: 50
EVs: 32 HP / 32 Def / 2 SpD
Impish Nature
- Brave Bird
- Iron Head
- U-turn
- Roost

Espathra @ Focus Sash
Ability: Opportunist
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Psychic
- Dazzling Gleam
- Shadow Ball
- Protect

Sylveon @ Choice Specs
Ability: Pixilate
Level: 50
EVs: 32 HP / 32 SpA / 2 Def
Modest Nature
- Hyper Voice
- Quick Attack
- Shadow Ball
- Psyshock

Glimmora @ Air Balloon
Ability: Toxic Debris
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Power Gem
- Sludge Wave
- Earth Power
- Stealth Rock

Baxcalibur @ Life Orb
Ability: Thermal Exchange
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Icicle Crash
- Dragon Claw
- Earthquake
- Dragon Dance

Excadrill @ Excadrite
Ability: Sand Rush
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Earthquake
- Iron Head
- Rock Slide
- Swords Dance
"""

TEAM_ABILITIES_3 = """\
Lucario @ Lucarionite Z
Ability: Justified
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Aura Sphere
- Flash Cannon
- Vacuum Wave
- Dark Pulse

Toxtricity @ Choice Specs
Ability: Punk Rock
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Overdrive
- Boomburst
- Sludge Bomb
- Volt Switch

Araquanid @ Mystic Water
Ability: Water Bubble
Level: 50
EVs: 32 HP / 32 Atk / 2 Def
Adamant Nature
- Liquidation
- Leech Life
- Crunch
- Sticky Web

Drampa @ Sitrus Berry
Ability: Berserk
Level: 50
EVs: 32 HP / 32 SpA / 2 Def
Modest Nature
- Hyper Voice
- Draco Meteor
- Flamethrower
- Ice Beam

Sneasler @ Grassy Seed
Ability: Poison Touch
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Close Combat
- Poison Jab
- U-turn
- Swords Dance

Arboliva @ Leftovers
Ability: Seed Sower
Level: 50
EVs: 32 HP / 32 SpA / 2 Def
Modest Nature
- Giga Drain
- Hyper Voice
- Earth Power
- Protect
"""

TEAM_ABILITIES_4 = """\
Blastoise @ Blastoisinite
Ability: Torrent
Level: 50
EVs: 32 HP / 32 SpA / 2 Def
Modest Nature
- Water Pulse
- Aura Sphere
- Dark Pulse
- Ice Beam

Chesnaught @ Rocky Helmet
Ability: Bulletproof
Level: 50
EVs: 32 HP / 32 Def / 2 Atk
Impish Nature
- Wood Hammer
- Drain Punch
- Earthquake
- Spikes

Primarina @ Assault Vest
Ability: Liquid Voice
Level: 50
EVs: 32 HP / 32 SpA / 2 Def
Modest Nature
- Hyper Voice
- Moonblast
- Ice Beam
- Flip Turn

Houndstone @ Leftovers
Ability: Fluffy
Level: 50
EVs: 32 HP / 32 Def / 2 Atk
Impish Nature
- Play Rough
- Body Press
- Crunch
- Will-O-Wisp

Sceptile @ Normal Gem
Ability: Unburden
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Quick Attack
- Leaf Blade
- Acrobatics
- Earthquake

Porygon-Z @ Choice Scarf
Ability: Analytic
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Ice Beam
- Thunderbolt
- Shadow Ball
- Dark Pulse
"""

TEAM_MOVES_1 = """\
Kingambit @ Black Glasses
Ability: Supreme Overlord
Level: 50
EVs: 32 HP / 32 Atk / 2 SpD
Adamant Nature
- Sucker Punch
- Kowtow Cleave
- Iron Head
- Brick Break

Annihilape @ Sitrus Berry
Ability: Defiant
Level: 50
EVs: 32 HP / 32 Atk / 2 Spe
Adamant Nature
- Rage Fist
- Drain Punch
- Bulk Up
- Assurance

Baxcalibur @ Life Orb
Ability: Thermal Exchange
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Glaive Rush
- Icicle Crash
- Ice Shard
- Earthquake

Sneasler @ Focus Sash
Ability: Poison Touch
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Dire Claw
- Close Combat
- Throat Chop
- Swords Dance

Houndstone @ Leftovers
Ability: Fluffy
Level: 50
EVs: 32 HP / 32 Def / 2 SpD
Impish Nature
- Last Respects
- Body Press
- Pain Split
- Yawn

Medicham @ Choice Scarf
Ability: Pure Power
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- High Jump Kick
- Zen Headbutt
- Trick
- Axe Kick
"""

TEAM_MOVES_2 = """\
Torkoal @ Heat Rock
Ability: Drought
Level: 50
EVs: 32 HP / 32 Def / 2 SpA
Bold Nature
- Eruption
- Weather Ball
- Clear Smog
- Yawn

Chesnaught @ Rocky Helmet
Ability: Bulletproof
Level: 50
EVs: 32 HP / 32 Def / 2 Atk
Impish Nature
- Spiky Shield
- Wood Hammer
- Drain Punch
- Belly Drum

Slowking-Galar @ Leftovers
Ability: Regenerator
Level: 50
EVs: 32 HP / 32 SpD / 2 SpA
Calm Nature
- Chilly Reception
- Sludge Bomb
- Psyshock
- Flamethrower

Glimmora @ Focus Sash
Ability: Toxic Debris
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Mortal Spin
- Stealth Rock
- Power Gem
- Earth Power

Porygon-Z @ Life Orb
Ability: Adaptability
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Tri Attack
- Ice Beam
- Thunderbolt
- Trick

Sylveon @ Sitrus Berry
Ability: Pixilate
Level: 50
EVs: 32 HP / 32 Def / 2 SpA
Bold Nature
- Wish
- Hyper Voice
- Protect
- Calm Mind
"""

TEAM_MOVES_3 = """\
Indeedee @ Choice Scarf
Ability: Psychic Surge
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Expanding Force
- Dazzling Gleam
- Trick
- Healing Wish

Kleavor @ Focus Sash
Ability: Sharpness
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Stone Axe
- X-Scissor
- Close Combat
- Night Slash

Samurott-Hisui @ Assault Vest
Ability: Sharpness
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Ceaseless Edge
- Razor Shell
- Sacred Sword
- Sucker Punch

Weavile @ Life Orb
Ability: Pressure
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Triple Axel
- Knock Off
- Ice Shard
- Swords Dance

Dragonite @ Lum Berry
Ability: Multiscale
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Adamant Nature
- Extreme Speed
- Ice Spinner
- Earthquake
- Dragon Dance

Pelipper @ Damp Rock
Ability: Drizzle
Level: 50
EVs: 32 HP / 32 Def / 2 SpA
Bold Nature
- Hurricane
- Weather Ball
- U-turn
- Roost
"""

TEAM_MOVES_4 = """\
Maushold @ Wide Lens
Ability: Technician
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Tidy Up
- Encore
- Bite
- U-turn

Froslass @ Focus Sash
Ability: Snow Cloak
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Blizzard
- Shadow Ball
- Destiny Bond
- Disable

Polteageist @ White Herb
Ability: Weak Armor
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Shell Smash
- Stored Power
- Shadow Ball
- Strength Sap

Hydrapple @ Big Root
Ability: Regenerator
Level: 50
EVs: 32 HP / 32 SpA / 2 SpD
Modest Nature
- Fickle Beam
- Giga Drain
- Earth Power
- Nasty Plot

Primarina @ Assault Vest
Ability: Liquid Voice
Level: 50
EVs: 32 HP / 32 SpA / 2 SpD
Modest Nature
- Sparkling Aria
- Moonblast
- Alluring Voice
- Flip Turn

Hawlucha @ Sitrus Berry
Ability: Unburden
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Adamant Nature
- Flying Press
- Acrobatics
- Encore
- Swords Dance
"""

# Stage 2 parity teams exercising all newly implemented Reg M-D abilities (236/236 = 100%)
TEAM_ABILITIES_5 = """\
Espeon @ Leftovers
Ability: Magic Bounce
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Dazzling Gleam
- Calm Mind
- Expanding Force
- Confuse Ray

Palafin @ Choice Band
Ability: Zero to Hero
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Flip Turn
- Close Combat
- Aqua Jet
- Body Slam

Aegislash @ Weakness Policy
Ability: Stance Change
Level: 50
EVs: 32 HP / 32 Atk / 2 Def
Adamant Nature
- King's Shield
- Iron Head
- Close Combat
- Flash Cannon

Zoroark-Hisui @ Life Orb
Ability: Illusion
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Bitter Malice
- Flamethrower
- Dark Pulse
- Calm Mind

Trevenant @ Lum Berry
Ability: Harvest
Level: 50
EVs: 32 HP / 32 Atk / 2 Def
Adamant Nature
- Drain Punch
- Earthquake
- Grassy Glide
- Disable

Tauros-Paldea-Combat @ Sitrus Berry
Ability: Cud Chew
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Close Combat
- Earthquake
- Bulk Up
- Protect
"""

TEAM_ABILITIES_6 = """\
Golisopod @ Assault Vest
Ability: Emergency Exit
Level: 50
EVs: 32 HP / 32 Atk / 2 Def
Adamant Nature
- First Impression
- Aqua Jet
- Close Combat
- Drill Run

Vileplume @ Big Root
Ability: Effect Spore
Level: 50
EVs: 32 HP / 32 Def / 2 SpA
Bold Nature
- Giga Drain
- Moonblast
- Leech Seed
- Charm

Cofagrigus @ Rocky Helmet
Ability: Mummy
Level: 50
EVs: 32 HP / 32 Def / 2 SpA
Bold Nature
- Body Press
- Hex
- Iron Defense
- Haze

Runerigus @ Leftovers
Ability: Wandering Spirit
Level: 50
EVs: 32 HP / 32 Def / 2 Atk
Impish Nature
- Earthquake
- Body Press
- Calm Mind
- Disable

Appletun @ Sitrus Berry
Ability: Ripen
Level: 50
EVs: 32 HP / 32 SpA / 2 Def
Modest Nature
- Apple Acid
- Dragon Pulse
- Giga Drain
- Amnesia

Gengar @ Focus Sash
Ability: Cursed Body
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Hex
- Dazzling Gleam
- Energy Ball
- Disable
"""

TEAM_ABILITIES_7 = """\
Lopunny @ Choice Band
Ability: Klutz
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Close Combat
- Drain Punch
- Encore
- Acrobatics

Glalie @ Leftovers
Ability: Moody
Level: 50
EVs: 32 HP / 2 Def / 32 Spe
Timid Nature
- Freeze-Dry
- Earthquake
- Disable
- Endure

Weavile
Ability: Pickpocket
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Fake Out
- Brick Break
- Foul Play
- Aerial Ace

Delphox
Ability: Magician
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Flamethrower
- Dazzling Gleam
- Grass Knot
- Encore

Diggersby
Ability: Pickup
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Earthquake
- Fire Punch
- Ice Punch
- Bulk Up

Castform @ Sitrus Berry
Ability: Forecast
Level: 50
EVs: 32 HP / 32 SpA / 2 Spe
Modest Nature
- Rain Dance
- Hurricane
- Flamethrower
- Ice Beam
"""

TEAM_ABILITIES_8 = """\
Stunfisk-Galar @ Leftovers
Ability: Mimicry
Level: 50
EVs: 32 HP / 32 Def / 2 SpD
Impish Nature
- Earthquake
- Flash Cannon
- Foul Play
- Pain Split

Kecleon @ Focus Sash
Ability: Color Change
Level: 50
EVs: 32 HP / 32 Atk / 2 SpD
Adamant Nature
- Fake Out
- Drain Punch
- Fire Punch
- Ice Punch

Morpeko @ Life Orb
Ability: Hunger Switch
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Electric Terrain
- Crunch
- Fake Out
- Brick Break

Clefable @ Rocky Helmet
Ability: Cute Charm
Level: 50
EVs: 32 HP / 32 Def / 2 SpA
Bold Nature
- Dazzling Gleam
- Calm Mind
- Encore
- Air Slash

Musharna @ Sitrus Berry
Ability: Forewarn
Level: 50
EVs: 32 HP / 32 SpA / 2 Def
Modest Nature
- Moonblast
- Energy Ball
- Hypnosis
- Calm Mind

Florges @ Light Clay
Ability: Flower Veil
Level: 50
EVs: 32 HP / 32 SpA / 2 SpD
Modest Nature
- Moonblast
- Giga Drain
- Calm Mind
- Misty Terrain
"""

# Stage 3 parity teams exercising two-turn charge, semi-invulnerable, counter/delayed,
# sleep/move-calling, and special Reg M-D moves (520/520 = 100%)
TEAM_MOVES_5 = """\
Meganium @ Meganiumite
Ability: Overgrow
Level: 50
EVs: 32 HP / 32 SpA / 2 Def
Modest Nature
- Solar Beam
- Solar Blade
- Counter
- Protect

Archaludon @ Assault Vest
Ability: Stamina
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Electro Shot
- Flash Cannon
- Dragon Pulse
- Thunderbolt

Gyarados @ Leftovers
Ability: Intimidate
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Bounce
- Dive
- Waterfall
- Earthquake

Dragapult @ Focus Sash
Ability: Clear Body
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Phantom Force
- Dragon Claw
- U-turn
- Sucker Punch

Garchomp @ Rocky Helmet
Ability: Rough Skin
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Dig
- Earthquake
- Dragon Claw
- Protect

Toucannon @ Sitrus Berry
Ability: Skill Link
Level: 50
EVs: 32 HP / 32 Atk / 2 Def
Adamant Nature
- Beak Blast
- Bullet Seed
- Rock Blast
- Roost
"""

TEAM_MOVES_6 = """\
Clefable @ Life Orb
Ability: Magic Guard
Level: 50
EVs: 32 HP / 32 SpA / 2 Def
Modest Nature
- Meteor Beam
- Future Sight
- Copycat
- Focus Punch

Snorlax @ Sitrus Berry
Ability: Thick Fat
Level: 50
EVs: 32 HP / 32 Atk / 2 SpD
Adamant Nature
- Rest
- Sleep Talk
- Snore
- Body Slam

Dragonite @ Lum Berry
Ability: Multiscale
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Adamant Nature
- Fly
- Extreme Speed
- Earthquake
- Roost

Milotic @ Leftovers
Ability: Marvel Scale
Level: 50
EVs: 32 HP / 32 Def / 2 SpD
Bold Nature
- Mirror Coat
- Scald
- Recover
- Aqua Ring

Bastiodon @ Rocky Helmet
Ability: Sturdy
Level: 50
EVs: 32 HP / 32 Def / 2 SpD
Impish Nature
- Metal Burst
- Body Press
- Iron Defense
- Protect

Mabosstiff @ Assault Vest
Ability: Intimidate
Level: 50
EVs: 32 HP / 32 Atk / 2 SpD
Adamant Nature
- Comeuppance
- Crunch
- Play Rough
- Fire Fang
"""

TEAM_MOVES_7 = """\
Ditto @ Choice Scarf
Ability: Imposter
Level: 50
EVs: 32 HP / 32 Spe / 2 Def
Timid Nature
- Transform

Pawmot @ Focus Sash
Ability: Natural Cure
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Revival Blessing
- Double Shock
- Close Combat
- Fake Out

Arcanine @ Charcoal
Ability: Intimidate
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Burn Up
- Flamethrower
- Extreme Speed
- Protect

Morpeko @ Focus Band
Ability: Hunger Switch
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Aura Wheel
- Fling
- Torment
- Protect

Cinderace @ Life Orb
Ability: Libero
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Court Change
- Pyro Ball
- U-turn
- Baton Pass

Falinks @ Leftovers
Ability: Defiant
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- No Retreat
- Close Combat
- First Impression
- Throat Chop
"""

TEAM_MOVES_8 = """\
Gardevoir @ Leftovers
Ability: Trace
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Imprison
- Magic Room
- Moonblast
- Psychic

Slowbro @ Rocky Helmet
Ability: Regenerator
Level: 50
EVs: 32 HP / 32 Def / 2 SpA
Bold Nature
- Future Sight
- Wonder Room
- Scald
- Slack Off

Pelipper @ Damp Rock
Ability: Drizzle
Level: 50
EVs: 32 HP / 32 Def / 2 SpD
Bold Nature
- Stockpile
- Spit Up
- Swallow
- Hurricane

Grapploct @ Sitrus Berry
Ability: Technician
Level: 50
EVs: 32 HP / 32 Atk / 2 Def
Adamant Nature
- Octolock
- Drain Punch
- Sucker Punch
- Protect

Hydrapple @ Big Root
Ability: Regenerator
Level: 50
EVs: 32 HP / 32 SpA / 2 SpD
Modest Nature
- Syrup Bomb
- Fickle Beam
- Giga Drain
- Earth Power

Staraptor @ Choice Band
Ability: Reckless
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Sky Attack
- Brave Bird
- Close Combat
- U-turn
"""






