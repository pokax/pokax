//! Data-driven Dex loaded from pinned Pokémon Showdown format exports
//! (`pokax/data/formats/<format>.json`) plus explicit Support Honesty Gate.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub const NUM_TYPES: usize = 18;
pub const SPECIES_STATIC_DIM: usize = 27;
pub const MOVE_STATIC_DIM: usize = 48;
pub const ITEM_STATIC_DIM: usize = 5;
pub const ABILITY_STATIC_DIM: usize = 4;

/// Static attribute lookup tables aligned 1:1 with `pokemon_ids` & `move_ids` (`0 = unknown/pad`,
/// `1..=N` = Dex entities) so neural architectures generalize zero-shot across regulation changes.
#[derive(Clone, Debug)]
pub struct DexStaticFeatureTables {
    pub num_species: usize,
    pub num_moves: usize,
    pub num_items: usize,
    pub num_abilities: usize,
    pub species_features: Vec<f32>, // (num_species + 1) * SPECIES_STATIC_DIM
    pub move_features: Vec<f32>,    // (num_moves + 1) * MOVE_STATIC_DIM
    pub item_features: Vec<f32>,    // (num_items + 1) * ITEM_STATIC_DIM
    pub ability_features: Vec<f32>, // (num_abilities + 1) * ABILITY_STATIC_DIM
    pub type_chart: Vec<f32>,       // NUM_TYPES * NUM_TYPES (0.0, 0.5, 1.0, 2.0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum TypeId {
    Normal = 0,
    Fighting = 1,
    Flying = 2,
    Poison = 3,
    Ground = 4,
    Rock = 5,
    Bug = 6,
    Ghost = 7,
    Steel = 8,
    Fire = 9,
    Water = 10,
    Grass = 11,
    Electric = 12,
    Psychic = 13,
    Ice = 14,
    Dragon = 15,
    Dark = 16,
    Fairy = 17,
    Typeless = 18,
}

impl TypeId {
    pub fn from_name(name: &str) -> Self {
        match name.to_ascii_lowercase().as_str() {
            "normal" => Self::Normal,
            "fighting" => Self::Fighting,
            "flying" => Self::Flying,
            "poison" => Self::Poison,
            "ground" => Self::Ground,
            "rock" => Self::Rock,
            "bug" => Self::Bug,
            "ghost" => Self::Ghost,
            "steel" => Self::Steel,
            "fire" => Self::Fire,
            "water" => Self::Water,
            "grass" => Self::Grass,
            "electric" => Self::Electric,
            "psychic" => Self::Psychic,
            "ice" => Self::Ice,
            "dragon" => Self::Dragon,
            "dark" => Self::Dark,
            "fairy" => Self::Fairy,
            _ => Self::Typeless,
        }
    }

    pub fn index(self) -> Option<usize> {
        let idx = self as usize;
        if idx < NUM_TYPES {
            Some(idx)
        } else {
            None
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "Normal",
            Self::Fighting => "Fighting",
            Self::Flying => "Flying",
            Self::Poison => "Poison",
            Self::Ground => "Ground",
            Self::Rock => "Rock",
            Self::Bug => "Bug",
            Self::Ghost => "Ghost",
            Self::Steel => "Steel",
            Self::Fire => "Fire",
            Self::Water => "Water",
            Self::Grass => "Grass",
            Self::Electric => "Electric",
            Self::Psychic => "Psychic",
            Self::Ice => "Ice",
            Self::Dragon => "Dragon",
            Self::Dark => "Dark",
            Self::Fairy => "Fairy",
            Self::Typeless => "Typeless",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MoveCategory {
    Physical = 0,
    Special = 1,
    Status = 2,
}

impl MoveCategory {
    pub fn from_name(s: &str) -> Self {
        match s {
            "Physical" => Self::Physical,
            "Special" => Self::Special,
            _ => Self::Status,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SupportStatus {
    /// Data-driven only (zero custom Showdown callbacks and no core_ref).
    Generic,
    /// Explicitly implemented in pokax battle engine.
    Implemented,
    /// Not yet implemented: reported honestly, never silently approximated.
    Unsupported,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SupportSummary {
    pub format_id: String,
    pub total_moves: usize,
    pub supported_moves: usize,
    pub generic_moves: usize,
    pub implemented_moves: usize,
    pub unsupported_moves: Vec<String>,
    pub total_items: usize,
    pub supported_items: usize,
    pub unsupported_items: Vec<String>,
    pub total_abilities: usize,
    pub supported_abilities: usize,
    pub unsupported_abilities: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct SpeciesData {
    pub idx: u16, // 1-based in embeddings (0 = unknown)
    /// Publicly visible species index (maps `greninjabond` -> `greninja`, `rockruffdusk` -> `rockruff`).
    pub public_species_idx: usize,
    pub id: String,
    pub name: String,
    pub base_species: String,
    pub types: [TypeId; 2],
    pub has_second_type: bool,
    pub base_stats: [u16; 6], // hp, atk, def, spa, spd, spe
    pub abilities: Vec<String>,
    ability_slots: HashMap<String, String>,
    pub restricted: bool,
    pub weight_kg: f32,
    pub is_mega: bool,
    pub battle_only: Option<String>,
    pub required_item: Option<String>,
    pub gender: String,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BoostsDelta {
    pub values: [i8; 7], // atk, def, spa, spd, spe, acc, eva
}

impl BoostsDelta {
    pub fn is_empty(&self) -> bool {
        self.values.iter().all(|&v| v == 0)
    }
}

#[derive(Clone, Debug)]
pub struct SecondaryEffect {
    pub chance: u8, // 1..=100
    pub status: Option<String>,
    pub volatile_status: Option<String>,
    pub boosts: BoostsDelta,
    pub self_boosts: BoostsDelta,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MultiHit {
    Single,
    Fixed(u8),
    Range(u8, u8),
}

#[derive(Clone, Debug)]
pub struct MoveData {
    pub(crate) rule: crate::dispatch::MoveRule,
    pub idx: u16, // 1-based (0 = unknown)
    pub id: String,
    pub name: String,
    pub move_type: TypeId,
    pub category: MoveCategory,
    pub base_power: u16,
    pub accuracy: u16, // 0 = always hits (true)
    pub pp: u8,
    pub no_pp_boosts: bool,
    pub priority: i8,
    pub crit_ratio: u8,
    pub will_crit: bool,
    pub target: String,
    pub drain: Option<(u8, u8)>,
    pub recoil: Option<(u8, u8)>,
    pub heal: Option<(u8, u8)>,
    pub multihit: MultiHit,
    pub status: Option<String>,
    pub volatile_status: Option<String>,
    pub weather: Option<String>,
    pub terrain: Option<String>,
    pub side_condition: Option<String>,
    pub pseudo_weather: Option<String>,
    pub self_switch: bool,
    pub boosts: BoostsDelta,
    pub self_boosts: BoostsDelta,
    pub self_boost_always: BoostsDelta,
    pub secondaries: Vec<SecondaryEffect>,
    pub contact: bool,
    pub protectable: bool,
    pub sound: bool,
    pub pulse: bool,
    pub powder: bool,
    pub defrost: bool,
    pub slicing: bool,
    pub punching: bool,
    pub biting: bool,
    pub bullet: bool,
    pub recharge: bool,
    pub locked_move: bool,
    pub force_switch: bool,
    pub ohko: Option<String>,
    pub gravity_blocked: bool,
    pub heal_flag: bool,
    pub bypass_sub: bool,
    pub fail_encore: bool,
    pub reflectable: bool,
    pub charge: bool,
    pub future_move: bool,
    pub fail_copycat: bool,
    pub no_sleep_talk: bool,
    pub fail_instruct: bool,
    pub sleep_usable: bool,
    pub calls_move: bool,
    pub breaks_protect: bool,
    pub cant_use_twice: bool,
    pub minimize_boost: bool,
    pub wind: bool,
    pub multi_accuracy: bool,
    pub ignore_immunity_false: bool,
    pub ignore_defensive: bool,
    pub override_defensive_stat: Option<u8>,
    pub override_offensive_stat: Option<u8>,
    pub callbacks: Vec<String>,
    pub core_ref: bool,
    pub support: SupportStatus,
    /// Precomputed static observation feature vector for `encode_move_slot_into` (slot `[1]` = PP ratio filled dynamically).
    pub encoded_feat: [f32; 12],
    /// Precomputed `crate::engine::move_triggers_pressure(&id, &target)`.
    pub triggers_pressure: bool,
}

#[derive(Clone, Debug)]
pub struct ItemData {
    pub(crate) rule: crate::dispatch::ItemRule,
    pub idx: u16,
    pub id: String,
    pub name: String,
    pub is_mega_stone: bool,
    pub is_berry: bool,
    pub ignore_klutz: bool,
    pub fling_power: u16,
    pub fling_status: Option<String>,
    pub fling_flinch: bool,
    pub callbacks: Vec<String>,
    pub core_ref: bool,
    pub support: SupportStatus,
}

#[derive(Clone, Debug)]
pub struct AbilityData {
    pub(crate) rule: crate::dispatch::AbilityRule,
    pub idx: u16,
    pub id: String,
    pub name: String,
    pub breakable: bool,
    pub cant_suppress: bool,
    pub fail_roleplay: bool,
    pub fail_skill_swap: bool,
    pub no_entrain: bool,
    pub no_trace: bool,
    pub no_transform: bool,
    pub callbacks: Vec<String>,
    pub core_ref: bool,
    pub support: SupportStatus,
}

#[derive(Clone, Copy, Debug)]
pub struct NatureData {
    pub plus: Option<usize>,  // 1..=5 (atk..spe)
    pub minus: Option<usize>, // 1..=5
}

#[derive(Clone, Debug)]
pub struct TeamSet {
    pub name: String,
    pub species: String,
    pub item: String,
    pub ability: String,
    pub moves: Vec<String>,
    pub nature: String,
    pub evs: [u8; 6], // Stat Points (0..=32) in Champions, EVs (0..=252) in mainline
    pub ivs: [u8; 6],
    pub gender: String,
    pub level: u8,
}

pub struct Dex {
    pub format_id: String,
    pub format_name: String,
    pub showdown_commit: String,
    pub species: Vec<SpeciesData>,
    pub species_by_id: HashMap<String, usize>,
    pub moves: Vec<MoveData>,
    /// Hot move restrictions, one byte per move, indexed by MoveSlot::move_idx.
    pub(crate) move_restrictions: Vec<u8>,
    pub moves_by_id: HashMap<String, usize>,
    pub items: Vec<ItemData>,
    pub items_by_id: HashMap<String, usize>,
    pub abilities: Vec<AbilityData>,
    pub abilities_by_id: HashMap<String, usize>,
    pub natures: HashMap<String, NatureData>,
    /// `type_chart[attack_type][defense_type]`: 0 = immune, 1 = 0.5x, 2 = 1x, 4 = 2x
    pub type_chart: [[u8; NUM_TYPES]; NUM_TYPES],
    /// Mega lookup: `(base_species_id, item_id) -> mega_species_idx`
    pub mega_table: HashMap<(String, String), usize>,
    /// Skip hash lookups for items absent from all Mega mappings.
    mega_candidates: Vec<bool>,
    /// Zero-allocation mega lookup: `(species_idx, item_idx) -> mega_species_idx`
    pub mega_by_idx: HashMap<(usize, usize), usize>,
    /// Cached index of `struggle` move for zero-hash hot-path access.
    pub struggle_move_idx: usize,
    pub learnsets: HashMap<String, Vec<String>>,
}

#[inline]
fn is_canonical_id(s: &str) -> bool {
    s.bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
}

pub fn to_id(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn stat_index_non_hp(name: &str) -> Option<usize> {
    match name {
        "atk" => Some(1),
        "def" => Some(2),
        "spa" => Some(3),
        "spd" => Some(4),
        "spe" => Some(5),
        _ => None,
    }
}

fn parse_boosts(v: Option<&serde_json::Value>) -> BoostsDelta {
    let mut b = BoostsDelta::default();
    if let Some(obj) = v.and_then(|x| x.as_object()) {
        for (k, val) in obj {
            let delta = val.as_i64().unwrap_or(0) as i8;
            match k.as_str() {
                "atk" => b.values[0] = delta,
                "def" => b.values[1] = delta,
                "spa" => b.values[2] = delta,
                "spd" => b.values[3] = delta,
                "spe" => b.values[4] = delta,
                "accuracy" => b.values[5] = delta,
                "evasion" => b.values[6] = delta,
                _ => {}
            }
        }
    }
    b
}

/// Moves with custom Showdown callbacks that are genuinely implemented in `engine.rs` (M1).
/// Every entry here is strictly audited against `rust/src/engine.rs` (zero inflated claims).
pub fn is_implemented_move(id: &str) -> bool {
    matches!(
        id,
        "protect"
            | "detect"
            | "substitute"
            | "stealthrock"
            | "spikes"
            | "toxicspikes"
            | "stickyweb"
            | "rapidspin"
            | "defog"
            | "reflect"
            | "lightscreen"
            | "auroraveil"
            | "tailwind"
            | "trickroom"
            | "sunnyday"
            | "raindance"
            | "sandstorm"
            | "snowscape"
            | "electricterrain"
            | "grassyterrain"
            | "mistyterrain"
            | "psychicterrain"
            | "uturn"
            | "voltswitch"
            | "flipturn"
            | "partingshot"
            | "facade"
            | "bodypress"
            | "psyshock"
            | "psystrike"
            | "secretsword"
            | "foulplay"
            | "knockoff"
            | "closecombat"
            | "dracometeor"
            | "overheat"
            | "leafstorm"
            | "makeitrain"
            | "superpower"
            | "headlongrush"
            | "recover"
            | "roost"
            | "softboiled"
            | "slackoff"
            | "moonlight"
            | "morningsun"
            | "synthesis"
            | "rest"
            | "taunt"
            | "leechseed"
            | "willowisp"
            | "thunderwave"
            | "toxic"
            | "spore"
            | "sleeppowder"
            | "hypnosis"
            | "fakeout"
            | "grassyglide"
            | "seismictoss"
            | "nightshade"
            | "struggle"
            | "sacredsword"
            | "darkestlariat"
            | "chipaway"
            | "venoshock"
            | "hex"
            | "acrobatics"
            | "lowkick"
            | "grassknot"
            | "saltcure"
            | "freezedry"
            // M2.4: Weather / Terrain / Stat / Conditional Variable-BP Moves
            | "blizzard"
            | "thunder"
            | "hurricane"
            | "weatherball"
            | "terrainpulse"
            | "expandingforce"
            | "risingvoltage"
            | "eruption"
            | "waterspout"
            | "dragonenergy"
            | "flail"
            | "reversal"
            | "heavyslam"
            | "heatcrash"
            | "gyroball"
            | "electroball"
            | "storedpower"
            | "powertrip"
            | "barbbarrage"
            | "infernalparade"
            | "crushgrip"
            | "hardpress"
            | "lastrespects"
            | "ragefist"
            | "avalanche"
            | "payback"
            | "assurance"
            | "lashout"
            | "stompingtantrum"
            | "temperflare"
            | "gravapple"
            | "ficklebeam"
            | "watershuriken"
            // M2.4: Priority / Crash / Selfdestruct / Fixed-Damage / Multi-Acc / Special Secondary Moves
            | "suckerpunch"
            | "firstimpression"
            | "upperhand"
            | "feint"
            | "highjumpkick"
            | "axekick"
            | "supercellslam"
            | "steelbeam"
            | "explosion"
            | "selfdestruct"
            | "mistyexplosion"
            | "finalgambit"
            | "superfang"
            | "endeavor"
            | "tripleaxel"
            | "flyingpress"
            | "poltergeist"
            | "fellstinger"
            | "triattack"
            | "direclaw"
            | "alluringvoice"
            | "burningjealousy"
            | "eeriespell"
            | "glaiverush"
            // M2.4: Screen / Terrain / Hazard / Stat-Reset / Item-Steal Damaging Moves
            | "brickbreak"
            | "psychicfangs"
            | "ragingbull"
            | "icespinner"
            | "steelroller"
            | "mortalspin"
            | "ceaselessedge"
            | "stoneaxe"
            | "clearsmog"
            | "thief"
            | "covet"
            | "sparklingaria"
            // M2.4: High-Impact Competitive Status Moves & Volatiles
            | "haze"
            | "tidyup"
            | "growth"
            | "bellydrum"
            | "clangoroussoul"
            | "curse"
            | "focusenergy"
            | "endure"
            | "spikyshield"
            | "kingsshield"
            | "banefulbunker"
            | "painsplit"
            | "strengthsap"
            | "healbell"
            | "yawn"
            | "safeguard"
            | "gravity"
            | "chillyreception"
            | "shedtail"
            | "psychup"
            | "topsyturvy"
            | "trick"
            | "switcheroo"
            | "soak"
            | "magicpowder"
            | "meanlook"
            | "block"
            | "spiritshackle"
            | "jawlock"
            | "charge"
            | "throatchop"
            | "encore"
            | "disable"
            | "wish"
            | "healingwish"
            | "destinybond"
            | "perishsong"
            // Stage 3A: 73 newly implemented Reg M-D moves
            | "acupressure"
            | "afteryou"
            | "allyswitch"
            | "aquaring"
            | "attract"
            | "aurawheel"
            | "batonpass"
            | "beatup"
            | "belch"
            | "bugbite"
            | "burnup"
            | "conversion"
            | "conversion2"
            | "corrosivegas"
            | "courtchange"
            | "doodle"
            | "doubleshock"
            | "dragoncheer"
            | "electrify"
            | "entrainment"
            | "fairylock"
            | "fling"
            | "followme"
            | "forestscurse"
            | "gastroacid"
            | "guardsplit"
            | "guardswap"
            | "healpulse"
            | "helpinghand"
            | "imprison"
            | "ingrain"
            | "instruct"
            | "lastresort"
            | "lockon"
            | "magicroom"
            | "magneticflux"
            | "magnetrise"
            | "minimize"
            | "noretreat"
            | "octolock"
            | "orderup"
            | "pluck"
            | "pollenpuff"
            | "powersplit"
            | "powerswap"
            | "powertrick"
            | "quash"
            | "quickguard"
            | "ragepowder"
            | "recycle"
            | "reflecttype"
            | "revivalblessing"
            | "roleplay"
            | "round"
            | "shellsidearm"
            | "simplebeam"
            | "skillswap"
            | "smackdown"
            | "speedswap"
            | "spite"
            | "spitup"
            | "stockpile"
            | "stuffcheeks"
            | "swallow"
            | "syrupbomb"
            | "teatime"
            | "torment"
            | "transform"
            | "trickortreat"
            | "uproar"
            | "wideguard"
            | "wonderroom"
            | "worryseed"
            // Stage 3B: final 20 Reg M-D moves (520/520 = 100%)
            | "beakblast"
            | "bounce"
            | "comeuppance"
            | "copycat"
            | "counter"
            | "dig"
            | "dive"
            | "electroshot"
            | "fly"
            | "focuspunch"
            | "futuresight"
            | "metalburst"
            | "meteorbeam"
            | "mirrorcoat"
            | "phantomforce"
            | "skyattack"
            | "sleeptalk"
            | "snore"
            | "solarbeam"
            | "solarblade"
    )
}

/// Items with custom Showdown callbacks genuinely implemented in `engine.rs` (M1).
pub fn is_implemented_item(id: &str, is_mega_stone: bool) -> bool {
    if is_mega_stone {
        return true;
    }
    matches!(
        id,
        "leftovers"
            | "blacksludge"
            | "lifeorb"
            | "choiceband"
            | "choicespecs"
            | "choicescarf"
            | "assaultvest"
            | "focussash"
            | "focusband"
            | "heavydutyboots"
            | "rockyhelmet"
            | "expertbelt"
            | "sitrusberry"
            | "oranberry"
            | "lumberry"
            | "cheriberry"
            | "chestoberry"
            | "pechaberry"
            | "rawstberry"
            | "aspearberry"
            | "persimberry"
            | "leppaberry"
            | "occaberry"
            | "passhoberry"
            | "wacanberry"
            | "rindoberry"
            | "yacheberry"
            | "chopleberry"
            | "kebiaberry"
            | "shucaberry"
            | "cobaberry"
            | "payapaberry"
            | "tangaberry"
            | "chartiberry"
            | "kasibberry"
            | "habanberry"
            | "colburberry"
            | "babiriberry"
            | "chilanberry"
            | "roseliberry"
            | "electricseed"
            | "grassyseed"
            | "mistyseed"
            | "psychicseed"
            | "weaknesspolicy"
            | "toxicorb"
            | "flameorb"
            | "covertcloak"
            | "clearamulet"
            | "loadeddice"
            | "lightclay"
            | "heatrock"
            | "damprock"
            | "smoothrock"
            | "icyrock"
            | "terrainextender"
            | "charcoal"
            | "mysticwater"
            | "miracleseed"
            | "magnet"
            | "nevermeltice"
            | "blackbelt"
            | "poisonbarb"
            | "softsand"
            | "sharpbeak"
            | "twistedspoon"
            | "silverpowder"
            | "hardstone"
            | "spelltag"
            | "dragonfang"
            | "blackglasses"
            | "metalcoat"
            | "silkscarf"
            | "fairyfeather"
            | "scopelens"
            | "razorclaw"
            | "leek"
            | "widelens"
            | "zoomlens"
            | "brightpowder"
            | "muscleband"
            | "wiseglasses"
            | "normalgem"
            | "lightball"
            | "metronome"
            | "bigroot"
            | "shellbell"
            | "ironball"
            | "airballoon"
            | "quickclaw"
            | "kingsrock"
            | "shedshell"
            | "whiteherb"
            | "mentalherb"
            | "adrenalineorb"
            | "mirrorherb"
            | "ejectbutton"
            | "redcard"
    )
}

/// Abilities with custom Showdown callbacks genuinely implemented in `engine.rs` (M1).
pub fn is_implemented_ability(id: &str) -> bool {
    matches!(
        id,
        "intimidate"
            | "levitate"
            | "flashfire"
            | "waterabsorb"
            | "voltabsorb"
            | "eartheater"
            | "lightningrod"
            | "stormdrain"
            | "sapsipper"
            | "dryskin"
            | "thickfat"
            | "heatproof"
            | "purifyingsalt"
            | "watercompaction"
            | "specialorder"
            | "drought"
            | "drizzle"
            | "sandstream"
            | "snowwarning"
            | "electricsurge"
            | "grassysurge"
            | "mistysurge"
            | "psychicsurge"
            | "swiftswim"
            | "chlorophyll"
            | "sandrush"
            | "slushrush"
            | "surgesurfer"
            | "technician"
            | "adaptability"
            | "hugepower"
            | "purepower"
            | "guts"
            | "unaware"
            | "sturdy"
            | "multiscale"
            | "shadowshield"
            | "clearbody"
            | "whitesmoke"
            | "fullmetalbody"
            | "hypercutter"
            | "innerfocus"
            | "moldbreaker"
            | "teravolt"
            | "turboblaze"
            | "regenerator"
            | "naturalcure"
            | "magicguard"
            | "overgrow"
            | "blaze"
            | "torrent"
            | "swarm"
            | "sheerforce"
            | "ironfist"
            | "strongjaw"
            | "sharpness"
            | "toughclaws"
            | "reckless"
            | "rockhead"
            | "serenegrace"
            | "skilllink"
            | "prankster"
            | "galewings"
            | "defiant"
            | "competitive"
            | "contrary"
            | "moxie"
            | "speedboost"
            | "roughskin"
            | "ironbarbs"
            | "flamebody"
            | "static"
            | "infiltrator"
            | "scrappy"
            | "mindseye"
            | "stalwart"
            | "battlearmor"
            | "shellarmor"
            | "compoundeyes"
            | "noguard"
            | "tintedlens"
            | "filter"
            | "solidrock"
            | "prismarmor"
            | "furcoat"
            | "icescales"
            | "poisonheal"
            | "immunity"
            | "limber"
            | "insomnia"
            | "vitalspirit"
            | "waterveil"
            | "magmaarmor"
            | "pressure"
            | "download"
            | "goodasgold"
            | "wellbakedbody"
            // M2.3: Champions/Z-A Mega & high-impact Reg M-D abilities
            | "dragonize"
            | "eelevate"
            | "firemane"
            | "megasol"
            | "piercingdrill"
            | "spicyspray"
            | "auraguard"
            | "aerilate"
            | "pixilate"
            | "refrigerate"
            | "liquidvoice"
            | "megalauncher"
            | "punkrock"
            | "transistor"
            | "dragonsmaw"
            | "steelyspirit"
            | "waterbubble"
            | "fluffy"
            | "analytic"
            | "sniper"
            | "superluck"
            | "hustle"
            | "sandforce"
            | "solarpower"
            | "toxicboost"
            | "marvelscale"
            | "quickfeet"
            | "supremeoverlord"
            | "stakeout"
            | "rivalry"
            | "merciless"
            | "unseenfist"
            | "longreach"
            | "fairyaura"
            | "simple"
            | "armortail"
            | "queenlymajesty"
            | "bulletproof"
            | "soundproof"
            | "overcoat"
            | "shielddust"
            | "damp"
            | "cloudnine"
            | "motordrive"
            | "justified"
            | "rattled"
            | "stamina"
            | "weakarmor"
            | "berserk"
            | "thermalexchange"
            | "unburden"
            | "disguise"
            | "iceface"
            | "battlebond"
            | "poisonpoint"
            | "poisontouch"
            | "gooey"
            | "aftermath"
            | "innardsout"
            | "toxicdebris"
            | "seedsower"
            | "sandspit"
            | "screencleaner"
            | "raindish"
            | "icebody"
            | "shedskin"
            | "hydration"
            | "leafguard"
            | "owntempo"
            | "oblivious"
            | "bigpecks"
            | "keeneye"
            | "illuminate"
            | "sweetveil"
            | "aromaveil"
            | "shadowtag"
            | "runaway"
            | "protean"
            | "libero"
            | "mirrorarmor"
            | "opportunist"
            | "synchronize"
            | "unnerve"
            | "gluttony"
            | "cheekpouch"
            | "heavymetal"
            | "lightmetal"
            | "slowstart"
            | "stall"
            | "stickyhold"
            | "suctioncups"
            | "guarddog"
            | "sandveil"
            | "snowcloak"
            | "tangledfeet"
            | "grasspelt"
            | "corrosion"
            | "liquidooze"
            | "angerpoint"
            | "steadfast"
            | "stench"
            | "quickdraw"
            | "supersweetsyrup"
            | "electromorphosis"
            | "embodyaspectcornerstone"
            | "embodyaspecthearthflame"
            | "embodyaspectteal"
            | "parentalbond"
            | "trace"
            | "embodyaspectwellspring"
            // M3 Stage 2: Remaining 40 Reg M-D abilities -> 236/236 (100%)
            | "anticipation"
            | "colorchange"
            | "commander"
            | "costar"
            | "cudchew"
            | "curiousmedicine"
            | "cursedbody"
            | "cutecharm"
            | "effectspore"
            | "emergencyexit"
            | "flowerveil"
            | "forecast"
            | "forewarn"
            | "friendguard"
            | "frisk"
            | "gulpmissile"
            | "harvest"
            | "healer"
            | "hospitality"
            | "hungerswitch"
            | "illusion"
            | "imposter"
            | "klutz"
            | "magicbounce"
            | "magician"
            | "mimicry"
            | "minus"
            | "moody"
            | "mummy"
            | "pickpocket"
            | "pickup"
            | "plus"
            | "receiver"
            | "ripen"
            | "shieldsdown"
            | "stancechange"
            | "symbiosis"
            | "telepathy"
            | "wanderingspirit"
            | "zerotohero"
    )
}

impl Dex {
    pub fn from_json(json_str: &str) -> Result<Self, String> {
        let root: serde_json::Value =
            serde_json::from_str(json_str).map_err(|e| format!("Dex JSON parse error: {e}"))?;

        let fmt = root.get("format").ok_or("missing 'format' key")?;
        let format_id = fmt
            .get("id")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();
        let format_name = fmt
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or(&format_id)
            .to_string();
        let showdown_commit = fmt
            .get("showdownCommit")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        // Type chart
        // In Showdown typechart, damageTaken[attackType]: 0=neutral, 1=super(2x), 2=resist(0.5x), 3=immune(0x)
        let mut type_chart = [[2u8; NUM_TYPES]; NUM_TYPES];
        if let Some(tc) = root.get("typechart").and_then(|v| v.as_object()) {
            for (def_name, taken_val) in tc {
                let def_t = TypeId::from_name(def_name);
                let Some(def_i) = def_t.index() else { continue };
                if let Some(taken) = taken_val.as_object() {
                    for (atk_name, code_v) in taken {
                        let atk_t = TypeId::from_name(atk_name);
                        let Some(atk_i) = atk_t.index() else { continue };
                        let mult = match code_v.as_u64().unwrap_or(0) {
                            1 => 4, // 2x
                            2 => 1, // 0.5x
                            3 => 0, // 0x
                            _ => 2, // 1x
                        };
                        type_chart[atk_i][def_i] = mult;
                    }
                }
            }
        }

        // Natures
        let mut natures = HashMap::new();
        if let Some(nats) = root.get("natures").and_then(|v| v.as_object()) {
            for (nid, nv) in nats {
                let plus = nv
                    .get("plus")
                    .and_then(|x| x.as_str())
                    .and_then(stat_index_non_hp);
                let minus = nv
                    .get("minus")
                    .and_then(|x| x.as_str())
                    .and_then(stat_index_non_hp);
                natures.insert(nid.clone(), NatureData { plus, minus });
            }
        }

        // Species
        let mut species = Vec::new();
        let mut species_by_id = HashMap::new();
        if let Some(arr) = root.get("species").and_then(|v| v.as_array()) {
            for (i, sv) in arr.iter().enumerate() {
                let id = sv["id"].as_str().unwrap_or("").to_string();
                let name = sv["name"].as_str().unwrap_or(&id).to_string();
                let base_species = sv["baseSpecies"].as_str().unwrap_or(&name).to_string();
                let types_arr = sv["types"].as_array();
                let t0 = types_arr
                    .and_then(|a| a.first())
                    .and_then(|v| v.as_str())
                    .map(TypeId::from_name)
                    .unwrap_or(TypeId::Normal);
                let t1_opt = types_arr
                    .and_then(|a| a.get(1))
                    .and_then(|v| v.as_str())
                    .map(TypeId::from_name);
                let bs = &sv["baseStats"];
                let base_stats = [
                    bs["hp"].as_u64().unwrap_or(50) as u16,
                    bs["atk"].as_u64().unwrap_or(50) as u16,
                    bs["def"].as_u64().unwrap_or(50) as u16,
                    bs["spa"].as_u64().unwrap_or(50) as u16,
                    bs["spd"].as_u64().unwrap_or(50) as u16,
                    bs["spe"].as_u64().unwrap_or(50) as u16,
                ];
                let mut abils = Vec::new();
                let mut ability_slots = HashMap::new();
                if let Some(aobj) = sv["abilities"].as_object() {
                    for (slot, v) in aobj {
                        if let Some(aname) = v.as_str() {
                            abils.push(to_id(aname));
                            ability_slots.insert(slot.clone(), to_id(aname));
                        }
                    }
                }
                let weight_kg = sv["weightkg"].as_f64().unwrap_or(10.0) as f32;
                let is_mega = sv["isMega"].as_bool().unwrap_or(false);
                let battle_only = sv["battleOnly"].as_str().map(to_id);
                let required_item = sv["requiredItem"].as_str().map(to_id);
                let gender = sv["gender"].as_str().unwrap_or("").to_string();

                species_by_id.insert(id.clone(), i);
                species.push(SpeciesData {
                    idx: (i + 1) as u16,
                    public_species_idx: i,
                    id,
                    name,
                    base_species: to_id(&base_species),
                    types: [t0, t1_opt.unwrap_or(t0)],
                    has_second_type: t1_opt.is_some(),
                    base_stats,
                    abilities: abils,
                    ability_slots,
                    restricted: sv["tags"].as_array().is_some_and(|tags| {
                        tags.iter()
                            .any(|t| t == "Mythical" || t == "Restricted Legendary")
                    }),
                    weight_kg,
                    is_mega,
                    battle_only,
                    required_item,
                    gender,
                });
            }
        }

        // Moves
        let mut moves = Vec::new();
        let mut moves_by_id = HashMap::new();
        if let Some(arr) = root.get("moves").and_then(|v| v.as_array()) {
            for (i, mv) in arr.iter().enumerate() {
                let id = mv["id"].as_str().unwrap_or("").to_string();
                let name = mv["name"].as_str().unwrap_or(&id).to_string();
                let move_type = TypeId::from_name(mv["type"].as_str().unwrap_or("Normal"));
                let category = MoveCategory::from_name(mv["category"].as_str().unwrap_or("Status"));
                let base_power = mv["basePower"].as_u64().unwrap_or(0) as u16;
                let accuracy = match &mv["accuracy"] {
                    serde_json::Value::Bool(true) => 0,
                    serde_json::Value::Number(n) => n.as_u64().unwrap_or(100) as u16,
                    _ => 0,
                };
                let pp = mv["pp"].as_u64().unwrap_or(5) as u8;
                let no_pp_boosts = mv["noPPBoosts"].as_bool().unwrap_or(false);
                let priority = mv["priority"].as_i64().unwrap_or(0) as i8;
                let crit_ratio = mv["critRatio"].as_u64().unwrap_or(1) as u8;
                let will_crit = mv["willCrit"].as_bool().unwrap_or(false);
                let target = mv["target"].as_str().unwrap_or("normal").to_string();

                let parse_pair = |v: Option<&serde_json::Value>| -> Option<(u8, u8)> {
                    let a = v?.as_array()?;
                    Some((a.first()?.as_u64()? as u8, a.get(1)?.as_u64()? as u8))
                };
                let drain = parse_pair(mv.get("drain"));
                let recoil = parse_pair(mv.get("recoil"));
                let heal = parse_pair(mv.get("heal"));

                let multihit = match mv.get("multihit") {
                    Some(serde_json::Value::Number(n)) => {
                        MultiHit::Fixed(n.as_u64().unwrap_or(1) as u8)
                    }
                    Some(serde_json::Value::Array(a)) if a.len() == 2 => MultiHit::Range(
                        a[0].as_u64().unwrap_or(2) as u8,
                        a[1].as_u64().unwrap_or(5) as u8,
                    ),
                    _ => MultiHit::Single,
                };

                let status = mv.get("status").and_then(|v| v.as_str()).map(String::from);
                let volatile_status = mv
                    .get("volatileStatus")
                    .and_then(|v| v.as_str())
                    .map(String::from);
                let weather = mv.get("weather").and_then(|v| v.as_str()).map(to_id);
                let terrain = mv.get("terrain").and_then(|v| v.as_str()).map(to_id);
                let side_condition = mv.get("sideCondition").and_then(|v| v.as_str()).map(to_id);
                let pseudo_weather = mv.get("pseudoWeather").and_then(|v| v.as_str()).map(to_id);
                let self_switch = mv.get("selfSwitch").is_some();

                let boosts = parse_boosts(mv.get("boosts"));
                let self_boosts = parse_boosts(mv.get("self").and_then(|s| s.get("boosts")));
                let self_boost_always =
                    parse_boosts(mv.get("selfBoost").and_then(|s| s.get("boosts")));
                let locked_move = mv
                    .get("self")
                    .and_then(|s| s.get("volatileStatus"))
                    .and_then(|v| v.as_str())
                    == Some("lockedmove");
                let force_switch = mv
                    .get("forceSwitch")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let ohko = match mv.get("ohko") {
                    Some(serde_json::Value::Bool(true)) => Some("normal".to_string()),
                    Some(serde_json::Value::String(s)) => Some(s.to_ascii_lowercase()),
                    _ => None,
                };

                let parse_sec = |sec: &serde_json::Value| -> Option<SecondaryEffect> {
                    if !sec.is_object() {
                        return None;
                    }
                    Some(SecondaryEffect {
                        chance: sec.get("chance").and_then(|v| v.as_u64()).unwrap_or(100) as u8,
                        status: sec.get("status").and_then(|v| v.as_str()).map(String::from),
                        volatile_status: sec
                            .get("volatileStatus")
                            .and_then(|v| v.as_str())
                            .map(String::from),
                        boosts: parse_boosts(sec.get("boosts")),
                        self_boosts: parse_boosts(sec.get("self").and_then(|s| s.get("boosts"))),
                    })
                };
                let secondaries: Vec<SecondaryEffect> =
                    if let Some(arr) = mv.get("secondaries").and_then(|v| v.as_array()) {
                        arr.iter().filter_map(parse_sec).collect()
                    } else if let Some(sec) = mv.get("secondary").and_then(parse_sec) {
                        vec![sec]
                    } else {
                        Vec::new()
                    };

                let flags = mv.get("flags").and_then(|v| v.as_object());
                let flag = |k: &str| flags.and_then(|f| f.get(k)).is_some();

                let ignore_immunity_false =
                    mv.get("ignoreImmunity") == Some(&serde_json::Value::Bool(false));
                let ignore_defensive = mv
                    .get("ignoreDefensive")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let override_defensive_stat = mv
                    .get("overrideDefensiveStat")
                    .and_then(|v| v.as_str())
                    .and_then(stat_index_non_hp)
                    .map(|x| x as u8);
                let override_offensive_stat = mv
                    .get("overrideOffensiveStat")
                    .and_then(|v| v.as_str())
                    .and_then(stat_index_non_hp)
                    .map(|x| x as u8);

                let callbacks: Vec<String> = mv
                    .get("callbacks")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(String::from))
                            .collect()
                    })
                    .unwrap_or_default();
                let core_ref = mv.get("coreRef").and_then(|v| v.as_bool()).unwrap_or(false);

                let support = if is_implemented_move(&id) {
                    SupportStatus::Implemented
                } else if callbacks.is_empty() && !core_ref {
                    SupportStatus::Generic
                } else {
                    SupportStatus::Unsupported
                };

                moves_by_id.insert(id.clone(), i);
                let contact = flag("contact");
                let protectable = flag("protect");
                let encoded_feat = [
                    1.0,
                    0.0,
                    (base_power as f32 / 150.0).min(2.0),
                    if accuracy == 0 {
                        1.0
                    } else {
                        accuracy as f32 / 100.0
                    },
                    priority as f32 / 5.0,
                    if category == MoveCategory::Physical {
                        1.0
                    } else {
                        0.0
                    },
                    if category == MoveCategory::Special {
                        1.0
                    } else {
                        0.0
                    },
                    if category == MoveCategory::Status {
                        1.0
                    } else {
                        0.0
                    },
                    move_type as u8 as f32 / 18.0,
                    if self_switch { 1.0 } else { 0.0 },
                    if contact { 1.0 } else { 0.0 },
                    if protectable { 1.0 } else { 0.0 },
                ];
                let triggers_pressure = crate::engine::move_triggers_pressure(&id, &target);
                moves.push(MoveData {
                    rule: crate::dispatch::MoveRule::from_id(&id),
                    idx: (i + 1) as u16,
                    id,
                    name,
                    move_type,
                    category,
                    base_power,
                    accuracy,
                    pp,
                    no_pp_boosts,
                    priority,
                    crit_ratio,
                    will_crit,
                    target,
                    drain,
                    recoil,
                    heal,
                    multihit,
                    status,
                    volatile_status,
                    weather,
                    terrain,
                    side_condition,
                    pseudo_weather,
                    self_switch,
                    boosts,
                    self_boosts,
                    self_boost_always,
                    secondaries,
                    contact,
                    protectable,
                    sound: flag("sound"),
                    pulse: flag("pulse"),
                    powder: flag("powder"),
                    defrost: flag("defrost"),
                    slicing: flag("slicing"),
                    punching: flag("punch"),
                    biting: flag("bite"),
                    bullet: flag("bullet"),
                    recharge: flag("recharge"),
                    locked_move,
                    force_switch,
                    ohko,
                    gravity_blocked: flag("gravity"),
                    heal_flag: flag("heal"),
                    bypass_sub: flag("bypasssub"),
                    fail_encore: flag("failencore"),
                    reflectable: flag("reflectable"),
                    charge: flag("charge"),
                    future_move: flag("futuremove"),
                    fail_copycat: flag("failcopycat"),
                    no_sleep_talk: flag("nosleeptalk"),
                    fail_instruct: flag("failinstruct"),
                    sleep_usable: mv
                        .get("sleepUsable")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                    calls_move: mv
                        .get("callsMove")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                    breaks_protect: mv
                        .get("breaksProtect")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                    cant_use_twice: flag("cantusetwice"),
                    minimize_boost: flag("minimize"),
                    wind: flag("wind"),
                    multi_accuracy: mv
                        .get("multiaccuracy")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                    ignore_immunity_false,
                    ignore_defensive,
                    override_defensive_stat,
                    override_offensive_stat,
                    callbacks,
                    core_ref,
                    support,
                    encoded_feat,
                    triggers_pressure,
                });
            }
        }

        // Ensure Struggle exists as a synthetic move if not in learnsets
        if !moves_by_id.contains_key("struggle") {
            let i = moves.len();
            moves_by_id.insert("struggle".to_string(), i);
            moves.push(MoveData {
                rule: crate::dispatch::MoveRule::from_id("struggle"),
                idx: (i + 1) as u16,
                id: "struggle".to_string(),
                name: "Struggle".to_string(),
                move_type: TypeId::Typeless,
                category: MoveCategory::Physical,
                base_power: 50,
                accuracy: 0,
                pp: 1,
                no_pp_boosts: true,
                priority: 0,
                crit_ratio: 1,
                will_crit: false,
                target: "randomNormal".to_string(),
                drain: None,
                recoil: None,
                heal: None,
                multihit: MultiHit::Single,
                status: None,
                volatile_status: None,
                weather: None,
                terrain: None,
                side_condition: None,
                pseudo_weather: None,
                self_switch: false,
                boosts: BoostsDelta::default(),
                self_boosts: BoostsDelta::default(),
                self_boost_always: BoostsDelta::default(),
                secondaries: Vec::new(),
                contact: true,
                protectable: true,
                sound: false,
                pulse: false,
                powder: false,
                defrost: false,
                slicing: false,
                punching: false,
                biting: false,
                bullet: false,
                recharge: false,
                locked_move: false,
                force_switch: false,
                ohko: None,
                gravity_blocked: false,
                heal_flag: false,
                bypass_sub: false,
                fail_encore: false,
                reflectable: false,
                charge: false,
                future_move: false,
                fail_copycat: true,
                no_sleep_talk: true,
                fail_instruct: true,
                sleep_usable: false,
                calls_move: false,
                breaks_protect: false,
                cant_use_twice: false,
                minimize_boost: false,
                wind: false,
                multi_accuracy: false,
                ignore_immunity_false: false,
                ignore_defensive: false,
                override_defensive_stat: None,
                override_offensive_stat: None,
                callbacks: vec![],
                core_ref: false,
                support: SupportStatus::Implemented,
                encoded_feat: [
                    1.0,
                    0.0,
                    (50.0f32 / 150.0).min(2.0),
                    1.0,
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                    TypeId::Typeless as u8 as f32 / 18.0,
                    0.0,
                    1.0,
                    1.0,
                ],
                triggers_pressure: crate::engine::move_triggers_pressure(
                    "struggle",
                    "randomNormal",
                ),
            });
        }

        // Items (modern Showdown stores `megaStone` as a map `{ baseSpecies: megaSpecies }`)
        let mut items = Vec::new();
        let mut items_by_id = HashMap::new();
        let mut mega_table = HashMap::new();
        if let Some(arr) = root.get("items").and_then(|v| v.as_array()) {
            for (i, iv) in arr.iter().enumerate() {
                let id = iv["id"].as_str().unwrap_or("").to_string();
                let name = iv["name"].as_str().unwrap_or(&id).to_string();
                let mut is_mega_stone = false;
                if let Some(ms_obj) = iv.get("megaStone").and_then(|v| v.as_object()) {
                    is_mega_stone = !ms_obj.is_empty();
                    for (base_name, mega_val) in ms_obj {
                        if let Some(mega_name) = mega_val.as_str() {
                            let base_id = to_id(base_name);
                            let mega_id = to_id(mega_name);
                            if let Some(&mega_idx) = species_by_id.get(&mega_id) {
                                mega_table.insert((base_id, id.clone()), mega_idx);
                            }
                        }
                    }
                } else if let (Some(base), Some(mega)) = (
                    iv.get("megaEvolves").and_then(|v| v.as_str()).map(to_id),
                    iv.get("megaStone").and_then(|v| v.as_str()).map(to_id),
                ) {
                    is_mega_stone = true;
                    if let Some(&mega_idx) = species_by_id.get(&mega) {
                        mega_table.insert((base, id.clone()), mega_idx);
                    }
                }
                let is_berry = iv.get("isBerry").and_then(|v| v.as_bool()).unwrap_or(false);
                let fling_obj = iv.get("fling").and_then(|v| v.as_object());
                let fling_power = if is_mega_stone {
                    0
                } else if let Some(fo) = fling_obj {
                    fo.get("basePower").and_then(|v| v.as_u64()).unwrap_or(0) as u16
                } else if is_berry {
                    10
                } else {
                    0
                };
                let fling_status = fling_obj
                    .and_then(|fo| fo.get("status"))
                    .and_then(|v| v.as_str())
                    .map(String::from);
                let fling_flinch = fling_obj
                    .and_then(|fo| fo.get("volatileStatus"))
                    .and_then(|v| v.as_str())
                    == Some("flinch");
                let ignore_klutz = matches!(
                    id.as_str(),
                    "abilityshield"
                        | "machobrace"
                        | "poweranklet"
                        | "powerband"
                        | "powerbelt"
                        | "powerbracer"
                        | "powerlens"
                        | "powerweight"
                );
                let callbacks: Vec<String> = iv
                    .get("callbacks")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(String::from))
                            .collect()
                    })
                    .unwrap_or_default();
                let core_ref = iv.get("coreRef").and_then(|v| v.as_bool()).unwrap_or(false);
                let support = if is_implemented_item(&id, is_mega_stone) {
                    SupportStatus::Implemented
                } else if callbacks.is_empty() && !core_ref {
                    SupportStatus::Generic
                } else {
                    SupportStatus::Unsupported
                };

                items_by_id.insert(id.clone(), i);
                items.push(ItemData {
                    rule: crate::dispatch::ItemRule::from_id(&id),
                    idx: (i + 1) as u16,
                    id,
                    name,
                    is_mega_stone,
                    is_berry,
                    ignore_klutz,
                    fling_power,
                    fling_status,
                    fling_flinch,
                    callbacks,
                    core_ref,
                    support,
                });
            }
        }
        // Also populate mega_table from species.required_item in case Showdown marks it on species
        for (idx, sp) in species.iter().enumerate() {
            if sp.is_mega {
                if let (Some(base), Some(req_item)) = (&sp.battle_only, &sp.required_item) {
                    mega_table
                        .entry((base.clone(), req_item.clone()))
                        .or_insert(idx);
                }
            }
        }
        // Build zero-allocation `(species_idx, item_idx) -> mega_species_idx` map
        let mut mega_candidates = vec![false; items.len()];
        let mut mega_by_idx = HashMap::with_capacity(mega_table.len());
        for ((base_sp_id, item_id), &mega_idx) in &mega_table {
            if let (Some(&sp_i), Some(&it_i)) =
                (species_by_id.get(base_sp_id), items_by_id.get(item_id))
            {
                mega_candidates[it_i] = true;
                mega_by_idx.insert((sp_i, it_i), mega_idx);
            }
        }
        let struggle_move_idx = moves_by_id.get("struggle").copied().unwrap_or(0);
        // Precompute public species indices (maps `greninjabond` -> `greninja`, `rockruffdusk` -> `rockruff`).
        for (i, sp) in species.iter_mut().enumerate() {
            let pub_idx = match sp.id.as_str() {
                "greninjabond" => species_by_id.get("greninja").copied().unwrap_or(i),
                "rockruffdusk" => species_by_id.get("rockruff").copied().unwrap_or(i),
                _ => i,
            };
            sp.public_species_idx = pub_idx;
        }

        // Abilities
        let mut abilities = Vec::new();
        let mut abilities_by_id = HashMap::new();
        if let Some(arr) = root.get("abilities").and_then(|v| v.as_array()) {
            for (i, av) in arr.iter().enumerate() {
                let id = av["id"].as_str().unwrap_or("").to_string();
                let name = av["name"].as_str().unwrap_or(&id).to_string();
                let callbacks: Vec<String> = av
                    .get("callbacks")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(String::from))
                            .collect()
                    })
                    .unwrap_or_default();
                let core_ref = av.get("coreRef").and_then(|v| v.as_bool()).unwrap_or(false);
                let support = if is_implemented_ability(&id) {
                    SupportStatus::Implemented
                } else if callbacks.is_empty() && !core_ref {
                    SupportStatus::Generic
                } else {
                    SupportStatus::Unsupported
                };

                let aflags = av.get("flags").and_then(|v| v.as_object());
                let aflag = |k: &str| {
                    aflags
                        .and_then(|o| o.get(k))
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0)
                        != 0
                };
                abilities_by_id.insert(id.clone(), i);
                abilities.push(AbilityData {
                    rule: crate::dispatch::AbilityRule::from_id(&id),
                    idx: (i + 1) as u16,
                    id,
                    name,
                    breakable: aflag("breakable"),
                    cant_suppress: aflag("cantsuppress"),
                    fail_roleplay: aflag("failroleplay"),
                    fail_skill_swap: aflag("failskillswap"),
                    no_entrain: aflag("noentrain"),
                    no_trace: aflag("notrace"),
                    no_transform: aflag("notransform"),
                    callbacks,
                    core_ref,
                    support,
                });
            }
        }

        // Learnsets
        let mut learnsets = HashMap::new();
        if let Some(ls) = root.get("learnsets").and_then(|v| v.as_object()) {
            for (sp_id, mv_arr) in ls {
                if let Some(a) = mv_arr.as_array() {
                    learnsets.insert(
                        sp_id.clone(),
                        a.iter()
                            .filter_map(|x| x.as_str().map(String::from))
                            .collect(),
                    );
                }
            }
        }

        Ok(Self {
            format_id,
            format_name,
            showdown_commit,
            species,
            species_by_id,
            move_restrictions: moves
                .iter()
                .map(crate::dispatch::restriction_flags)
                .collect(),
            moves,
            moves_by_id,
            items,
            items_by_id,
            abilities,
            abilities_by_id,
            natures,
            type_chart,
            mega_table,
            mega_candidates,
            mega_by_idx,
            struggle_move_idx,
            learnsets,
        })
    }

    #[inline]
    pub fn species_idx(&self, id: &str) -> Option<usize> {
        if id.is_empty() {
            return None;
        }
        if is_canonical_id(id) {
            self.species_by_id.get(id).copied()
        } else {
            self.species_by_id.get(&to_id(id)).copied()
        }
    }

    #[inline]
    pub fn move_idx(&self, id: &str) -> Option<usize> {
        if id.is_empty() {
            return None;
        }
        if is_canonical_id(id) {
            self.moves_by_id.get(id).copied()
        } else {
            self.moves_by_id.get(&to_id(id)).copied()
        }
    }

    #[inline]
    pub fn item_idx(&self, id: &str) -> Option<usize> {
        if id.is_empty() {
            return None;
        }
        if is_canonical_id(id) {
            self.items_by_id.get(id).copied()
        } else {
            let key = to_id(id);
            if key.is_empty() {
                return None;
            }
            self.items_by_id.get(&key).copied()
        }
    }

    #[inline]
    pub fn ability_idx(&self, id: &str) -> Option<usize> {
        if id.is_empty() {
            return None;
        }
        if is_canonical_id(id) {
            self.abilities_by_id.get(id).copied()
        } else {
            let key = to_id(id);
            if key.is_empty() {
                return None;
            }
            self.abilities_by_id.get(&key).copied()
        }
    }

    /// Zero-allocation mega evolution target lookup by `(species_idx, item_idx)`.
    #[inline]
    pub fn mega_target(&self, species_idx: usize, item_idx: usize) -> Option<usize> {
        if !self.mega_candidates.get(item_idx).copied().unwrap_or(false) {
            return None;
        }
        self.mega_by_idx.get(&(species_idx, item_idx)).copied()
    }

    /// Zero-allocation check whether `item_idx` is a Mega Stone belonging to `base_species_idx`
    /// (matching either the pre-Mega form or the post-Mega target species, e.g. `Floette-Mega` + `Floettite`).
    #[inline]
    pub fn is_own_mega_stone(&self, base_species_idx: usize, item_idx: usize) -> bool {
        if self.mega_by_idx.contains_key(&(base_species_idx, item_idx)) {
            return true;
        }
        if self
            .mega_by_idx
            .iter()
            .any(|(&(_, it), &target)| it == item_idx && target == base_species_idx)
        {
            return true;
        }
        let base_sp = &self.species[base_species_idx].base_species;
        self.species_by_id
            .get(base_sp)
            .is_some_and(|&bi| self.mega_by_idx.contains_key(&(bi, item_idx)))
    }

    /// Type effectiveness exponent in log2 units (None = immune, Some(-2..=+2)).
    pub fn type_effectiveness(
        &self,
        atk: TypeId,
        def_types: [TypeId; 2],
        has_second: bool,
    ) -> Option<i8> {
        let Some(ai) = atk.index() else {
            return Some(0);
        };
        let mut exp: i8 = 0;
        let check = |def: TypeId| -> Option<i8> {
            let Some(di) = def.index() else {
                return Some(0);
            };
            match self.type_chart[ai][di] {
                0 => None,
                1 => Some(-1),
                4 => Some(1),
                _ => Some(0),
            }
        };
        exp += check(def_types[0])?;
        if has_second && def_types[1] != def_types[0] {
            exp += check(def_types[1])?;
        }
        Some(exp)
    }

    /// Honest coverage report over the loaded format (zero hidden skips).
    pub fn support_report(&self) -> SupportSummary {
        let mut generic_moves = 0;
        let mut implemented_moves = 0;
        let mut unsupported_moves = Vec::new();
        for m in &self.moves {
            if m.id == "struggle" {
                continue;
            }
            match m.support {
                SupportStatus::Generic => generic_moves += 1,
                SupportStatus::Implemented => implemented_moves += 1,
                SupportStatus::Unsupported => unsupported_moves.push(m.id.clone()),
            }
        }
        let mut supported_items = 0;
        let mut unsupported_items = Vec::new();
        for it in &self.items {
            if it.support == SupportStatus::Unsupported {
                unsupported_items.push(it.id.clone());
            } else {
                supported_items += 1;
            }
        }
        let mut supported_abilities = 0;
        let mut unsupported_abilities = Vec::new();
        for ab in &self.abilities {
            if ab.support == SupportStatus::Unsupported {
                unsupported_abilities.push(ab.id.clone());
            } else {
                supported_abilities += 1;
            }
        }
        let total_moves = generic_moves + implemented_moves + unsupported_moves.len();
        SupportSummary {
            format_id: self.format_id.clone(),
            total_moves,
            supported_moves: generic_moves + implemented_moves,
            generic_moves,
            implemented_moves,
            unsupported_moves,
            total_items: self.items.len(),
            supported_items,
            unsupported_items,
            total_abilities: self.abilities.len(),
            supported_abilities,
            unsupported_abilities,
        }
    }

    /// Parse Showdown packed team (`Species|Nick|Item|Ability|Moves|Nature|EVs|Gender|IVs|Shiny|Level|...]`
    /// separated by `]`) OR standard Poképaste export text.
    pub fn parse_team(&self, text: &str, default_level: u8) -> Result<Vec<TeamSet>, String> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err("empty team string".to_string());
        }
        if !trimmed.contains('\n') && trimmed.contains('|') {
            self.parse_packed_team(trimmed, default_level)
        } else {
            self.parse_export_team(trimmed, default_level)
        }
    }

    fn parse_packed_team(&self, packed: &str, default_level: u8) -> Result<Vec<TeamSet>, String> {
        let mut sets = Vec::new();
        for entry in packed.split(']') {
            if entry.trim().is_empty() {
                continue;
            }
            let fields: Vec<&str> = entry.split('|').collect();
            let name = fields.first().copied().unwrap_or("").trim().to_string();
            let species_raw = fields.get(1).copied().unwrap_or("").trim();
            let species = if species_raw.is_empty() {
                to_id(&name)
            } else {
                to_id(species_raw)
            };
            let item = to_id(fields.get(2).copied().unwrap_or(""));
            let ability_raw = fields.get(3).copied().unwrap_or("").trim();
            let ability = if ability_raw.is_empty() {
                self.species_idx(&species)
                    .and_then(|idx| self.species[idx].abilities.first().cloned())
                    .unwrap_or_default()
            } else {
                // Showdown packed format allows "0", "1", "H" slot codes
                match ability_raw {
                    "0" | "1" | "H" | "S" => self
                        .species_idx(&species)
                        .and_then(|idx| self.species[idx].ability_slots.get(ability_raw))
                        .cloned()
                        .unwrap_or_default(),
                    _ => to_id(ability_raw),
                }
            };
            let moves: Vec<String> = fields
                .get(4)
                .copied()
                .unwrap_or("")
                .split(',')
                .map(to_id)
                .filter(|m| !m.is_empty())
                .collect();
            let nature_raw = fields.get(5).copied().unwrap_or("").trim();
            let nature = if nature_raw.is_empty() {
                "serious".to_string()
            } else {
                to_id(nature_raw)
            };
            let mut evs = [0u8; 6];
            if let Some(ev_str) = fields.get(6) {
                for (i, part) in ev_str.split(',').enumerate() {
                    if i >= 6 {
                        return Err("too many SP fields".into());
                    }
                    if !part.trim().is_empty() {
                        evs[i] = part
                            .trim()
                            .parse()
                            .map_err(|_| format!("invalid SP: {part}"))?;
                    }
                }
            }
            let gender = fields.get(7).copied().unwrap_or("").trim().to_string();
            let mut ivs = [31u8; 6];
            if let Some(iv_str) = fields.get(8) {
                for (i, part) in iv_str.split(',').enumerate() {
                    if i >= 6 {
                        return Err("too many IV fields".into());
                    }
                    if !part.trim().is_empty() {
                        ivs[i] = part
                            .trim()
                            .parse()
                            .map_err(|_| format!("invalid IV: {part}"))?;
                    }
                }
            }
            let level = fields
                .get(10)
                .and_then(|s| s.trim().parse::<u8>().ok())
                .unwrap_or(default_level);

            sets.push(TeamSet {
                name: if name.is_empty() {
                    species.clone()
                } else {
                    name
                },
                species,
                item,
                ability,
                moves,
                nature,
                evs,
                ivs,
                gender,
                level,
            });
        }
        Ok(sets)
    }

    fn parse_export_team(&self, text: &str, default_level: u8) -> Result<Vec<TeamSet>, String> {
        let mut sets = Vec::new();
        // str::lines handles both LF and CRLF exports, including mixed checkouts.
        let lines: Vec<_> = text.lines().map(str::trim).collect();
        for lines in lines.split(|line| line.is_empty()) {
            if lines.is_empty() {
                continue;
            }
            let first = lines[0];
            let (left, item_part) = match first.split_once('@') {
                Some((l, r)) => (l.trim(), to_id(r)),
                None => (first.trim(), String::new()),
            };
            // Strip optional gender "(M)" / "(F)" and nickname "Nick (Species)"
            let mut gender = String::new();
            let mut clean_left = left.to_string();
            if clean_left.ends_with("(M)") {
                gender = "M".to_string();
                clean_left = clean_left[..clean_left.len() - 3].trim().to_string();
            } else if clean_left.ends_with("(F)") {
                gender = "F".to_string();
                clean_left = clean_left[..clean_left.len() - 3].trim().to_string();
            }
            let species =
                if let (Some(lp), Some(rp)) = (clean_left.rfind('('), clean_left.rfind(')')) {
                    if rp > lp {
                        to_id(&clean_left[lp + 1..rp])
                    } else {
                        to_id(&clean_left)
                    }
                } else {
                    to_id(&clean_left)
                };

            let mut ability = String::new();
            let mut nature = "serious".to_string();
            let mut evs = [0u8; 6];
            let mut ivs = [31u8; 6];
            let mut level = default_level;
            let mut moves = Vec::new();

            for &line in &lines[1..] {
                if let Some(rest) = line.strip_prefix("Ability:") {
                    ability = to_id(rest);
                } else if let Some(rest) = line.strip_prefix("Level:") {
                    if let Ok(lv) = rest.trim().parse::<u8>() {
                        level = lv;
                    }
                } else if let Some(rest) = line.strip_prefix("EVs:") {
                    Self::parse_stat_line(rest, &mut evs)?;
                } else if let Some(rest) = line.strip_prefix("SPs:") {
                    Self::parse_stat_line(rest, &mut evs)?;
                } else if let Some(rest) = line.strip_prefix("IVs:") {
                    Self::parse_stat_line(rest, &mut ivs)?;
                } else if let Some(rest) = line.strip_suffix("Nature") {
                    nature = to_id(rest);
                } else if let Some(rest) = line.strip_prefix('-') {
                    moves.push(to_id(rest));
                }
            }
            if ability.is_empty() {
                ability = self
                    .species_idx(&species)
                    .and_then(|idx| self.species[idx].abilities.first().cloned())
                    .unwrap_or_default();
            }
            sets.push(TeamSet {
                name: clean_left
                    .rsplit_once('(')
                    .map_or(clean_left.as_str(), |(nick, _)| nick.trim())
                    .to_string(),
                species,
                item: item_part,
                ability,
                moves,
                nature,
                evs,
                ivs,
                gender,
                level,
            });
        }
        Ok(sets)
    }

    /// Build static attribute feature tables aligned 1:1 with `pokemon_ids` and `move_ids`.
    /// Row `0` is always zero-filled (`unknown / pad`); row `i + 1` corresponds to `dex.* [i]`.
    pub fn static_feature_tables(&self) -> DexStaticFeatureTables {
        let num_species = self.species.len();
        let num_moves = self.moves.len();
        let num_items = self.items.len();
        let num_abilities = self.abilities.len();

        let mut can_mega = vec![false; num_species];
        for &(sp_i, _) in self.mega_by_idx.keys() {
            if sp_i < num_species {
                can_mega[sp_i] = true;
            }
        }

        let mut species_features = vec![0.0f32; (num_species + 1) * SPECIES_STATIC_DIM];
        for (i, sp) in self.species.iter().enumerate() {
            let row = (i + 1) * SPECIES_STATIC_DIM;
            for (s, &bs) in sp.base_stats.iter().enumerate() {
                species_features[row + s] = (bs as f32 / 255.0).min(1.5);
            }
            if let Some(t0) = sp.types[0].index() {
                species_features[row + 6 + t0] = 1.0;
            }
            if sp.has_second_type {
                if let Some(t1) = sp.types[1].index() {
                    species_features[row + 6 + t1] = 1.0;
                }
            }
            species_features[row + 24] = (1.0 + sp.weight_kg.max(0.0)).ln() / 7.0;
            species_features[row + 25] = if sp.is_mega { 1.0 } else { 0.0 };
            species_features[row + 26] = if can_mega[i] { 1.0 } else { 0.0 };
        }

        let mut move_features = vec![0.0f32; (num_moves + 1) * MOVE_STATIC_DIM];
        for (i, mv) in self.moves.iter().enumerate() {
            let row = (i + 1) * MOVE_STATIC_DIM;
            if let Some(ti) = mv.move_type.index() {
                move_features[row + ti] = 1.0;
            }
            let cat_i = match mv.category {
                MoveCategory::Physical => 0,
                MoveCategory::Special => 1,
                MoveCategory::Status => 2,
            };
            move_features[row + 18 + cat_i] = 1.0;
            move_features[row + 21] = (mv.base_power as f32 / 150.0).min(2.0);
            move_features[row + 22] = if mv.accuracy == 0 {
                1.0
            } else {
                mv.accuracy as f32 / 100.0
            };
            move_features[row + 23] = if mv.accuracy == 0 { 1.0 } else { 0.0 };
            move_features[row + 24] = (mv.priority as f32 / 6.0).clamp(-1.0, 1.0);
            move_features[row + 25] = (mv.pp as f32 / 20.0).min(2.0);
            move_features[row + 26] = if mv.will_crit {
                1.0
            } else {
                (mv.crit_ratio.saturating_sub(1) as f32 / 3.0).min(1.0)
            };
            move_features[row + 27] = if mv.will_crit { 1.0 } else { 0.0 };
            move_features[row + 28] = match mv.multihit {
                MultiHit::Single => 0.0,
                MultiHit::Fixed(_) => 0.5,
                MultiHit::Range(_, _) => 1.0,
            };
            move_features[row + 29] = if mv.contact { 1.0 } else { 0.0 };
            move_features[row + 30] = if mv.protectable { 1.0 } else { 0.0 };
            move_features[row + 31] = if mv.reflectable { 1.0 } else { 0.0 };
            move_features[row + 32] = if mv.sound { 1.0 } else { 0.0 };
            move_features[row + 33] = if mv.bullet { 1.0 } else { 0.0 };
            move_features[row + 34] = if mv.powder { 1.0 } else { 0.0 };
            move_features[row + 35] = if mv.slicing { 1.0 } else { 0.0 };
            move_features[row + 36] = if mv.punching { 1.0 } else { 0.0 };
            move_features[row + 37] = if mv.biting { 1.0 } else { 0.0 };
            move_features[row + 38] = if mv.pulse { 1.0 } else { 0.0 };
            move_features[row + 39] = if mv.drain.is_some() { 1.0 } else { 0.0 };
            move_features[row + 40] = if mv.recoil.is_some() { 1.0 } else { 0.0 };
            move_features[row + 41] = if mv.heal.is_some() || mv.heal_flag {
                1.0
            } else {
                0.0
            };
            move_features[row + 42] = if mv.self_switch { 1.0 } else { 0.0 };
            move_features[row + 43] = if mv.force_switch { 1.0 } else { 0.0 };
            move_features[row + 44] = if mv.status.is_some() || mv.volatile_status.is_some() {
                1.0
            } else {
                0.0
            };
            move_features[row + 45] = if mv.weather.is_some()
                || mv.terrain.is_some()
                || mv.pseudo_weather.is_some()
                || mv.side_condition.is_some()
            {
                1.0
            } else {
                0.0
            };
            move_features[row + 46] = if !mv.boosts.is_empty()
                || !mv.self_boosts.is_empty()
                || !mv.self_boost_always.is_empty()
            {
                1.0
            } else {
                0.0
            };
            move_features[row + 47] = if !mv.secondaries.is_empty() { 1.0 } else { 0.0 };
        }

        let mut item_features = vec![0.0f32; (num_items + 1) * ITEM_STATIC_DIM];
        for (i, it) in self.items.iter().enumerate() {
            let row = (i + 1) * ITEM_STATIC_DIM;
            item_features[row] = if it.is_mega_stone { 1.0 } else { 0.0 };
            item_features[row + 1] = if it.is_berry { 1.0 } else { 0.0 };
            item_features[row + 2] = (it.fling_power as f32 / 130.0).min(1.5);
            item_features[row + 3] = if it.fling_status.is_some() || it.fling_flinch {
                1.0
            } else {
                0.0
            };
            item_features[row + 4] = if it.ignore_klutz { 1.0 } else { 0.0 };
        }

        let mut ability_features = vec![0.0f32; (num_abilities + 1) * ABILITY_STATIC_DIM];
        for (i, ab) in self.abilities.iter().enumerate() {
            let row = (i + 1) * ABILITY_STATIC_DIM;
            ability_features[row] = if ab.breakable { 1.0 } else { 0.0 };
            ability_features[row + 1] = if ab.cant_suppress { 1.0 } else { 0.0 };
            ability_features[row + 2] = if ab.no_trace { 1.0 } else { 0.0 };
            ability_features[row + 3] = if ab.fail_skill_swap { 1.0 } else { 0.0 };
        }

        let mut type_chart = vec![1.0f32; NUM_TYPES * NUM_TYPES];
        for atk in 0..NUM_TYPES {
            for def in 0..NUM_TYPES {
                type_chart[atk * NUM_TYPES + def] = match self.type_chart[atk][def] {
                    0 => 0.0,
                    1 => 0.5,
                    4 => 2.0,
                    _ => 1.0,
                };
            }
        }

        DexStaticFeatureTables {
            num_species,
            num_moves,
            num_items,
            num_abilities,
            species_features,
            move_features,
            item_features,
            ability_features,
            type_chart,
        }
    }

    fn parse_stat_line(rest: &str, out: &mut [u8; 6]) -> Result<(), String> {
        for chunk in rest.split('/') {
            let parts: Vec<_> = chunk.split_whitespace().collect();
            let [value, stat] = parts.as_slice() else {
                return Err(format!("invalid stat: {chunk}"));
            };
            let idx = ["hp", "atk", "def", "spa", "spd", "spe"]
                .iter()
                .position(|name| name.eq_ignore_ascii_case(stat))
                .ok_or_else(|| format!("unknown stat: {stat}"))?;
            out[idx] = value
                .parse()
                .map_err(|_| format!("invalid stat value: {value}"))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_team_preserves_members_across_line_endings() {
        let dex = Dex::from_json(include_str!("../tests/fixtures/mini_regmd_dex.json")).unwrap();
        for separator in ["\n\n", "\r\n\r\n", "\r\n \n"] {
            let team = format!("Charizard\r\n- Roost{separator}Heatran\n- Flash Cannon");
            let sets = dex.parse_team(&team, 50).unwrap();
            assert_eq!(sets.len(), 2);
            assert_eq!(sets[0].moves, ["roost"]);
            assert_eq!(sets[1].species, "heatran");
            assert_eq!(sets[1].moves, ["flashcannon"]);
        }
    }

    #[test]
    fn static_feature_tables_align_with_entity_ids_and_zero_pad_row_0() {
        let json = include_str!("../tests/fixtures/mini_regmd_dex.json");
        let dex = Dex::from_json(json).expect("valid mini_regmd_dex.json");
        let t = dex.static_feature_tables();

        assert_eq!(t.num_species, dex.species.len());
        assert_eq!(t.num_moves, dex.moves.len());
        assert_eq!(t.num_items, dex.items.len());
        assert_eq!(t.num_abilities, dex.abilities.len());
        assert_eq!(
            t.species_features.len(),
            (t.num_species + 1) * SPECIES_STATIC_DIM
        );
        assert_eq!(t.move_features.len(), (t.num_moves + 1) * MOVE_STATIC_DIM);
        assert_eq!(t.item_features.len(), (t.num_items + 1) * ITEM_STATIC_DIM);
        assert_eq!(
            t.ability_features.len(),
            (t.num_abilities + 1) * ABILITY_STATIC_DIM
        );
        assert_eq!(t.type_chart.len(), NUM_TYPES * NUM_TYPES);

        // Row 0 (unknown / padding) must be strictly all zeros across every table.
        assert!(t.species_features[..SPECIES_STATIC_DIM]
            .iter()
            .all(|&v| v == 0.0));
        assert!(t.move_features[..MOVE_STATIC_DIM].iter().all(|&v| v == 0.0));
        assert!(t.item_features[..ITEM_STATIC_DIM].iter().all(|&v| v == 0.0));
        assert!(t.ability_features[..ABILITY_STATIC_DIM]
            .iter()
            .all(|&v| v == 0.0));

        // Verify Charizard (Fire/Flying, can_mega=1, is_mega=0) and Mega Y (is_mega=1)
        let chari_i = dex.species_idx("charizard").expect("charizard present");
        let chari_row = (chari_i + 1) * SPECIES_STATIC_DIM;
        assert_eq!(
            t.species_features[chari_row + 6 + TypeId::Fire as usize],
            1.0
        );
        assert_eq!(
            t.species_features[chari_row + 6 + TypeId::Flying as usize],
            1.0
        );
        assert_eq!(t.species_features[chari_row + 25], 0.0); // is_mega
        assert_eq!(t.species_features[chari_row + 26], 1.0); // can_mega

        let mega_i = dex.species_idx("charizardmegay").expect("mega y present");
        let mega_row = (mega_i + 1) * SPECIES_STATIC_DIM;
        assert_eq!(t.species_features[mega_row + 25], 1.0); // is_mega

        // Verify item mega_stone flag
        let stone_i = dex.item_idx("charizarditey").expect("stone present");
        assert_eq!(t.item_features[(stone_i + 1) * ITEM_STATIC_DIM], 1.0);

        // Verify all floats are finite
        assert!(t.species_features.iter().all(|v| v.is_finite()));
        assert!(t.move_features.iter().all(|v| v.is_finite()));
        assert!(t.item_features.iter().all(|v| v.is_finite()));
        assert!(t.ability_features.iter().all(|v| v.is_finite()));
    }
}
