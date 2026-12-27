use pokax::{batch::VecEngine, dex::Dex, ruleset::RulesetConfig};
use std::{fs, sync::Arc};

pub fn training_pool() -> VecEngine {
    let dex = Arc::new(
        Dex::from_json(
            &fs::read_to_string("pokax/data/formats/gen9championsbssregmd.json").unwrap(),
        )
        .unwrap(),
    );
    let mut paths: Vec<_> = fs::read_dir("pokax/data/teams/regmd_train")
        .unwrap()
        .map(|p| p.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "txt"))
        .collect();
    paths.sort();
    let teams: Vec<_> = paths
        .iter()
        .map(|p| fs::read_to_string(p).unwrap())
        .collect();
    VecEngine::new(
        dex,
        RulesetConfig::champions_singles_reg_md(false),
        &teams,
        0,
        42,
        true,
    )
    .unwrap()
}
