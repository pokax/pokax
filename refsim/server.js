#!/usr/bin/env node
/**
 * Ground-truth Pokémon Showdown oracle server for pokax differential testing.
 * Speaks JSON lines on stdin/stdout.
 *
 * Commands:
 *   start    {id, format, seed, p1: {name, team}, p2: {name, team}, ots?}
 *   choose   {id, side, choice}
 *   state    {id}
 *   validate {format, team}
 *   pack     {team}
 *   close    {id}
 *   version
 */
'use strict';

const path = require('path');
const readline = require('readline');
const PS = require('./showdown_path').showdownPath();
const sim = require(path.join(PS, 'dist', 'sim'));
const { extractChannelMessages } = require(path.join(PS, 'dist', 'sim', 'battle'));
const { Battle, Teams, TeamValidator } = sim;

const battles = new Map();

function toPackedTeam(team) {
  if (typeof team !== 'string') throw new Error('team must be a string');
  const trimmed = team.trim();
  if (trimmed.includes('\n')) {
    const sets = Teams.import(trimmed);
    if (!sets) throw new Error('could not import team');
    return Teams.pack(sets);
  }
  return trimmed;
}

function adjustLevels(format, packed) {
  const rules = sim.Dex.formats.getRuleTable(sim.Dex.formats.get(format));
  if (!rules.adjustLevel && !rules.adjustLevelDown) return packed;
  const sets = Teams.unpack(packed);
  if (!sets) throw new Error('could not unpack team');
  for (const set of sets) {
    const level = set.level || 100;
    if (rules.adjustLevelDown && level >= rules.adjustLevelDown) set.level = rules.adjustLevelDown;
    else if (rules.adjustLevel) set.level = rules.adjustLevel;
  }
  return Teams.pack(sets);
}

function makeSend(rec) {
  return (type, data) => {
    if (Array.isArray(data)) data = data.join('\n');
    if (type === 'update') {
      const ch = extractChannelMessages(data, [-1, 0, 1, 2]);
      rec.logs.omniscient.push(...ch[-1]);
      rec.logs.spectator.push(...ch[0]);
      rec.logs.p1.push(...ch[1]);
      rec.logs.p2.push(...ch[2]);
    } else if (type === 'sideupdate') {
      const nl = data.indexOf('\n');
      const side = data.slice(0, nl);
      const line = data.slice(nl + 1);
      if (line.startsWith('|request|')) {
        rec.requests[side] = JSON.parse(line.slice('|request|'.length));
      } else if (line.startsWith('|error|')) {
        rec.errors[side] = line.slice('|error|'.length);
      } else {
        rec.logs[side].push(line);
      }
    } else if (type === 'end') {
      rec.ended = true;
    }
  };
}

function drainObservation(rec) {
  const out = {
    requests: { p1: rec.requests.p1, p2: rec.requests.p2 },
    logs: {
      p1: rec.logs.p1,
      p2: rec.logs.p2,
      spectator: rec.logs.spectator,
      omniscient: rec.logs.omniscient,
    },
    errors: { p1: rec.errors.p1, p2: rec.errors.p2 },
    ended: rec.ended || rec.battle.ended,
    winner: rec.battle.winner || null,
    turn: rec.battle.turn,
    seed: rec.battle.prng.getSeed(),
  };
  rec.logs = { p1: [], p2: [], spectator: [], omniscient: [] };
  rec.requests = { p1: null, p2: null };
  rec.errors = { p1: null, p2: null };
  return out;
}

function projectState(battle) {
  return {
    turn: battle.turn,
    ended: battle.ended,
    winner: battle.winner || null,
    seed: battle.prng.getSeed(),
    weather: battle.field.weather || '',
    weatherTurns: battle.field.weatherState?.duration || 0,
    terrain: battle.field.terrain || '',
    terrainTurns: battle.field.terrainState?.duration || 0,
    pseudoWeather: Object.fromEntries(
      Object.entries(battle.field.pseudoWeather).map(([k, v]) => [k, v.duration || 0])
    ),
    sides: battle.sides.map(side => ({
      id: side.id,
      pokemonLeft: side.pokemonLeft,
      sideConditions: Object.fromEntries(
        Object.entries(side.sideConditions).map(([k, v]) => [
          k,
          { layers: v.layers || 1, duration: v.duration || 0 },
        ])
      ),
      active: side.active.map(p => (p ? p.species.id : null)),
      pokemon: side.pokemon.map(p => ({
        species: p.species.id,
        baseSpecies: p.baseSpecies.id,
        hp: p.hp,
        maxhp: p.maxhp,
        fainted: p.fainted,
        isActive: p.isActive,
        status: p.fainted ? '' : (p.status || ''),
        statusTime: p.statusState?.time || 0,
        item: p.item || '',
        ability: p.ability || '',
        boosts: { ...p.boosts },
        moves: p.moveSlots.map(m => ({ id: m.id, pp: m.pp, maxpp: m.maxpp })),
        storedStats: { ...p.storedStats },
      })),
    })),
  };
}

function handle(msg) {
  const cmd = msg.cmd;
  if (cmd === 'version') {
    return {
      ok: true,
      commit: require('fs').readFileSync(path.resolve(__dirname, 'SHOWDOWN_COMMIT'), 'utf8').trim(),
    };
  }
  if (cmd === 'pack') {
    return { ok: true, packed: toPackedTeam(msg.team) };
  }
  if (cmd === 'validate') {
    const validator = TeamValidator.get(msg.format);
    const sets = Teams.unpack(toPackedTeam(msg.team));
    const problems = validator.validateTeam(sets);
    return { ok: true, problems: problems || null };
  }
  if (cmd === 'start') {
    const formatId = msg.format || 'gen9championsbssregmd';
    const rec = {
      battle: null,
      logs: { p1: [], p2: [], spectator: [], omniscient: [] },
      requests: { p1: null, p2: null },
      errors: { p1: null, p2: null },
      ended: false,
    };
    const battle = new Battle({
      formatid: formatId,
      seed: msg.seed,
      send: makeSend(rec),
    });
    rec.battle = battle;
    const p1Team = adjustLevels(formatId, toPackedTeam(msg.p1.team));
    const p2Team = adjustLevels(formatId, toPackedTeam(msg.p2.team));
    battle.setPlayer('p1', { name: msg.p1.name || 'P1', team: p1Team });
    battle.setPlayer('p2', { name: msg.p2.name || 'P2', team: p2Team });
    battle.sendUpdates();
    battles.set(msg.id, rec);
    return { ok: true, obs: drainObservation(rec), state: projectState(battle) };
  }
  if (cmd === 'choose') {
    const rec = battles.get(msg.id);
    if (!rec) return { ok: false, error: `unknown battle ${msg.id}` };
    rec.battle.choose(msg.side, msg.choice);
    rec.battle.sendUpdates();
    return { ok: true, obs: drainObservation(rec), state: projectState(rec.battle) };
  }
  if (cmd === 'state') {
    const rec = battles.get(msg.id);
    if (!rec) return { ok: false, error: `unknown battle ${msg.id}` };
    return { ok: true, state: projectState(rec.battle) };
  }
  if (cmd === 'close') {
    battles.delete(msg.id);
    return { ok: true };
  }
  return { ok: false, error: `unknown cmd ${cmd}` };
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', line => {
  if (!line.trim()) return;
  try {
    const msg = JSON.parse(line);
    process.stdout.write(JSON.stringify(handle(msg)) + '\n');
  } catch (err) {
    process.stdout.write(JSON.stringify({ ok: false, error: String(err && err.stack || err) }) + '\n');
  }
});
