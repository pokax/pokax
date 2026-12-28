/* ============================================================================
 * Pokémon Champions Official Battle UI Replica for pokax / Pokémon Showdown
 * Overrides BattlePanel (modern Preact client) while preserving 100% of PS's
 * live BattleScene animations, BattleTooltips, BattleChoiceBuilder, ChatLog,
 * keyboard shortcuts, replay controls, and Pokax .pkai export endpoints.
 * ============================================================================ */
(function () {
  if (typeof preact === 'undefined' || typeof BattlePanel === 'undefined') return;

  const h = preact.h;
  const Fragment = preact.Fragment;
  const I18N = window.PokaxI18n || {
    t: (k) => k,
    speciesName: (m) => (m && (m.name || m.speciesForme)) || '',
    moveName: (m) => (m && m.name) || String(m || ''),
    abilityName: (a) => a || '',
    itemName: (i) => i || '',
    typeName: (t) => t || '',
    statusName: (s) => (s || '').toUpperCase(),
    statShort: (s) => s || '',
    effectName: (e) => e || '',
    moveShortDesc: (m) => (m && m.shortDesc) || '',
  };

  // ---------- Crisp SVG Type Icons (18 Types + Stellar) ----------
  const TYPE_SVGS = {
    normal: 'M12 4a8 8 0 1 0 0 16 8 8 0 0 0 0-16zm0 4a4 4 0 1 1 0 8 4 4 0 0 1 0-8z',
    fire: 'M12.7 2.5c.6 3.2-1.8 5.2-1.2 7.2 1.2-.8 2.2-2.2 2.4-3.7 2.7 1.8 4.4 4.8 4.1 8-.3 3.8-3.4 6.5-7 6.5-3.9 0-6.8-3-6.8-6.9 0-4.4 3.4-7.9 8.5-11.1zm-.8 10.7c-1.5 1-2.2 2.3-1.8 3.7.4 1.3 1.8 2.1 3.1 1.7 1.6-.4 2.5-2 1.9-3.7-.3-.9-1-1.7-1.7-2.2-.3.7-.8 1.2-1.5.5z',
    water: 'M12 2.5C9.2 6.8 5.5 10.6 5.5 14.3a6.5 6.5 0 0 0 13 0c0-3.7-3.7-7.5-6.5-11.8zm-2.3 13.6c-.8-1-.9-2.5-.2-3.8.2 1.3 1 2.2 2.1 2.7 1.1.5 2.4.4 3.4-.2-.8 1.8-3.7 2.8-5.3 1.3z',
    electric: 'M13.8 2L6 13.2h5.2L9.8 22 18 10.5h-5.3L13.8 2z',
    grass: 'M19.5 4.2C11.8 4.2 5.4 8.7 4.8 16.2c-.1 1.1.1 2.1.4 3 1.4-2.8 4.2-5.7 8.4-7.5-3.4 2.5-5.7 5.5-6.8 8.2 1.1.3 2.3.4 3.5.3 6.2-.5 9.8-5.6 9.8-13.2 0-1-.2-2-.6-2.8z',
    ice: 'M11 2h2v4.6l3.3-2 1 1.7-3.8 2.3 3.8 2.3-1 1.7-3.3-2v2.8l3.3-2 1 1.7-3.8 2.3 3.8 2.3-1 1.7-3.3-2V22h-2v-4.6l-3.3 2-1-1.7 3.8-2.3-3.8-2.3 1-1.7 3.3 2v-2.8l-3.3 2-1-1.7 3.8-2.3-3.8-2.3 1-1.7 3.3 2V2z',
    fighting: 'M7 10V6.5a1.5 1.5 0 0 1 3 0V9h1V5.5a1.5 1.5 0 0 1 3 0V9h1V6.5a1.5 1.5 0 0 1 3 0v5.7c0 4.2-2.6 7.8-6.7 7.8-3.7 0-6.8-2.8-6.8-6.7V11a1.5 1.5 0 0 1 1.5-1z',
    poison: 'M12 3a6.5 6.5 0 0 0-6.5 6.5c0 2.3 1.2 4.3 3 5.4V18a2 2 0 0 0 2 2h3a2 2 0 0 0 2-2v-3.1c1.8-1.1 3-3.1 3-5.4A6.5 6.5 0 0 0 12 3zm-2.4 7.8a1.5 1.5 0 1 1 0-3 1.5 1.5 0 0 1 0 3zm4.8 0a1.5 1.5 0 1 1 0-3 1.5 1.5 0 0 1 0 3z',
    ground: 'M2.5 17.5L8.2 7.5h4.3l2.6 4.5 2.4-3 4 8.5H2.5z',
    flying: 'M21 5.5c-5.4.5-9.7 2.8-12.5 6.2 2.4-.5 4.8-.4 7 .3-3.8 1.2-7.1 3.5-9.5 6.5-1.1-2-1.8-4.2-1.7-6.6.4-4.7 4.7-7.7 16.7-6.4z',
    psychic: 'M12 4.5a7.5 7.5 0 1 0 0 15 7.5 7.5 0 0 0 0-15zm0 2.5a5 5 0 1 1 0 10 5 5 0 0 1 0-10zm0 2.5a2.5 2.5 0 1 0 0 5 2.5 2.5 0 0 0 0-5z',
    bug: 'M12 4c-2.2 0-4 1.6-4.4 3.7L5 6.2 4 7.8l3.2 1.8v2.8L4 14.2l1 1.6 2.5-1.4C8.2 17.7 9.9 20 12 20s3.8-2.3 4.5-5.6l2.5 1.4 1-1.6-3.2-1.8V9.6L20 7.8l-1-1.6-2.6 1.5C16 5.6 14.2 4 12 4z',
    rock: 'M10.5 3.5L4 8.5 5.5 17l7.5 3.5 6.8-4.8L18.5 7l-8-3.5z',
    ghost: 'M12 3a7 7 0 0 0-7 7v9.5l2.8-2 2.2 2 2-2 2 2 2.2-2 2.8 2V10a7 7 0 0 0-7-7zm-2.5 7.5a1.5 1.5 0 1 1 0-3 1.5 1.5 0 0 1 0 3zm5 0a1.5 1.5 0 1 1 0-3 1.5 1.5 0 0 1 0 3z',
    dragon: 'M12 3c4.8 0 8.5 3.5 8.5 8.2 0 4.8-3.8 8.8-8.8 8.8-3.6 0-6.7-2.2-7.8-5.4 1.8 1.2 4.1 1.3 5.8.2-2.6-.7-4.5-3-4.5-5.8 0-3.3 2.8-6 6.8-6zm-.6 3.8c-1.4 0-2.5 1-2.5 2.3 0 1.2 1 2.2 2.4 2.2 1.5 0 2.6-.9 2.6-2.2 0-1.3-1.1-2.3-2.5-2.3z',
    dark: 'M15.2 3.5a8.5 8.5 0 1 0 5.3 15.1 7 7 0 0 1-5.3-15.1z',
    steel: 'M12 2.8l7.5 4.3v8.8L12 20.2l-7.5-4.3V7.1L12 2.8zm0 4.7a4 4 0 1 0 0 8 4 4 0 0 0 0-8z',
    fairy: 'M12 2.5l2.4 6.1 6.1 2.4-6.1 2.4L12 19.5l-2.4-6.1-6.1-2.4 6.1-2.4L12 2.5z',
    stellar: 'M12 2l2.6 5.6 6 .7-4.4 4.1 1.2 6-5.4-3-5.4 3 1.2-6-4.4-4.1 6-.7L12 2z',
  };

  function TypeIconSvg(typeName) {
    const id = String(typeName || 'normal').toLowerCase().replace(/[^a-z]/g, '');
    const d = TYPE_SVGS[id] || TYPE_SVGS.normal;
    return h('svg', {viewBox: '0 0 24 24', 'aria-hidden': true}, h('path', {d}));
  }

  function MegaIconSvg() {
    return h(
      'svg',
      {viewBox: '0 0 24 24', width: 18, height: 18, 'aria-hidden': true},
      h('path', {
        fill: 'currentColor',
        d: 'M12 2c3.8 2.4 6.2 6 6.2 10S15.8 19.6 12 22c-3.8-2.4-6.2-6-6.2-10S8.2 4.4 12 2zm0 3.2c-2.2 1.8-3.6 4.2-3.6 6.8s1.4 5 3.6 6.8c2.2-1.8 3.6-4.2 3.6-6.8S14.2 7 12 5.2zM11 7.5h2v9h-2v-9z',
      })
    );
  }

  function PokeballIconSvg(size) {
    const s = size || 18;
    return h(
      'svg',
      {viewBox: '0 0 24 24', width: s, height: s, 'aria-hidden': true},
      h('circle', {cx: 12, cy: 12, r: 10, fill: '#fff'}),
      h('path', {d: 'M2 12a10 10 0 0 1 20 0H2z', fill: '#ff3b52'}),
      h('rect', {x: 2, y: 11, width: 20, height: 2.2, fill: '#12142c'}),
      h('circle', {cx: 12, cy: 12, r: 3.4, fill: '#12142c'}),
      h('circle', {cx: 12, cy: 12, r: 1.8, fill: '#ffffff'})
    );
  }

  function ClockSvg(size) {
    const s = size || 14;
    return h(
      'svg',
      {viewBox: '0 0 24 24', width: s, height: s, 'aria-hidden': true},
      h('circle', {cx: 12, cy: 13, r: 8, fill: 'none', stroke: 'currentColor', 'stroke-width': 2.2}),
      h('path', {d: 'M12 9v4.5l3 1.8M9 2.5h6', fill: 'none', stroke: 'currentColor', 'stroke-width': 2.2, 'stroke-linecap': 'round'})
    );
  }

  // ---------- High-Res Pokémon Portrait Helper with Clean Fallback ----------
  function getPortraitCandidates(pokemon) {
    if (!pokemon) return [];
    const prefix = (typeof Dex !== 'undefined' && Dex.resourcePrefix) || 'https://play.pokemonshowdown.com/';
    let speciesName = pokemon.speciesForme || pokemon.species || pokemon.name || '';
    if (pokemon.volatiles && pokemon.volatiles.formechange && !pokemon.volatiles.transform && pokemon.volatiles.formechange[1]) {
      speciesName = pokemon.volatiles.formechange[1];
    }
    let spriteid = '';
    let shiny = Boolean(pokemon.shiny);
    try {
      const species = Dex.species.get(speciesName);
      if (Dex.getTeambuilderSpriteData && species && species.exists) {
        const dex9 = typeof Dex.forGen === 'function' ? Dex.forGen(9) : Dex;
        const data = Dex.getTeambuilderSpriteData({species: species.name, shiny: shiny}, dex9);
        if (data && data.spriteid && data.spriteid !== '0') {
          spriteid = data.spriteid;
          shiny = Boolean(data.shiny);
          const dir = data.spriteDir || 'sprites/home-centered';
          const out = [prefix + dir + (shiny && dir.indexOf('home') >= 0 ? '-shiny' : '') + '/' + spriteid + '.png'];
          if (shiny) out.push(prefix + dir + '/' + spriteid + '.png');
          out.push(prefix + 'sprites/dex/' + spriteid + '.png');
          out.push(prefix + 'sprites/gen5/' + spriteid + '.png');
          return out;
        }
      }
      spriteid = (species && species.exists && species.spriteid) || toID(speciesName);
    } catch (_e) {
      spriteid = toID(speciesName);
    }
    if (!spriteid || spriteid === '0') return [];
    return [
      prefix + 'sprites/home-centered/' + spriteid + '.png',
      prefix + 'sprites/dex/' + spriteid + '.png',
      prefix + 'sprites/gen5/' + spriteid + '.png',
    ];
  }

  function handlePortraitError(ev) {
    const img = ev.currentTarget;
    const fallbacks = (img.getAttribute('data-fallbacks') || '').split('|').filter(Boolean);
    const idx = parseInt(img.getAttribute('data-fb-idx') || '0', 10);
    if (idx < fallbacks.length) {
      img.setAttribute('data-fb-idx', String(idx + 1));
      img.src = fallbacks[idx];
    } else {
      img.style.visibility = 'hidden';
    }
  }

  function renderPortrait(pokemon, className) {
    const urls = getPortraitCandidates(pokemon);
    if (!urls.length) return null;
    return h('img', {
      class: className,
      src: urls[0],
      'data-fallbacks': urls.slice(1).join('|'),
      'data-fb-idx': '0',
      alt: (pokemon && (pokemon.name || pokemon.speciesForme)) || '',
      onError: handlePortraitError,
    });
  }

  // ---------- Format & Data Helpers ----------
  function formatClock(sec) {
    if (sec === true || sec == null || Number.isNaN(sec)) return '--:--';
    const s = Math.max(0, Math.floor(sec));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return (m < 10 ? '0' : '') + m + ':' + (r < 10 ? '0' : '') + r;
  }

  function getPokemonTypes(pokemon) {
    if (!pokemon) return ['Normal'];
    if (pokemon.terastallized && pokemon.terastallized !== 'Stellar') {
      return [pokemon.terastallized];
    }
    if (typeof pokemon.getTypeList === 'function') {
      try {
        const list = pokemon.getTypeList();
        if (list && list.length) return list;
      } catch (_e) {}
    }
    const species = Dex.species.get(pokemon.speciesForme || pokemon.species || pokemon.name || '');
    return (species && species.types && species.types.length) ? species.types : ['Normal'];
  }

  function getHpPct(mon) {
    if (!mon || mon.fainted || !mon.maxhp) return 0;
    return Math.max(0, Math.min(100, (mon.hp * 100) / mon.maxhp));
  }

  function getHpColorClass(mon) {
    if (!mon || mon.fainted) return 'hp-r';
    const c = BattleScene.getHPColor(mon);
    if (c === 'r') return 'hp-r';
    if (c === 'y') return 'hp-y';
    return 'hp-g';
  }

  function formatBoostChips(pokemon) {
    if (!pokemon || !pokemon.boosts) return [];
    const stats = ['atk', 'def', 'spa', 'spd', 'spe', 'accuracy', 'evasion'];
    const out = [];
    for (const stat of stats) {
      const val = pokemon.boosts[stat];
      if (!val) continue;
      out.push({
        key: stat,
        text: I18N.statShort(stat) + ' ' + (val > 0 ? '+' + val : String(val)),
        cls: val > 0 ? 'pc-boost-up' : 'pc-boost-down',
      });
    }
    return out;
  }

  function getWeatherInfo(battle) {
    if (!battle || !battle.weather) return null;
    const w = battle.weather;
    const map = {
      sunnyday: [I18N.t('weatherSun'), 'pc-chip-sun', 'weather-sun'],
      desolateland: [I18N.t('weatherDesolate'), 'pc-chip-sun', 'weather-sun'],
      raindance: [I18N.t('weatherRain'), 'pc-chip-rain', 'weather-rain'],
      primordialsea: [I18N.t('weatherPrimordial'), 'pc-chip-rain', 'weather-rain'],
      sandstorm: [I18N.t('weatherSand'), 'pc-chip-sand', 'weather-sand'],
      snowscape: [I18N.t('weatherSnow'), 'pc-chip-snow', 'weather-snow'],
      hail: [I18N.t('weatherHail'), 'pc-chip-snow', 'weather-snow'],
      deltastream: [I18N.t('weatherWinds'), 'pc-chip-rain', 'weather-rain'],
    };
    const info = map[w] || [I18N.effectName(w), '', ''];
    let turns = '';
    if (battle.weatherMinTimeLeft && battle.weatherTimeLeft) {
      turns = ' (' + battle.weatherMinTimeLeft + (battle.weatherTimeLeft !== battle.weatherMinTimeLeft ? '–' + battle.weatherTimeLeft : '') + 't)';
    } else if (battle.weatherTimeLeft) {
      turns = ' (' + battle.weatherTimeLeft + 't)';
    }
    return {label: info[0] + turns, chipCls: info[1], tintCls: info[2]};
  }

  function getPseudoWeatherChips(battle) {
    if (!battle || !Array.isArray(battle.pseudoWeather)) return [];
    const out = [];
    for (const pw of battle.pseudoWeather) {
      if (!pw || !pw[0]) continue;
      const name = pw[0];
      const id = toID(name);
      const minT = pw[1];
      const maxT = pw[2];
      let turns = '';
      if (minT && maxT && minT !== maxT) turns = ' (' + minT + '–' + maxT + 't)';
      else if (maxT) turns = ' (' + maxT + 't)';
      else if (minT) turns = ' (' + minT + 't)';
      const isTerrain = id.endsWith('terrain');
      let tintCls = '';
      if (id === 'electricterrain') tintCls = 'terrain-electric';
      else if (id === 'grassyterrain') tintCls = 'terrain-grassy';
      else if (id === 'psychicterrain') tintCls = 'terrain-psychic';
      else if (id === 'mistyterrain') tintCls = 'terrain-misty';
      else if (id === 'trickroom') tintCls = 'pw-trickroom';
      out.push({
        id,
        label: I18N.effectName(name) + turns,
        chipCls: isTerrain ? 'pc-chip-terrain' : 'pc-chip-room',
        tintCls,
      });
    }
    return out;
  }

  function getSideConditionTags(side) {
    if (!side || !side.sideConditions) return [];
    const out = [];
    for (const key of Object.keys(side.sideConditions)) {
      const entry = side.sideConditions[key];
      if (!entry) continue;
      const name = I18N.effectName(entry[0] || key);
      const layers = entry[1] || 1;
      const minT = entry[2] || 0;
      const maxT = entry[3] || 0;
      let suffix = '';
      if (layers > 1) suffix = ' ×' + layers;
      else if (minT && maxT && minT !== maxT) suffix = ' ' + minT + '–' + maxT + 't';
      else if (minT) suffix = ' ' + minT + 't';
      out.push({key, label: name + suffix});
    }
    return out;
  }

  function findMatchingServerPokemon(room, battleMon) {
    if (!room || !room.side || !room.side.pokemon || !battleMon) return null;
    const list = room.side.pokemon;
    for (let i = 0; i < list.length; i++) {
      const sp = list[i];
      if (!sp) continue;
      if (battleMon.searchid && sp.searchid === battleMon.searchid) return sp;
      if (battleMon.ident && sp.ident === battleMon.ident) return sp;
    }
    if (typeof battleMon.slot === 'number' && list[battleMon.slot] && list[battleMon.slot].active) {
      return list[battleMon.slot];
    }
    return null;
  }

  function computeEffectivenessMeta(battle, move, moveType, valueTracker, activeIndex) {
    if (!move || move.category === 'Status') {
      return {icon: '◆', label: I18N.t('effStatus'), cls: 'pc-eff-1x'};
    }
    const tooltips = battle && battle.scene && battle.scene.tooltips;
    const pokemon = battle && battle.nearSide && battle.nearSide.active && battle.nearSide.active[activeIndex];
    const foes = (battle && battle.farSide && battle.farSide.active || []).filter(p => p && !p.fainted);
    if (!tooltips || !pokemon || foes.length !== 1) {
      return {icon: '○', label: I18N.typeName(moveType) || I18N.t('effMove'), cls: 'pc-eff-1x'};
    }
    try {
      const eff = tooltips.getMoveEffectiveness(pokemon, move, moveType, move.category, foes[0]);
      if (eff === null || eff === undefined) {
        return {icon: '○', label: I18N.t('effNormal'), cls: 'pc-eff-1x'};
      }
      if (eff === 0) return {icon: '✕', label: I18N.t('effZero'), cls: 'pc-eff-zero'};
      if (eff < 0.5) return {icon: '▼', label: I18N.t('effBarely'), cls: 'pc-eff-half'};
      if (eff < 1) return {icon: '△', label: I18N.t('effNotVery'), cls: 'pc-eff-half'};
      if (eff > 2) return {icon: '★', label: I18N.t('eff4x'), cls: 'pc-eff-4x'};
      if (eff > 1) return {icon: '◎', label: I18N.t('eff2x'), cls: 'pc-eff-2x'};
      return {icon: '○', label: I18N.t('effNormal'), cls: 'pc-eff-1x'};
    } catch (_e) {
      return {icon: '○', label: I18N.typeName(moveType) || I18N.t('effMove'), cls: 'pc-eff-1x'};
    }
  }

  function extractWinnerName(battle) {
    if (!battle) return '';
    if (battle.winnerName) return battle.winnerName;
    if (Array.isArray(battle.stepQueue)) {
      for (let i = battle.stepQueue.length - 1; i >= 0; i--) {
        const line = battle.stepQueue[i];
        if (typeof line === 'string') {
          if (line.startsWith('|win|')) return line.slice(5).trim();
          if (line.startsWith('|tie')) return '__TIE__';
        }
      }
    }
    return '';
  }

  // ---------- Save Original BattlePanel Methods ----------
  const origDidMount = BattlePanel.prototype.componentDidMount;
  const origDidUpdate = BattlePanel.prototype.componentDidUpdate;
  const origWillUnmount = BattlePanel.prototype.componentWillUnmount;
  const origUpdateLayout = BattlePanel.prototype.updateLayout;
  const origRender = BattlePanel.prototype.render;
  const origOnKey = BattlePanel.prototype.onKey;

  // ---------- Instance State Helpers ----------
  function ensureUIState(panel) {
    if (!panel.pcState) {
      panel.pcState = {
        classicMode: false,
        cmdTab: 'move',         // 'move' | 'switch'
        showMoveInfo: false,
        showBattleInfo: false,
        showLogDrawer: false,
        previewRqid: null,
        previewOrder: [],
        lastRequestRqid: null,
        matchStartedAt: Date.now(),
        turnStartedAt: Date.now(),
        lastTurnSeen: -1,
      };
    }
    return panel.pcState;
  }

  BattlePanel.prototype.pcSyncScale = function pcSyncScale() {
    if (!this.base || !this.props.room || !this.props.room.battle) return;
    const state = ensureUIState(this);
    if (state.classicMode) return;
    const stage = this.base.querySelector('.pc-stage');
    const mount = this.base.querySelector('.pc-scene-mount > div');
    if (!stage || !mount) return;
    const w = stage.clientWidth;
    const ht = stage.clientHeight;
    if (!w || !ht) return;
    const scale = Math.min(w / 640, ht / 360);
    const offsetX = Math.round((w - 640 * scale) / 2);
    const offsetY = Math.round((ht - 360 * scale) / 2);
    mount.style.transform = 'translate(' + offsetX + 'px, ' + offsetY + 'px) scale(' + scale + ')';
    // Clear any inline scale that BattleScene might have received from PS
    const $frame = this.props.room.battle.scene && this.props.room.battle.scene.$frame;
    if ($frame && $frame[0]) {
      $frame[0].style.transform = 'none';
    }
  };

  BattlePanel.prototype.componentDidMount = function componentDidMount() {
    ensureUIState(this);
    origDidMount.call(this);

    // Give the Pokémon Champions battle arena full widescreen width when only the default room directory is open
    if (typeof PS !== 'undefined' && PS.rightPanel && PS.rightPanel.id === 'rooms' && typeof PS.hideRightRoom === 'function') {
      PS.hideRightRoom();
    }

    const self = this;
    // Scale observer for crisp full-stage 16:9 fit
    if (typeof ResizeObserver !== 'undefined') {
      this._pcResizeObserver = new ResizeObserver(function () {
        self.pcSyncScale();
      });
      const stage = this.base && this.base.querySelector('.pc-stage');
      if (stage) this._pcResizeObserver.observe(stage);
    }

    // 1s live timer tick for Champions match/personal clocks
    this._pcClockInterval = setInterval(function () {
      const room = self.props && self.props.room;
      if (!room || !room.battle || room.battle.ended) return;
      if (!PS.isVisible(room)) return;
      if (room.battle.kickingInactive && room.choices && !room.choices.isDone()) {
        if (typeof room.battle.kickingInactive === 'number' && room.battle.kickingInactive > 1) {
          room.battle.kickingInactive--;
          if (room.battle.graceTimeLeft) room.battle.graceTimeLeft--;
          else if (room.battle.totalTimeLeft) room.battle.totalTimeLeft--;
        }
      }
      self.forceUpdate();
    }, 1000);

    // Keyboard shortcuts (X = Battle Info, Y = Move Info, L = Log, Tab = Fight/Switch, M = Mega/Tera, 1-4 = Moves, Esc = Close)
    this._pcKeyHandler = function (ev) {
      const room = self.props && self.props.room;
      if (!room || !PS.isVisible(room)) return;
      const state = ensureUIState(self);
      if (state.classicMode) return;
      const activeEl = document.activeElement;
      if (activeEl && (activeEl.tagName === 'INPUT' || activeEl.tagName === 'TEXTAREA' || activeEl.isContentEditable)) {
        return;
      }
      if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
      const key = (ev.key || '').toLowerCase();
      if (key === 'x') {
        ev.preventDefault();
        state.showBattleInfo = !state.showBattleInfo;
        self.forceUpdate();
      } else if (key === 'y') {
        ev.preventDefault();
        state.showMoveInfo = !state.showMoveInfo;
        self.forceUpdate();
      } else if (key === 'l') {
        ev.preventDefault();
        state.showLogDrawer = !state.showLogDrawer;
        self.forceUpdate();
        setTimeout(function () { self.pcSyncScale(); }, 260);
      } else if (key === 'escape') {
        if (state.showBattleInfo) {
          state.showBattleInfo = false;
          self.forceUpdate();
        } else if (state.showLogDrawer) {
          state.showLogDrawer = false;
          self.forceUpdate();
          setTimeout(function () { self.pcSyncScale(); }, 260);
        } else if (room.choices && room.choices.current && room.choices.current.move) {
          room.send('/cancelone');
        }
      } else if (key === 's' && room.request && room.request.requestType === 'move') {
        ev.preventDefault();
        state.cmdTab = state.cmdTab === 'switch' ? 'move' : 'switch';
        self.forceUpdate();
      } else if (key === 'm' && room.choices && room.request && room.request.requestType === 'move') {
        const mr = room.choices.currentMoveRequest();
        if (!mr) return;
        const alreadyMega = room.choices.alreadyMega && !room.battle.format.allowMultipleMegas;
        if (mr.canMegaEvo && !alreadyMega) {
          ev.preventDefault();
          room.choices.current.mega = !room.choices.current.mega;
          room.update(null);
        } else if (mr.canTerastallize) {
          ev.preventDefault();
          room.choices.current.tera = !room.choices.current.tera;
          room.update(null);
        }
      } else if (['1', '2', '3', '4'].includes(key) && state.cmdTab === 'move' && !state.showBattleInfo) {
        if (room.request && room.request.requestType === 'move' && room.choices && !room.choices.isDone() && room.battle && room.battle.atQueueEnd) {
          const idx = parseInt(key, 10) - 1;
          const mr = room.choices.currentMoveRequest();
          if (mr && mr.moves && mr.moves[idx] && !mr.moves[idx].disabled) {
            ev.preventDefault();
            const special = room.choices.moveSpecial(room.choices.current);
            room.send('/move ' + (idx + 1) + special);
          }
        }
      }
    };
    window.addEventListener('keydown', this._pcKeyHandler);
    this.pcSyncScale();
  };

  BattlePanel.prototype.componentDidUpdate = function componentDidUpdate() {
    origDidUpdate.call(this);
    const stage = this.base && this.base.querySelector('.pc-stage');
    if (this._pcResizeObserver && stage) {
      this._pcResizeObserver.observe(stage);
    }
    this.pcSyncScale();
  };

  BattlePanel.prototype.componentWillUnmount = function componentWillUnmount() {
    if (this._pcResizeObserver) {
      this._pcResizeObserver.disconnect();
      this._pcResizeObserver = null;
    }
    if (this._pcClockInterval) {
      clearInterval(this._pcClockInterval);
      this._pcClockInterval = null;
    }
    if (this._pcKeyHandler) {
      window.removeEventListener('keydown', this._pcKeyHandler);
      this._pcKeyHandler = null;
    }
    origWillUnmount.call(this);
  };

  BattlePanel.prototype.updateLayout = function updateLayout() {
    const state = ensureUIState(this);
    if (state.classicMode) {
      return origUpdateLayout.call(this);
    }
    this.pcSyncScale();
  };

  // ---------- Pokéball Stock Indicator Helper ----------
  function renderPokeballs(side, isOpponent, teamPreviewCount) {
    if (!side) return null;
    const total = Math.min(6, Math.max(side.totalPokemon || 6, (side.pokemon && side.pokemon.length) || 0));
    const broughtCap = teamPreviewCount || total;
    const mons = side.pokemon || [];
    const aliveList = [];
    const faintedList = [];
    for (let i = 0; i < mons.length; i++) {
      const m = mons[i];
      if (!m) continue;
      if (m.fainted) faintedList.push(m);
      else aliveList.push(m);
    }

    const balls = [];
    // Show alive / fainted slots up to broughtCap, then subtle dots for remaining slots up to 6
    const maxSlots = Math.max(broughtCap, Math.min(6, total));
    for (let i = 0; i < maxSlots; i++) {
      if (i < broughtCap) {
        if (i < aliveList.length) {
          const m = aliveList[i];
          const cls = m.status ? 'pc-ball pc-ball-status' : 'pc-ball pc-ball-alive';
          balls.push(h('span', {key: 'b' + i, class: cls, title: I18N.speciesName(m) || I18N.t('active')}));
        } else if (i < aliveList.length + faintedList.length) {
          balls.push(h('span', {key: 'b' + i, class: 'pc-ball pc-ball-fainted', title: I18N.t('fainted')}));
        } else {
          balls.push(h('span', {key: 'b' + i, class: 'pc-ball pc-ball-alive', title: I18N.t('unrevealed')}));
        }
      } else {
        balls.push(h('span', {key: 'b' + i, class: 'pc-ball pc-ball-empty'}));
      }
    }

    return h(
      'div',
      {class: 'pc-pokeball-row'},
      !isOpponent && side.name && h('span', {class: 'pc-trainer-tag'}, side.name),
      h('div', {class: 'pc-balls'}, balls),
      isOpponent && side.name && h('span', {class: 'pc-trainer-tag'}, side.name)
    );
  }

  // ---------- Slanted Active Pokémon HUD Card ----------
  function renderActiveHudCard(room, pokemon, isOpponent, slotIdx) {
    if (!pokemon || pokemon.fainted) return null;
    const serverMon = !isOpponent ? findMatchingServerPokemon(room, pokemon) : null;
    const pct = getHpPct(pokemon);
    const hpCls = getHpColorClass(pokemon);
    const boosts = formatBoostChips(pokemon);
    const isMega = /mega/i.test(pokemon.speciesForme || '') && !/yanmega|meganium/i.test(pokemon.speciesForme || '');
    const tooltipId = 'activepokemon|' + (isOpponent ? '1' : '0') + '|' + slotIdx;

    const hpDisplay = !isOpponent && serverMon && serverMon.maxhp
      ? h(Fragment, null, serverMon.hp, h('small', null, '/', serverMon.maxhp))
      : h(Fragment, null, Math.ceil(pct), h('small', null, '%'));

    const genderEl = pokemon.gender === 'M'
      ? h('span', {class: 'pc-gender pc-gender-m'}, '♂')
      : pokemon.gender === 'F'
        ? h('span', {class: 'pc-gender pc-gender-f'}, '♀')
        : null;

    return h(
      'div',
      {
        key: (isOpponent ? 'opp-' : 'my-') + slotIdx,
        class: 'pc-mon-hud pc-interactive has-tooltip ' + (isOpponent ? 'pc-mon-hud-opp' : 'pc-mon-hud-player'),
        'data-tooltip': tooltipId,
      },
      h(
        'div',
        {class: 'pc-mon-hud-shell'},
        h('div', {class: 'pc-mon-hud-topband'}),
        h('div', {class: 'pc-mon-portrait-box'}, renderPortrait(pokemon, 'pc-mon-portrait-img')),
        h(
          'div',
          {class: 'pc-mon-hud-body'},
          h(
            'div',
            {class: 'pc-mon-name-row'},
            h('span', {class: 'pc-mon-name'}, I18N.speciesName(pokemon)),
            h(
              'span',
              {class: 'pc-mon-badges'},
              pokemon.level && pokemon.level !== 100 && h('span', {class: 'pc-lv-tag'}, 'Lv.' + pokemon.level),
              genderEl
            )
          ),
          h(
            'div',
            {class: 'pc-hp-wrap'},
            h('div', {class: 'pc-hp-track'}, h('div', {class: 'pc-hp-fill ' + hpCls, style: {width: pct.toFixed(1) + '%'}})),
            h('div', {class: 'pc-hp-readout'}, hpDisplay)
          )
        )
      ),
      (pokemon.status || isMega || pokemon.terastallized || boosts.length > 0) &&
        h(
          'div',
          {class: 'pc-mon-subchips'},
          pokemon.status && h('span', {class: 'pc-status-pill pc-status-' + pokemon.status}, I18N.statusName(pokemon.status)),
          isMega && h('span', {class: 'pc-boost-chip pc-mega-chip'}, 'MEGA'),
          pokemon.terastallized && h('span', {class: 'pc-boost-chip pc-mega-chip'}, 'TERA ' + I18N.typeName(pokemon.terastallized)),
          boosts.map(b => h('span', {key: b.key, class: 'pc-boost-chip ' + b.cls}, b.text))
        )
    );
  }

  // ---------- Team Preview Screen (Exact gallery-3.jpg Replica) ----------
  function renderTeamPreview(panel, room, request, choices, state) {
    const battle = room.battle;
    const chosenSize = request.chosenTeamSize || battle.teamPreviewCount || 3;
    const myMons = (request.side && request.side.pokemon) || [];
    const oppMons = (battle.farSide && battle.farSide.pokemon) || [];

    // Reset local preview selection when a new team preview request arrives
    if (state.previewRqid !== request.rqid) {
      state.previewRqid = request.rqid;
      state.previewOrder = [];
    }

    const order = state.previewOrder;
    const isSubmitted = choices.isDone();
    const activeOrder = isSubmitted ? choices.alreadySwitchingIn : order;
    const latestSlot = activeOrder.length ? activeOrder[activeOrder.length - 1] : null;
    const timerSec = typeof battle.kickingInactive === 'number'
      ? battle.kickingInactive
      : Math.max(0, 90 - Math.floor((Date.now() - state.turnStartedAt) / 1000));

    const toggleSlot = slot => {
      if (isSubmitted) return;
      const idx = state.previewOrder.indexOf(slot);
      if (idx >= 0) {
        state.previewOrder.splice(idx, 1);
      } else if (state.previewOrder.length < chosenSize) {
        state.previewOrder.push(slot);
      }
      panel.forceUpdate();
    };

    const submitTeam = () => {
      if (isSubmitted || state.previewOrder.length < chosenSize) return;
      const sep = myMons.length >= 10 ? ',' : '';
      room.send('/choose team ' + state.previewOrder.join(sep));
    };

    const formatTitle = (battle.tier || 'Champions Battle') + ' · ' + (battle.gameType === 'doubles' ? I18N.t('doubleBattle') : I18N.t('singleBattle'));

    return h(
      'div',
      {class: 'pc-preview-overlay'},
      h(
        'div',
        {class: 'pc-preview-header'},
        h('div', {class: 'pc-preview-title'}, formatTitle),
        h(
          'div',
          {class: 'pc-preview-timer pc-interactive', 'data-href': 'battletimer', title: I18N.t('battleTimer')},
          ClockSvg(15),
          ' ',
          formatClock(timerSec)
        )
      ),
      h(
        'div',
        {class: 'pc-preview-columns'},
        // Left column: Player's 6 selectable Pokémon cards
        h(
          'div',
          {class: 'pc-preview-col'},
          h('div', {class: 'pc-preview-nameplate'}, (battle.nearSide && battle.nearSide.name) || I18N.t('playerDefault')),
          myMons.map((mon, idx) => {
            const slot = idx + 1;
            const pickIdx = activeOrder.indexOf(slot);
            const isPicked = pickIdx >= 0;
            const isLatest = slot === latestSlot;
            const itemName = mon.item ? I18N.itemName(mon.item) : '';
            const genderEl = mon.gender === 'M'
              ? h('span', {class: 'pc-gender pc-gender-m'}, '♂')
              : mon.gender === 'F'
                ? h('span', {class: 'pc-gender pc-gender-f'}, '♀')
                : null;
            return h(
              'button',
              {
                key: 'my-tp-' + slot,
                type: 'button',
                class:
                  'pc-preview-card has-tooltip' +
                  (isPicked ? ' pc-preview-picked' : '') +
                  (isLatest ? ' pc-preview-latest' : ''),
                'data-tooltip': 'switchpokemon|' + idx,
                disabled: isSubmitted,
                onClick: () => toggleSlot(slot),
              },
              h(
                'div',
                {class: 'pc-preview-card-left'},
                h('span', {class: 'pc-preview-order'}, isPicked ? String(pickIdx + 1) : ''),
                h(
                  'div',
                  {class: 'pc-preview-mon-meta'},
                  h('span', {class: 'pc-preview-mon-name'}, I18N.speciesName(mon)),
                  itemName && h('span', {class: 'pc-preview-mon-item'}, '@ ' + itemName)
                )
              ),
              h(
                'div',
                {class: 'pc-preview-card-right'},
                genderEl,
                renderPortrait(mon, 'pc-preview-sprite')
              )
            );
          }),
          // Bottom "3/3 | Done" capsule bar
          isSubmitted
            ? h(
                'div',
                {class: 'pc-preview-done-bar'},
                h('div', {class: 'pc-preview-counter'}, PokeballIconSvg(18), ' ' + I18N.t('waiting')),
                !choices.noCancel && !battle.hardcoreMode
                  ? h('button', {type: 'button', class: 'pc-preview-done-btn', 'data-cmd': '/cancel'}, I18N.t('cancel'))
                  : h('button', {type: 'button', class: 'pc-preview-done-btn', disabled: true}, I18N.t('locked'))
              )
            : h(
                'div',
                {class: 'pc-preview-done-bar'},
                h('div', {class: 'pc-preview-counter'}, PokeballIconSvg(18), ' ', order.length, '/', chosenSize),
                h(
                  'button',
                  {
                    type: 'button',
                    class: 'pc-preview-done-btn' + (order.length === chosenSize ? ' pc-ready' : ''),
                    disabled: order.length < chosenSize,
                    onClick: submitTeam,
                  },
                  order.length === chosenSize ? I18N.t('doneReady') : I18N.t('pickMore', {n: chosenSize - order.length})
                )
              )
        ),
        // Right column: Opponent's 6 translucent dark-plum cards with Type Icon Squares
        h(
          'div',
          {class: 'pc-preview-col pc-preview-col-opp'},
          h('div', {class: 'pc-preview-nameplate'}, (battle.farSide && battle.farSide.name) || I18N.t('opponentDefault')),
          oppMons.map((mon, idx) => {
            const types = getPokemonTypes(mon);
            const genderEl = mon.gender === 'M'
              ? h('span', {class: 'pc-gender pc-gender-m'}, '♂')
              : mon.gender === 'F'
                ? h('span', {class: 'pc-gender pc-gender-f'}, '♀')
                : null;
            return h(
              'div',
              {
                key: 'opp-tp-' + idx,
                class: 'pc-preview-opp-card has-tooltip',
                'data-tooltip': 'pokemon|1|' + idx,
              },
              h(
                'div',
                {class: 'pc-preview-opp-left'},
                renderPortrait(mon, 'pc-preview-sprite'),
                h('span', {class: 'pc-preview-opp-name'}, I18N.speciesName(mon))
              ),
              h(
                'div',
                {class: 'pc-preview-opp-right'},
                genderEl,
                h(
                  'div',
                  {class: 'pc-type-squares'},
                  types.map(t =>
                    h(
                      'span',
                      {key: t, class: 'pc-type-square pc-type-' + t.toLowerCase(), title: I18N.typeName(t)},
                      TypeIconSvg(t)
                    )
                  )
                )
              )
            );
          })
        )
      )
    );
  }

  // ---------- Omni Ring / Special Gimmick Trigger Buttons ----------
  function renderOmniRingRow(panel, room, moveRequest, choices) {
    if (!moveRequest) return null;
    const alreadyMega = choices.alreadyMega && !room.battle.format.allowMultipleMegas;
    const canMega = moveRequest.canMegaEvo && !alreadyMega;
    const canMegaX = moveRequest.canMegaEvoX && !alreadyMega;
    const canMegaY = moveRequest.canMegaEvoY && !alreadyMega;
    const canTera = moveRequest.canTerastallize;
    const canMax = moveRequest.canDynamax && !choices.alreadyMax;
    const canZ = moveRequest.zMoves && !choices.alreadyZ;
    const canUltra = moveRequest.canUltraBurst;

    if (!canMega && !canMegaX && !canMegaY && !canTera && !canMax && !canZ && !canUltra) return null;

    const toggle = key => {
      if (key === 'megax') {
        choices.current.megax = !choices.current.megax;
        choices.current.megay = false;
      } else if (key === 'megay') {
        choices.current.megay = !choices.current.megay;
        choices.current.megax = false;
      } else {
        choices.current[key] = !choices.current[key];
      }
      room.update(null);
    };

    const buttons = [];
    if (canMega) {
      buttons.push(
        h(
          'button',
          {
            key: 'mega',
            type: 'button',
            class: 'pc-omni-btn' + (choices.current.mega ? ' pc-armed' : ''),
            onClick: () => toggle('mega'),
          },
          MegaIconSvg(),
          choices.current.mega ? I18N.t('megaArmed') : I18N.t('megaPrompt')
        )
      );
    }
    if (canMegaX) {
      buttons.push(
        h(
          'button',
          {
            key: 'megax',
            type: 'button',
            class: 'pc-omni-btn' + (choices.current.megax ? ' pc-armed' : ''),
            onClick: () => toggle('megax'),
          },
          MegaIconSvg(),
          choices.current.megax ? I18N.t('megaXArmed') : I18N.t('megaXPrompt')
        )
      );
    }
    if (canMegaY) {
      buttons.push(
        h(
          'button',
          {
            key: 'megay',
            type: 'button',
            class: 'pc-omni-btn' + (choices.current.megay ? ' pc-armed' : ''),
            onClick: () => toggle('megay'),
          },
          MegaIconSvg(),
          choices.current.megay ? I18N.t('megaYArmed') : I18N.t('megaYPrompt')
        )
      );
    }
    if (canTera) {
      buttons.push(
        h(
          'button',
          {
            key: 'tera',
            type: 'button',
            class: 'pc-omni-btn' + (choices.current.tera ? ' pc-armed' : ''),
            onClick: () => toggle('tera'),
          },
          TypeIconSvg(canTera),
          choices.current.tera
            ? I18N.t('teraArmed', {type: I18N.typeName(canTera)})
            : I18N.t('teraPrompt', {type: I18N.typeName(canTera)})
        )
      );
    }
    if (canMax) {
      buttons.push(
        h(
          'button',
          {
            key: 'max',
            type: 'button',
            class: 'pc-omni-btn' + (choices.current.max ? ' pc-armed' : ''),
            onClick: () => toggle('max'),
          },
          choices.current.max ? I18N.t('dynamaxArmed') : moveRequest.gigantamax ? I18N.t('gigantamax') : I18N.t('dynamax')
        )
      );
    }
    if (canZ) {
      buttons.push(
        h(
          'button',
          {
            key: 'z',
            type: 'button',
            class: 'pc-omni-btn' + (choices.current.z ? ' pc-armed' : ''),
            onClick: () => toggle('z'),
          },
          choices.current.z ? I18N.t('zPowerArmed') : I18N.t('zPower')
        )
      );
    }
    if (canUltra) {
      buttons.push(
        h(
          'button',
          {
            key: 'ultra',
            type: 'button',
            class: 'pc-omni-btn' + (choices.current.ultra ? ' pc-armed' : ''),
            onClick: () => toggle('ultra'),
          },
          choices.current.ultra ? I18N.t('ultraBurstArmed') : I18N.t('ultraBurst')
        )
      );
    }

    return h('div', {class: 'pc-gimmick-row'}, buttons);
  }

  // ---------- 4 Stacked Champions Move Pills (Exact gallery-1.jpg Replica) ----------
  function renderMovePills(panel, room, request, choices, state) {
    const battle = room.battle;
    const dex = battle.dex;
    const moveRequest = choices.currentMoveRequest();
    if (!moveRequest) return null;

    const pokemonIndex = choices.index();
    const activeIndex = battle.mySide.n > 1 ? pokemonIndex + battle.pokemonControlled : pokemonIndex;
    const serverPokemon = request.side.pokemon[pokemonIndex];
    const valueTracker = new ModifiableValue(battle, battle.nearSide.active[activeIndex], serverPokemon);
    const tooltips = battle.scene.tooltips;
    const special = choices.moveSpecial(choices.current);

    let items = [];
    if (choices.current.max || (moveRequest.maxMoves && !moveRequest.canDynamax)) {
      const gmax = moveRequest.gigantamax && dex.moves.get(moveRequest.gigantamax);
      items = (moveRequest.moves || []).map((md, i) => {
        const move = dex.moves.get(md.name);
        const [moveType] = tooltips.getMoveTypeText(move, valueTracker, gmax || true);
        let maxData = moveRequest.maxMoves[i];
        if (maxData && maxData.name !== 'Max Guard') {
          maxData = tooltips.getMaxMoveFromType(moveType, gmax);
        }
        const maxMoveObj = dex.moves.get((maxData && maxData.name) || md.name);
        const gmaxTip = maxData && maxData.id && maxData.id.startsWith('gmax') ? '|' + maxData.id : '';
        return {
          name: TL(maxMoveObj),
          moveObj: maxMoveObj,
          type: moveType,
          cmd: '/move ' + (i + 1) + ' max',
          tooltip: 'maxmove|' + md.name + '|' + pokemonIndex + gmaxTip,
          pp: md.pp,
          maxpp: md.maxpp,
          disabled: Boolean(moveRequest.maxMoves[i] && moveRequest.maxMoves[i].disabled),
        };
      });
    } else if (choices.current.z && moveRequest.zMoves) {
      items = (moveRequest.moves || []).map((md, i) => {
        const zData = moveRequest.zMoves[i];
        if (!zData) return null;
        const specialMove = dex.moves.get(zData.name);
        const move = specialMove.exists ? specialMove : dex.moves.get(md.name);
        const [moveType] = tooltips.getMoveTypeText(move, valueTracker);
        let moveName = TL(move);
        if (zData.name.startsWith('Z-') && !moveName.startsWith('Z-')) moveName = 'Z-' + moveName;
        return {
          name: moveName,
          moveObj: move,
          type: moveType,
          cmd: '/move ' + (i + 1) + ' zmove',
          tooltip: 'zmove|' + md.name + '|' + pokemonIndex,
          pp: 1,
          maxpp: 1,
          disabled: false,
        };
      });
    } else {
      items = (moveRequest.moves || []).map((md, i) => {
        const move = dex.moves.get(md.name);
        const [moveType] = tooltips.getMoveTypeText(move, valueTracker);
        return {
          name: TL(move),
          moveObj: move,
          type: moveType,
          cmd: '/move ' + (i + 1) + special,
          tooltip: 'move|' + md.name + '|' + pokemonIndex,
          pp: md.pp,
          maxpp: md.maxpp,
          disabled: Boolean(md.disabled),
        };
      });
    }

    return h(
      Fragment,
      null,
      moveRequest.maybeDisabled &&
        h('div', {class: 'pc-warn-banner'}, panel.renderUIText('mightBeDisabled')),
      moveRequest.maybeLocked &&
        h(
          'div',
          {class: 'pc-warn-banner'},
          panel.renderUIText('mightBeLocked'),
          ' ',
          h('button', {type: 'button', class: 'pc-action-pill', 'data-cmd': '/choose testfight'}, I18N.t('tryFight'))
        ),
      renderOmniRingRow(panel, room, moveRequest, choices),
      h(
        'div',
        {class: 'pc-moves-stack'},
        items.map((it, idx) => {
          if (!it) return null;
          const eff = computeEffectivenessMeta(battle, it.moveObj, it.type, valueTracker, activeIndex);
          const cat = (it.moveObj && it.moveObj.category) || 'Status';
          const catCls = cat === 'Physical' ? 'pc-cat-physical' : cat === 'Special' ? 'pc-cat-special' : 'pc-cat-status';
          const catShort = cat === 'Physical' ? I18N.t('catPhy') : cat === 'Special' ? I18N.t('catSpc') : I18N.t('catSta');
          const bp = it.moveObj && it.moveObj.basePower ? I18N.t('bpLabel', {v: it.moveObj.basePower}) : '';
          const acc = it.moveObj && it.moveObj.accuracy === true
            ? I18N.t('accLabel', {v: '—'})
            : it.moveObj && it.moveObj.accuracy
              ? I18N.t('accLabel', {v: it.moveObj.accuracy + '%'})
              : '';
          const descText = it.moveObj ? I18N.moveShortDesc(it.moveObj) : '';
          return h(
            'button',
            {
              key: 'mv-' + idx,
              type: 'button',
              class: 'pc-move-pill has-tooltip',
              'data-cmd': it.disabled ? '' : it.cmd,
              'data-tooltip': it.tooltip,
              disabled: it.disabled,
              'aria-disabled': it.disabled,
            },
            h('span', {class: 'pc-type-badge pc-type-' + String(it.type || 'normal').toLowerCase()}, TypeIconSvg(it.type)),
            h(
              'div',
              {class: 'pc-move-center'},
              h(
                'div',
                {class: 'pc-move-name-plate'},
                h('span', {class: 'pc-move-name'}, it.name),
                state.showMoveInfo && h('span', {class: 'pc-move-cat ' + catCls}, catShort)
              ),
              h(
                'div',
                {class: 'pc-move-eff ' + eff.cls},
                h('span', null, eff.icon),
                h('span', null, eff.label),
                state.showMoveInfo && bp && h('span', {style: 'margin-left:6px;opacity:0.9'}, bp),
                state.showMoveInfo && acc && h('span', {style: 'margin-left:4px;opacity:0.85'}, acc)
              ),
              state.showMoveInfo && descText &&
                h('div', {class: 'pc-move-extra-info'}, descText)
            ),
            h(
              'div',
              {class: 'pc-move-pp'},
              h('span', {class: 'pc-move-pp-cur'}, it.maxpp ? String(it.pp) : '—'),
              it.maxpp && h('span', {class: 'pc-move-pp-max'}, '/' + it.maxpp)
            )
          );
        })
      )
    );
  }

  // ---------- Switch / Party Roster Cards ----------
  function renderSwitchCards(panel, room, request, choices, ignoreTrapping) {
    const numActive = choices.requestLength();
    const mr = choices.currentMoveRequest();
    const maybeTrapped = !ignoreTrapping && mr && mr.maybeTrapped;
    const trapped = !ignoreTrapping && !maybeTrapped && mr && mr.trapped;
    const isReviving = choices.isReviving();
    const mons = (request.side && request.side.pokemon) || [];

    return h(
      'div',
      {class: 'pc-switch-stack'},
      maybeTrapped && h('div', {class: 'pc-warn-banner'}, panel.renderUIText('mightBeTrapped')),
      trapped && h('div', {class: 'pc-warn-banner'}, panel.renderUIText('cantSwitchTrapped')),
      mons.map((mon, idx) => {
        const isActive = idx < numActive;
        const alreadyChosen = choices.alreadySwitchingIn.includes(idx + 1);
        let cantSwitch = trapped || isActive || alreadyChosen || mon.fainted;
        if (isReviving) cantSwitch = !mon.fainted || alreadyChosen;
        const pct = getHpPct(mon);
        const hpCls = getHpColorClass(mon);
        const tag = mon.fainted
          ? I18N.t('fainted')
          : isActive
            ? I18N.t('active')
            : alreadyChosen
              ? I18N.t('selected')
              : mon.status
                ? I18N.statusName(mon.status)
                : '';
        return h(
          'button',
          {
            key: 'sw-' + idx,
            type: 'button',
            class: 'pc-switch-card has-tooltip' + (isActive ? ' pc-is-active-mon' : ''),
            'data-cmd': cantSwitch ? '' : '/switch ' + (idx + 1),
            'data-tooltip': 'switchpokemon|' + idx,
            disabled: cantSwitch,
          },
          renderPortrait(mon, 'pc-switch-sprite'),
          h(
            'div',
            {class: 'pc-switch-info'},
            h(
              'div',
              {class: 'pc-switch-top'},
              h('span', {class: 'pc-switch-name'}, I18N.speciesName(mon)),
              tag && h('span', {class: 'pc-switch-tag'}, tag)
            ),
            h('div', {class: 'pc-switch-hpbar ' + hpCls}, h('span', {style: {width: pct.toFixed(1) + '%'}}))
          ),
          h('div', {class: 'pc-switch-hp-txt'}, mon.fainted ? '0/' + (mon.maxhp || 0) : mon.hp + '/' + mon.maxhp)
        );
      })
    );
  }

  // ---------- Doubles Target Chooser ----------
  function renderTargetChooser(panel, room, request, choices) {
    const battle = room.battle;
    const moveObj = choices.currentMove();
    let moveTarget = moveObj && moveObj.target;
    if ((moveTarget === 'adjacentAlly' || moveTarget === 'adjacentFoe') && battle.gameType === 'freeforall') {
      moveTarget = 'normal';
    }
    const moveChoice = choices.stringChoice(choices.current);
    const userSlot = choices.index() + Math.floor(battle.mySide.n / 2) * battle.pokemonControlled;
    const userSlotCross = battle.farSide.active.length - 1 - userSlot;

    return h(
      'div',
      {class: 'pc-switch-stack'},
      h(
        'div',
        {class: 'pc-waiting-card', style: 'padding:8px 12px'},
        h(
          'div',
          {style: 'display:flex;align-items:center;justify-content:space-between;gap:8px'},
          h('strong', {style: 'font-size:12px;color:#ddff38'}, I18N.t('selectTarget', {move: (moveObj && I18N.moveName(moveObj)) || I18N.t('effMove')})),
          h('button', {type: 'button', class: 'pc-action-pill pc-secondary', 'data-cmd': '/cancelone'}, I18N.t('back'))
        )
      ),
      battle.farSide.active
        .map((pokemon, i) => {
          let disabled = false;
          if (moveTarget === 'adjacentAlly' || moveTarget === 'adjacentAllyOrSelf') disabled = true;
          else if (moveTarget === 'normal' || moveTarget === 'adjacentFoe') {
            if (Math.abs(userSlotCross - i) > 1) disabled = true;
          }
          if (pokemon && pokemon.fainted) pokemon = null;
          return h(
            'button',
            {
              key: 'tgt-foe-' + i,
              type: 'button',
              class: 'pc-switch-card has-tooltip',
              disabled: disabled || !pokemon,
              'data-cmd': disabled || !pokemon ? '' : '/' + moveChoice + ' +' + (i + 1),
              'data-tooltip': 'activepokemon|1|' + i,
            },
            pokemon && renderPortrait(pokemon, 'pc-switch-sprite'),
            h('div', {class: 'pc-switch-info'}, h('span', {class: 'pc-switch-name'}, pokemon ? I18N.t('foePrefix', {name: I18N.speciesName(pokemon)}) : I18N.t('emptySlot')))
          );
        })
        .reverse(),
      battle.nearSide.active.map((pokemon, i) => {
        let disabled = false;
        if (moveTarget === 'adjacentFoe') disabled = true;
        else if (moveTarget === 'normal' || moveTarget === 'adjacentAlly' || moveTarget === 'adjacentAllyOrSelf') {
          if (Math.abs(userSlot - i) > 1) disabled = true;
        }
        if (moveTarget !== 'adjacentAllyOrSelf' && userSlot === i) disabled = true;
        if (pokemon && pokemon.fainted) pokemon = null;
        return h(
          'button',
          {
            key: 'tgt-ally-' + i,
            type: 'button',
            class: 'pc-switch-card has-tooltip',
            disabled: disabled || !pokemon,
            'data-cmd': disabled || !pokemon ? '' : '/' + moveChoice + ' -' + (i + 1),
            'data-tooltip': 'activepokemon|0|' + i,
          },
          pokemon && renderPortrait(pokemon, 'pc-switch-sprite'),
          h('div', {class: 'pc-switch-info'}, h('span', {class: 'pc-switch-name'}, pokemon ? I18N.t('allyPrefix', {name: I18N.speciesName(pokemon)}) : I18N.t('emptySlot')))
        );
      })
    );
  }

  // ---------- Right Command Zone (Info Stack + Moves / Switch / Waiting) ----------
  function renderRightCommandZone(panel, room, state) {
    const battle = room.battle;
    if (!battle || battle.ended) return null;

    const request = room.request;
    const choices = room.choices;
    const isPlaying = Boolean(room.side && request);
    const atEnd = battle.atQueueEnd;

    // Personal clock
    const personalSec = typeof battle.kickingInactive === 'number'
      ? battle.kickingInactive
      : Math.floor((Date.now() - state.turnStartedAt) / 1000);
    const timerTicking = Boolean(battle.kickingInactive && request && request.requestType !== 'wait' && choices && !choices.isDone());
    const timeValCls = timerTicking && typeof battle.kickingInactive === 'number'
      ? battle.kickingInactive <= 10
        ? 'pc-your-time-val pc-time-crit'
        : battle.kickingInactive <= 20
          ? 'pc-your-time-val pc-time-warn'
          : 'pc-your-time-val'
      : 'pc-your-time-val';

    // Reset tab back to 'move' when a new turn request arrives
    if (request && request.rqid !== state.lastRequestRqid) {
      state.lastRequestRqid = request.rqid;
      state.cmdTab = request.requestType === 'switch' ? 'switch' : 'move';
      state.turnStartedAt = Date.now();
    }

    const infoStack = h(
      'div',
      {class: 'pc-info-ribbon-stack'},
      h(
        'button',
        {
          type: 'button',
          class: 'pc-info-ribbon' + (state.showBattleInfo ? ' pc-active' : ''),
          onClick: () => {
            state.showBattleInfo = !state.showBattleInfo;
            panel.forceUpdate();
          },
        },
        h('span', {class: 'pc-keycap'}, 'X'),
        h('span', null, I18N.t('battleInfo'))
      ),
      h(
        'button',
        {
          type: 'button',
          class: 'pc-info-ribbon' + (state.showMoveInfo ? ' pc-active' : ''),
          onClick: () => {
            state.showMoveInfo = !state.showMoveInfo;
            panel.forceUpdate();
          },
        },
        h('span', {class: 'pc-keycap'}, 'Y'),
        h('span', null, I18N.t('moveInfo'))
      ),
      h(
        'div',
        {class: 'pc-your-time pc-interactive', 'data-href': 'battletimer', title: I18N.t('battleTimer')},
        h('span', {class: 'pc-your-time-label'}, battle.kickingInactive ? I18N.t('yourTime') : I18N.t('turnTime')),
        h('span', {class: timeValCls}, ClockSvg(13), ' ', formatClock(personalSec))
      )
    );

    // Spectator / Replay playback controls
    if (!isPlaying) {
      if (!battle.stepQueue || !battle.stepQueue.length) return null;
      return h(
        'div',
        {class: 'pc-right-command-zone'},
        infoStack,
        h(
          'div',
          {class: 'pc-waiting-card'},
          h(
            'div',
            {style: 'display:flex;flex-wrap:wrap;gap:6px;justify-content:center'},
            battle.paused || battle.atQueueEnd
              ? h('button', {type: 'button', class: 'pc-action-pill pc-primary', 'data-cmd': '/play'}, I18N.t('play'))
              : h('button', {type: 'button', class: 'pc-action-pill', 'data-cmd': '/pause'}, I18N.t('pause')),
            !battle.hardcoreMode && h('button', {type: 'button', class: 'pc-action-pill pc-secondary', 'data-cmd': '/ffto -1'}, I18N.t('prev')),
            !battle.hardcoreMode && h('button', {type: 'button', class: 'pc-action-pill pc-secondary', 'data-cmd': '/ffto +1'}, I18N.t('next')),
            h('button', {type: 'button', class: 'pc-action-pill pc-secondary', 'data-cmd': '/switchsides'}, I18N.t('flip'))
          )
        )
      );
    }

    // Animation playing → show clean Skip pill
    if (!atEnd) {
      return h(
        'div',
        {class: 'pc-right-command-zone'},
        infoStack,
        !battle.hardcoreMode &&
          h('button', {type: 'button', class: 'pc-action-pill', 'data-cmd': '/ffto end'}, I18N.t('skipAnim'))
      );
    }

    if (!choices) return null;
    if (choices.request !== request) {
      room.choices = new BattleChoiceBuilder(request);
      room.overlayActive = null;
    }
    const activeChoices = room.choices;

    // Waiting for opponent after submitting move/switch
    if (activeChoices.isDone()) {
      const oldSummary = panel.renderOldChoices(request, activeChoices, true);
      return h(
        'div',
        {class: 'pc-right-command-zone'},
        infoStack,
        h(
          'div',
          {class: 'pc-waiting-card'},
          h('div', {class: 'pc-waiting-title'}, h('span', {class: 'pc-spinner-dot'}), I18N.t('waitingOpponent')),
          oldSummary && h('div', {class: 'pc-waiting-choice'}, oldSummary),
          !activeChoices.noCancel && !battle.hardcoreMode &&
            h('button', {type: 'button', class: 'pc-action-pill pc-secondary', 'data-cmd': '/cancel'}, I18N.t('cancelChoice'))
        )
      );
    }

    if (request.side) {
      battle.myPokemon = request.side.pokemon;
      panel.team = request.side.pokemon;
    }

    // Doubles target chooser
    if (request.requestType === 'move' && activeChoices.current && activeChoices.current.move) {
      return h(
        'div',
        {class: 'pc-right-command-zone'},
        infoStack,
        renderTargetChooser(panel, room, request, activeChoices)
      );
    }

    // Forced switch (fainted / pivot)
    if (request.requestType === 'switch') {
      const activeMon = request.side.pokemon[activeChoices.index()];
      const prompt = activeChoices.isReviving()
        ? I18N.t('revivePrompt')
        : activeMon
          ? I18N.t('switchPromptFor', {name: I18N.speciesName(activeMon)})
          : I18N.t('switchPrompt');
      return h(
        'div',
        {class: 'pc-right-command-zone'},
        infoStack,
        h('div', {class: 'pc-warn-banner', style: 'background:rgba(82,72,216,0.55);border-color:#ddff38;color:#fff'}, prompt),
        renderSwitchCards(panel, room, request, activeChoices, true)
      );
    }

    // Normal Move Turn: Fight / Pokémon tab toggle + 4 Move Pills OR Switch Cards
    if (request.requestType === 'move') {
      const activeMon = request.side.pokemon[activeChoices.index()];
      const canShift = battle.gameType === 'triples' && activeChoices.index() !== 1;
      return h(
        'div',
        {class: 'pc-right-command-zone'},
        infoStack,
        !activeChoices.isEmpty() &&
          h('div', {class: 'pc-waiting-card', style: 'padding:6px 10px'}, h('div', {class: 'pc-waiting-choice'}, panel.renderOldChoices(request, activeChoices, true))),
        h(
          'div',
          {class: 'pc-cmd-tabs'},
          h(
            'button',
            {
              type: 'button',
              class: 'pc-cmd-tab' + (state.cmdTab === 'move' ? ' pc-active' : ''),
              onClick: () => {
                state.cmdTab = 'move';
                panel.forceUpdate();
              },
            },
            I18N.t('fightTab')
          ),
          h(
            'button',
            {
              type: 'button',
              class: 'pc-cmd-tab' + (state.cmdTab === 'switch' ? ' pc-active' : ''),
              onClick: () => {
                state.cmdTab = 'switch';
                panel.forceUpdate();
              },
            },
            I18N.t('switchTab')
          )
        ),
        state.cmdTab === 'move'
          ? renderMovePills(panel, room, request, activeChoices, state)
          : h(
              Fragment,
              null,
              canShift && h('button', {type: 'button', class: 'pc-action-pill', 'data-cmd': '/shift'}, I18N.t('moveToCenter')),
              renderSwitchCards(panel, room, request, activeChoices, false)
            ),
        activeMon && activeChoices.index() > 0 &&
          h('div', {style: 'font-size:11px;color:#ddff38;font-weight:800'}, I18N.t('actingMon', {name: I18N.speciesName(activeMon)}))
      );
    }

    return null;
  }

  // ---------- Battle Info Modal ([X] Battle Info) ----------
  function renderBattleInfoModal(panel, room, state) {
    if (!state.showBattleInfo || !room.battle) return null;
    const battle = room.battle;
    const weather = getWeatherInfo(battle);
    const pws = getPseudoWeatherChips(battle);
    const nearConds = getSideConditionTags(battle.nearSide);
    const farConds = getSideConditionTags(battle.farSide);

    const renderMonRow = (mon, isOpp) => {
      if (!mon || mon.fainted) return null;
      const types = getPokemonTypes(mon);
      const boosts = formatBoostChips(mon);
      const volatiles = Object.keys(mon.volatiles || {}).filter(k => !k.startsWith('move:'));
      const serverMon = !isOpp ? findMatchingServerPokemon(room, mon) : null;
      const rawAbility = (serverMon && (serverMon.ability || serverMon.baseAbility)) || mon.ability || mon.baseAbility || '';
      const abilityName = rawAbility ? I18N.abilityName(rawAbility) : I18N.t('unknown');
      const rawItem = (serverMon && serverMon.item) || mon.item || '';
      const itemName = rawItem
        ? I18N.itemName(rawItem)
        : mon.prevItem
          ? I18N.t('usedItem', {item: I18N.itemName(mon.prevItem)})
          : I18N.t('unknown');
      return h(
        'div',
        {key: (isOpp ? 'bo-' : 'bm-') + mon.slot, class: 'pc-info-mon-row'},
        renderPortrait(mon, ''),
        h(
          'div',
          {class: 'pc-info-kv'},
          h('div', null, h('strong', null, I18N.speciesName(mon)), ' · ', types.map(tp => I18N.typeName(tp)).join(' / '), mon.status ? ' [' + I18N.statusName(mon.status) + ']' : ''),
          h('div', null, I18N.t('abilityLabel'), abilityName, ' · ', I18N.t('itemLabel'), itemName),
          boosts.length > 0 && h('div', null, I18N.t('boostsLabel'), boosts.map(b => b.text).join(', ')),
          volatiles.length > 0 && h('div', null, I18N.t('effectsLabel'), volatiles.map(v => I18N.effectName(v)).join(', '))
        )
      );
    };

    return h(
      'div',
      {
        class: 'pc-modal-backdrop',
        onClick: ev => {
          if (ev.target === ev.currentTarget) {
            state.showBattleInfo = false;
            panel.forceUpdate();
          }
        },
      },
      h(
        'div',
        {class: 'pc-info-modal'},
        h(
          'div',
          {class: 'pc-info-modal-head'},
          h('span', {class: 'pc-info-modal-title'}, I18N.t('battleInfoTitle') + ' (' + I18N.t('turnNum', {n: Math.max(0, battle.turn)}) + ')'),
          h(
            'div',
            {style: 'display:flex;gap:8px'},
            h(
              'button',
              {
                type: 'button',
                class: 'pc-action-pill pc-secondary',
                onClick: () => {
                  state.showBattleInfo = false;
                  state.showLogDrawer = true;
                  panel.forceUpdate();
                  setTimeout(() => panel.pcSyncScale(), 260);
                },
              },
              I18N.t('viewLog')
            ),
            h(
              'button',
              {
                type: 'button',
                class: 'pc-action-pill pc-primary',
                onClick: () => {
                  state.showBattleInfo = false;
                  panel.forceUpdate();
                },
              },
              TL(['[Close]']) + ' [X]'
            )
          )
        ),
        h(
          'div',
          {class: 'pc-info-modal-body'},
          h(
            'div',
            {class: 'pc-info-section pc-info-section-full'},
            h('h4', null, I18N.t('fieldLabel').replace(/[:：]\s*$/, '')),
            h(
              'div',
              {class: 'pc-field-chips', style: 'justify-content:flex-start'},
              weather ? h('span', {class: 'pc-field-chip ' + weather.chipCls}, weather.label) : h('span', {class: 'pc-field-chip'}, I18N.t('weatherLabel') + I18N.t('weatherClear')),
              pws.map(p => h('span', {key: p.id, class: 'pc-field-chip ' + p.chipCls}, p.label))
            )
          ),
          h(
            'div',
            {class: 'pc-info-section'},
            h('h4', null, (battle.nearSide && battle.nearSide.name) || I18N.t('yourSide')),
            (battle.nearSide && battle.nearSide.active || []).map(m => renderMonRow(m, false)),
            nearConds.length
              ? h('div', {class: 'pc-side-conds'}, nearConds.map(c => h('span', {key: c.key, class: 'pc-side-cond-tag'}, c.label)))
              : h('div', {class: 'pc-info-kv', style: 'opacity:0.7'}, I18N.t('noHazards'))
          ),
          h(
            'div',
            {class: 'pc-info-section'},
            h('h4', null, (battle.farSide && battle.farSide.name) || I18N.t('oppSide')),
            (battle.farSide && battle.farSide.active || []).map(m => renderMonRow(m, true)),
            farConds.length
              ? h('div', {class: 'pc-side-conds'}, farConds.map(c => h('span', {key: c.key, class: 'pc-side-cond-tag'}, c.label)))
              : h('div', {class: 'pc-info-kv', style: 'opacity:0.7'}, I18N.t('noHazards'))
          )
        )
      )
    );
  }

  // ---------- Post-Battle Match Result & Export Overlay ----------
  function renderEndOverlay(panel, room, state) {
    const battle = room.battle;
    if (!battle || !battle.ended) return null;
    if (state.hideEndBanner) return null;

    const winner = extractWinnerName(battle);
    let headline = I18N.t('battleEnded');
    let headlineCls = 'pc-neutral';
    let sub = '';

    if (winner === '__TIE__') {
      headline = I18N.t('draw');
      sub = I18N.t('drawSub');
    } else if (winner) {
      sub = I18N.t('wonSub', {winner});
      if (room.side && battle.mySide) {
        if (toID(winner) === toID(battle.mySide.name)) {
          headline = I18N.t('victory');
          headlineCls = 'pc-win';
        } else {
          headline = I18N.t('defeat');
          headlineCls = 'pc-lose';
        }
      } else {
        headline = I18N.t('matchComplete');
      }
    }

    const isLocalBattle = Boolean(
      !room.isImportedReplay && room.connectMode !== null && /^battle-[a-zA-Z0-9-]+$/.test(room.id)
    );
    const rid = encodeURIComponent(room.id);

    return h(
      'div',
      {class: 'pc-end-overlay'},
      h(
        'div',
        {class: 'pc-end-card'},
        h('div', {class: 'pc-end-kicker'}, battle.tier || 'Pokémon Champions'),
        h('h2', {class: 'pc-end-headline ' + headlineCls}, headline),
        sub && h('div', {class: 'pc-end-sub'}, sub),
        h(
          'div',
          {class: 'pc-end-actions'},
          room.side &&
            h(
              'button',
              {
                type: 'button',
                class: 'pc-action-pill pc-primary',
                'data-cmd': '/closeand /challenge ' + battle.farSide.id + ',' + battle.tier,
              },
              I18N.t('rematch')
            ),
          room.side &&
            h('button', {type: 'button', class: 'pc-action-pill', 'data-cmd': '/close'}, I18N.t('mainMenu')),
          h(
            'button',
            {
              type: 'button',
              class: 'pc-action-pill pc-secondary',
              onClick: () => {
                state.hideEndBanner = true;
                room.send('/play');
                panel.forceUpdate();
              },
            },
            I18N.t('replayBtn')
          ),
          h(
            'button',
            {
              type: 'button',
              class: 'pc-action-pill pc-secondary',
              onClick: () => {
                state.hideEndBanner = true;
                state.showLogDrawer = true;
                panel.forceUpdate();
                setTimeout(() => panel.pcSyncScale(), 260);
              },
            },
            I18N.t('viewLog')
          )
        ),
        h(
          'div',
          {class: 'pc-end-actions'},
          h(
            'a',
            {
              onClick: panel.handleDownloadReplay,
              href: '//' + Config.routes.replays + '/download',
              class: 'pc-action-pill pc-secondary',
            },
            I18N.t('downloadHtml')
          ),
          isLocalBattle &&
            h(
              'a',
              {href: '/export-pkai/' + rid + '.pkai.gz', download: room.id + '.pkai.gz', class: 'pc-action-pill pc-secondary'},
              I18N.t('exportPkaiGz')
            ),
          isLocalBattle &&
            h(
              'a',
              {href: '/export-pkai/' + rid + '.pkai', download: room.id + '.pkai', class: 'pc-action-pill pc-secondary'},
              I18N.t('exportPkai')
            )
        )
      )
    );
  }

  // ---------- Main BattlePanel Render Override ----------
  BattlePanel.prototype.render = function render() {
    const state = ensureUIState(this);
    if (state.classicMode) {
      return origRender.call(this);
    }

    const room = this.props.room;
    const battle = room.battle;
    const id = 'room-' + room.id;
    const logClass =
      'battle-log hasuserlist' +
      (room.isPlaying() || (battle && battle.hardcoreMode) ? '' : ' battle-seekable');
    const hardcoreStyle =
      battle && battle.hardcoreMode
        ? h('style', {
            dangerouslySetInnerHTML: {
              __html: '#' + id + ' .battle .turn, #' + id + ' .battle-history { display: none !important; }',
            },
          })
        : null;

    // Reset end-banner dismissal if replaying/new battle
    if (battle && !battle.ended && state.hideEndBanner) {
      state.hideEndBanner = false;
    }
    if (battle && battle.turn !== state.lastTurnSeen) {
      state.lastTurnSeen = battle.turn;
      state.turnStartedAt = Date.now();
    }

    const isTeamPreview = Boolean(
      battle && !battle.ended && room.side && room.request && room.request.requestType === 'team' && battle.atQueueEnd
    );

    const weather = getWeatherInfo(battle);
    const pws = getPseudoWeatherChips(battle);
    const tintClasses = ['pc-arena-tint'];
    if (weather && weather.tintCls) tintClasses.push(weather.tintCls);
    for (const pw of pws) {
      if (pw.tintCls) tintClasses.push(pw.tintCls);
    }

    const nearConds = battle ? getSideConditionTags(battle.nearSide) : [];
    const farConds = battle ? getSideConditionTags(battle.farSide) : [];
    const matchSec = typeof (battle && battle.totalTimeLeft) === 'number' && battle.totalTimeLeft > 0
      ? battle.totalTimeLeft
      : Math.floor((Date.now() - state.matchStartedAt) / 1000);

    const muted = typeof BattleSound !== 'undefined' && Boolean(BattleSound.muted);

    return h(
      PSPanelWrapper,
      {room: room, focusClick: true, noScroll: 'hidden'},
      hardcoreStyle,
      h(
        'div',
        {class: 'pc-battle-room' + (isTeamPreview ? ' pc-is-preview' : '')},
        // Full-viewport centered 16:9 esports stage
        h(
          'div',
          {class: 'pc-stage-shell' + (state.showLogDrawer ? ' pc-log-open' : '')},
          h(
            'div',
            {class: 'pc-stage'},
            // 1. Pokémon Champions Stadium / Training Court Backdrop
            h('div', {class: 'pc-arena-bg' + (isTeamPreview ? ' pc-arena-preview' : '')}),
            // 2. Dynamic Weather / Terrain Atmospheric Overlay
            h('div', {class: tintClasses.join(' ')}),
            // 3. Scaled Native PS BattleScene Sprites & Move FX (Always mounted at stable path!)
            h('div', {class: 'pc-scene-mount'}, h(BattleDiv, {room: room})),
            // 4. Crisp High-DPI Pokémon Champions HUD Overlay
            h(
              'div',
              {class: 'pc-hud-layer'},
              // Top-Left Quick Action Pill
              h(
                'div',
                {class: 'pc-top-left-bar'},
                h(
                  'div',
                  {class: 'pc-pill-cluster'},
                  h(
                    'button',
                    {
                      type: 'button',
                      class: 'pc-icon-btn pc-danger',
                      title: room.isPlaying() ? I18N.t('forfeitLeave') : I18N.t('closeBattle'),
                      onClick: ev => {
                        if (room.isPlaying()) {
                          PS.join('forfeitbattle', {parentElem: ev.currentTarget, parentRoomid: room.id});
                        } else {
                          room.send('/close');
                        }
                      },
                    },
                    h('i', {class: 'fa fa-sign-out', 'aria-hidden': true})
                  ),
                  h('span', {class: 'pc-divider-v'}),
                  h(
                    'button',
                    {
                      type: 'button',
                      class: 'pc-icon-btn',
                      title: muted ? I18N.t('unmuteSound') : I18N.t('muteSound'),
                      onClick: () => {
                        if (typeof BattleSound !== 'undefined' && BattleSound.setMute) {
                          BattleSound.setMute(!muted);
                          this.forceUpdate();
                        }
                      },
                    },
                    h('i', {class: muted ? 'fa fa-volume-off' : 'fa fa-volume-up', 'aria-hidden': true})
                  ),
                  h('span', {class: 'pc-divider-v'}),
                  h(
                    'button',
                    {
                      type: 'button',
                      class: 'pc-icon-btn' + (state.showLogDrawer ? ' pc-active' : ''),
                      title: I18N.t('toggleLog'),
                      onClick: () => {
                        state.showLogDrawer = !state.showLogDrawer;
                        this.forceUpdate();
                        setTimeout(() => this.pcSyncScale(), 260);
                      },
                    },
                    h('i', {class: 'fa fa-list-ul', 'aria-hidden': true}),
                    ' ' + I18N.t('logBtn')
                  ),
                  h('span', {class: 'pc-divider-v'}),
                  h(
                    'button',
                    {
                      type: 'button',
                      class: 'pc-icon-btn',
                      title: I18N.t('switchToClassic'),
                      onClick: () => {
                        state.classicMode = true;
                        this.forceUpdate();
                      },
                    },
                    'PS'
                  )
                )
              ),

              // Top-Center Turn Badge & Field Effects (hidden during Team Preview)
              battle && !isTeamPreview &&
                h(
                  'div',
                  {class: 'pc-top-center'},
                  h(
                    'div',
                    {class: 'pc-turn-badge'},
                    h('span', null, battle.turn > 0 ? I18N.t('turnNum', {n: battle.turn}) : I18N.t('ready')),
                    battle.tier && h('span', {class: 'pc-turn-format'}, battle.tier)
                  ),
                  (weather || pws.length > 0) &&
                    h(
                      'div',
                      {class: 'pc-field-chips'},
                      weather && h('span', {class: 'pc-field-chip ' + weather.chipCls}, weather.label),
                      pws.map(p => h('span', {key: p.id, class: 'pc-field-chip ' + p.chipCls}, p.label))
                    )
                ),

              // Opponent Active HUD + Pokéballs + Match Timer (Top-Right, matches gallery-1.jpg)
              battle && !isTeamPreview && battle.farSide &&
                h(
                  'div',
                  {class: 'pc-opp-hud-cluster'},
                  h(
                    'div',
                    {class: 'pc-active-cards-row'},
                    (battle.farSide.active || []).map((mon, idx) => renderActiveHudCard(room, mon, true, idx))
                  ),
                  renderPokeballs(battle.farSide, true, battle.teamPreviewCount),
                  h('div', {class: 'pc-match-clock'}, ClockSvg(13), ' ', formatClock(matchSec)),
                  farConds.length > 0 &&
                    h('div', {class: 'pc-side-conds', style: 'justify-content:flex-end'}, farConds.map(c => h('span', {key: c.key, class: 'pc-side-cond-tag'}, c.label)))
                ),

              // Player Active HUD + Pokéballs (Bottom-Left, matches gallery-1.jpg)
              battle && !isTeamPreview && battle.nearSide &&
                h(
                  'div',
                  {class: 'pc-player-hud-cluster'},
                  nearConds.length > 0 &&
                    h('div', {class: 'pc-side-conds'}, nearConds.map(c => h('span', {key: c.key, class: 'pc-side-cond-tag'}, c.label))),
                  renderPokeballs(battle.nearSide, false, battle.teamPreviewCount),
                  h(
                    'div',
                    {class: 'pc-active-cards-row'},
                    (battle.nearSide.active || []).map((mon, idx) => renderActiveHudCard(room, mon, false, idx))
                  )
                ),

              // Team Preview Overlay (gallery-3.jpg) OR Right Command Stack (gallery-1.jpg)
              isTeamPreview
                ? renderTeamPreview(this, room, room.request, room.choices || new BattleChoiceBuilder(room.request), state)
                : renderRightCommandZone(this, room, state),

              // Connect / Room Error
              this.renderConnectError(),

              // Post-Battle Victory / Defeat Overlay (with Rematch + .pkai export)
              renderEndOverlay(this, room, state),

              // Battle Info Modal ([X])
              renderBattleInfoModal(this, room, state)
            )
          )
        ),

        // Slide-Over Battle Log & Chat Drawer (Always mounted so room.log stays live!)
        h(
          'aside',
          {class: 'pc-log-drawer' + (state.showLogDrawer ? ' pc-open' : '')},
          h(
            'div',
            {class: 'pc-log-drawer-head'},
            h('strong', null, I18N.t('logDrawerTitle')),
            h(
              'button',
              {
                type: 'button',
                class: 'pc-icon-btn',
                onClick: () => {
                  state.showLogDrawer = false;
                  this.forceUpdate();
                  setTimeout(() => this.pcSyncScale(), 260);
                },
              },
              h('i', {class: 'fa fa-times', 'aria-hidden': true})
            )
          ),
          h(
            'div',
            {class: 'pc-log-drawer-body'},
            h(ChatLog, {class: logClass, room: room, noSubscription: true, hasPreempt: true}),
            this.renderChatEntry(0, true)
          )
        )
      )
    );
  };

  // Allow switching back to Champions UI when in Classic mode via a floating button
  const origRenderControls = BattlePanel.prototype.renderControls;
  BattlePanel.prototype.renderControls = function renderControls() {
    const base = origRenderControls.apply(this, arguments);
    const state = ensureUIState(this);
    if (!state.classicMode) return base;
    return h(
      Fragment,
      null,
      h(
        'div',
        {style: 'padding:4px 8px 0'},
        h(
          'button',
          {
            type: 'button',
            class: 'button',
            style: 'background:#554ae0;color:#fff;border-color:#c8f700;font-weight:bold',
            onClick: () => {
              state.classicMode = false;
              this.forceUpdate();
            },
          },
          I18N.t('switchToChampions')
        )
      ),
      base
    );
  };
})();
