// Use Showdown's modern Preact client with local guest login and Pokax team picker.
Dex.resourcePrefix = 'https://play.pokemonshowdown.com/';
Dex.fxPrefix = Dex.resourcePrefix + 'fx/';
PS.user.unsupportedTestclientLogin = false;

let autoLoginNum = 1;
const tryAutoLogin = () => {
  autoLoginNum = 1;
  PS.send('/trn Player,0');
};

PSLoginServer.rawQuery = () => Promise.resolve(null);
PSLoginServer.query = act => {
  if (act === 'upkeep') tryAutoLogin();
  return Promise.resolve(null);
};

PS.user.login = function (name) {
  name = String(name || '').replace(/[|,;]+/g, '').trim();
  if (!toID(name)) {
    this.updateLogin({error: 'Usernames must contain at least one letter.'});
    return;
  }
  this.loggingIn = null;
  PS.send('/trn ' + name + ',0');
  PS.leave('login');
};

let autoClosedLobby = false;
const origReceive = PS.receive.bind(PS);
PS.receive = function (data) {
  if (typeof data === 'string' && data.startsWith('|nametaken|') && !PS.user.named && autoLoginNum < 20) {
    autoLoginNum += 1;
    PS.send('/trn Player' + autoLoginNum + ',0');
    return;
  }
  const res = origReceive(data);
  if (!autoClosedLobby && typeof data === 'string' && data.startsWith('>lobby\n') && PS.rooms.lobby) {
    autoClosedLobby = true;
    PS.leave('lobby');
  }
  return res;
};

if (PS.user.challstr && !PS.user.named) tryAutoLogin();
if (PS.rooms.news) PS.leave('news');
if (PS.rooms.lobby) {
  autoClosedLobby = true;
  PS.leave('lobby');
}

let presetTeams = [];
let selectedTeam = '';
let importBusy = false;
let importError = '';
let importPasteOpen = false;
let importPasteText = '';
let replayFileInput = null;

const REPLAY_ACCEPT = '.html,.htm,.json,.log,.txt,.pkai,.jsonl,.gz,.zst';
const REPLAY_DROP_RE = /\.(html?|json|log|txt|pkai(\.jsonl)?(\.(gz|zst))?|jsonl(\.(gz|zst))?|gz|zst)$/i;

const I18N = window.PokaxI18n || {
  t: (k) => k,
  speciesName: (m) => (m && (m.species || m.name)) || '',
  itemName: (x) => x || '',
  moveName: (x) => x || '',
};

const refreshMenu = () => PS.mainmenu && PS.mainmenu.update(null);
PS.user.subscribe(refreshMenu);
PS.teams.subscribe(refreshMenu);

// Ensure every mounted room (Home, Battle/Champions UI, Teambuilder, Options, etc.) refreshes on language switch.
if (typeof PS !== 'undefined' && typeof PS.updateTranslatedText === 'function') {
  const origUpdateTranslatedText = PS.updateTranslatedText.bind(PS);
  PS.updateTranslatedText = function () {
    origUpdateTranslatedText();
    for (const room of Object.values(PS.rooms || {})) {
      if (room && typeof room.update === 'function') room.update(null);
    }
  };
}

function applyLanguageSelection(legacyId) {
  PS.prefs.set('serversettings', Object.assign({}, PS.prefs.serversettings, {language: legacyId || undefined}));
  void Dex.loadTextData().then(() => PS.updateTranslatedText());
  const resolved = Dex.text.findLanguage(Dex.text.getLanguage());
  PS.send('/language ' + ((resolved && resolved.legacyId) || 'english'));
  refreshMenu();
}

function openImportedReplay(data) {
  let roomNum = 1;
  while (PS.rooms[`battle-imported-${roomNum}`]) roomNum += 1;
  const roomid = `battle-imported-${roomNum}`;
  const title = data.title || I18N.t('importedReplay');
  PS.join(roomid, {title, connectMode: null});
  const room = PS.rooms[roomid];
  if (room) {
    room.isImportedReplay = true;
    room.importedMeta = {
      sourceFormat: data.source_format || '',
      formatId: data.format_id || '',
      replayId: data.replay_id || '',
      turns: data.turns || 0,
    };
  }
  PS.receive(`>${roomid}\n${data.log}`);
  if (room && room.battle && room.battle.stepQueue && room.battle.stepQueue.length && !room._importStarted) {
    room._importStarted = true;
    room.battle.isReplay = true;
    room.battle.atQueueEnd = false;
    room.battle.ended = false;
    room.battle.pause();
    room.battle.seekTurn(0);
    if (PS.prefs.getBattleSpeed() !== 'off') room.battle.play();
    room.update(null);
  }
}

async function importReplayPayload(body, filename) {
  importBusy = true;
  importError = '';
  refreshMenu();
  try {
    const res = await fetch(`/import-replay?filename=${encodeURIComponent(filename || 'replay')}`, {
      method: 'POST',
      body,
    });
    const payload = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(payload.error || `Import failed (HTTP ${res.status})`);
    }
    if (!payload.log) {
      throw new Error('Server returned empty battle log');
    }
    importPasteOpen = false;
    importPasteText = '';
    openImportedReplay(payload);
  } catch (err) {
    importError = (err && err.message) || String(err);
    if (PS.room && PS.room.id !== '') {
      PS.alert(I18N.t('importFailed', {err: importError}));
    }
  } finally {
    importBusy = false;
    refreshMenu();
  }
}

function importReplayFile(file) {
  if (!file) return;
  void importReplayPayload(file, file.name || 'replay');
}

fetch('/teams.json')
  .then(res => res.json())
  .then(data => {
    presetTeams = Object.entries(data);
    if (!selectedTeam && presetTeams.length) selectedTeam = presetTeams[0][1];
    refreshMenu();
  })
  .catch(() => {});

MainMenuPanel.prototype.renderSearchButton = function () {
  const customTeams = PS.teams.list.filter(team => team && team.packedTeam);
  const allValues = [
    ...customTeams.map(team => team.packedTeam),
    ...presetTeams.map(([, packed]) => packed),
  ];
  if (!allValues.includes(selectedTeam)) selectedTeam = allValues[0] || '';

  const mons = selectedTeam ? Teams.unpack(selectedTeam) : [];
  const canChallenge = Boolean(PS.user.named && !PS.isOffline && selectedTeam);
  const h = preact.h;
  const autoLangInfo = Dex.text.findLanguage(Dex.text.getBrowserLanguage());
  const autoLangName = (autoLangInfo && autoLangInfo.name) || 'English';
  const curLangSetting = (PS.prefs && PS.prefs.serversettings && PS.prefs.serversettings.language) || '';

  return h(
    preact.Fragment,
    null,
    h(
      'div',
      {class: 'menugroup pokax-champions-menu'},
      h(
        'p',
        {style: 'display:flex;align-items:center;justify-content:space-between;gap:8px'},
        h('label', {class: 'label', for: 'pokax-team', style: 'margin:0'}, I18N.t('teamLabel')),
        h(
          'select',
          {
            id: 'pokax-lang-select',
            class: 'textbox',
            title: I18N.t('languageLabel'),
            'aria-label': I18N.t('languageLabel'),
            style: 'width:auto;max-width:140px;padding:2px 6px;font-size:11px',
            value: curLangSetting,
            onChange: ev => applyLanguageSelection(ev.currentTarget.value),
          },
          h('option', {value: ''}, I18N.t('autoLang', {lang: autoLangName})),
          Dex.text.languages().map(lang => h('option', {key: lang.code, value: lang.legacyId}, lang.name))
        )
      ),
      h(
        'p',
        null,
        h(
          'select',
          {
            id: 'pokax-team',
            class: 'textbox',
            style: 'width:100%;padding:6px;box-sizing:border-box',
            value: selectedTeam,
            onChange: ev => {
              selectedTeam = ev.currentTarget.value;
              refreshMenu();
            },
          },
          customTeams.length
            ? h(
                'optgroup',
                {label: I18N.t('customTeams')},
                customTeams.map(team =>
                  h('option', {key: team.key, value: team.packedTeam}, team.name || 'Untitled')
                )
              )
            : null,
          presetTeams.length
            ? h(
                'optgroup',
                {label: I18N.t('presetTeams')},
                presetTeams.map(([name, packed]) => h('option', {key: name, value: packed}, name))
              )
            : h('option', {value: ''}, I18N.t('loadingTeams'))
        )
      ),
      h(
        'p',
        {id: 'pokax-preview', style: 'display:flex;justify-content:space-evenly;min-height:30px;margin:6px 0'},
        mons.map((mon, idx) =>
          h('span', {
            key: idx,
            class: 'picon',
            style: Dex.getPokemonIcon(mon),
            title:
              I18N.speciesName(mon.species || mon.name || '') +
              (mon.item ? ' @ ' + I18N.itemName(mon.item) : '') +
              (mon.moves && mon.moves.length ? '\n' + mon.moves.map(mv => I18N.moveName(mv)).join(' / ') : ''),
          })
        )
      ),
      h(
        'p',
        null,
        h(
          'button',
          {
            type: 'button',
            class: 'button mainmenu1 big pokax-challenge-btn',
            disabled: !canChallenge,
            style: 'width:100%',
            onClick: () => {
              PS.send('/utm ' + selectedTeam);
              PS.send('/challenge Pokax, gen9championsbssregmd');
            },
          },
          h('strong', null, '⚔ ' + I18N.t('challengePokax'))
        )
      )
    ),
    h(
      'div',
      {class: 'menugroup', id: 'pokax-replay-import'},
      h('p', null, h('label', {class: 'label'}, I18N.t('importHeading'))),
      h('input', {
        type: 'file',
        id: 'pokax-replay-file',
        accept: REPLAY_ACCEPT,
        style: 'display:none',
        ref: el => {
          replayFileInput = el;
        },
        onChange: ev => {
          const file = ev.currentTarget.files && ev.currentTarget.files[0];
          ev.currentTarget.value = '';
          if (file) importReplayFile(file);
        },
      }),
      h(
        'p',
        {style: 'display:flex;gap:6px'},
        h(
          'button',
          {
            type: 'button',
            id: 'pokax-import-btn',
            class: 'button mainmenu2',
            disabled: importBusy,
            style: 'flex:1',
            onClick: () => {
              if (replayFileInput) replayFileInput.click();
            },
          },
          h('i', {class: importBusy ? 'fa fa-spinner fa-spin' : 'fa fa-folder-open', 'aria-hidden': true}),
          ' ' + (importBusy ? I18N.t('importBusy') : I18N.t('importBtn'))
        ),
        h(
          'button',
          {
            type: 'button',
            id: 'pokax-paste-toggle',
            class: 'button',
            disabled: importBusy,
            onClick: () => {
              importPasteOpen = !importPasteOpen;
              importError = '';
              refreshMenu();
            },
          },
          h('i', {class: 'fa fa-clipboard', 'aria-hidden': true}),
          ' ' + I18N.t('pasteBtn')
        )
      ),
      importPasteOpen
        ? h(
            'div',
            {style: 'margin-top:6px'},
            h('textarea', {
              id: 'pokax-paste-input',
              class: 'textbox',
              rows: 5,
              placeholder: I18N.t('pastePlaceholder'),
              style: 'width:100%;box-sizing:border-box;font-family:monospace;font-size:11px;resize:vertical',
              value: importPasteText,
              onInput: ev => {
                importPasteText = ev.currentTarget.value;
              },
            }),
            h(
              'p',
              {style: 'display:flex;gap:6px;margin-top:4px'},
              h(
                'button',
                {
                  type: 'button',
                  id: 'pokax-paste-play',
                  class: 'button mainmenu1',
                  disabled: importBusy,
                  style: 'flex:1',
                  onClick: () => {
                    const text = (importPasteText || '').trim();
                    if (!text) {
                      importError = I18N.t('pasteEmptyError');
                      refreshMenu();
                      return;
                    }
                    void importReplayPayload(new Blob([text], {type: 'text/plain;charset=utf-8'}), 'pasted-replay.log');
                  },
                },
                h('i', {class: 'fa fa-play', 'aria-hidden': true}),
                ' ' + I18N.t('pastePlay')
              ),
              h(
                'button',
                {
                  type: 'button',
                  class: 'button',
                  disabled: importBusy,
                  onClick: () => {
                    importPasteOpen = false;
                    importError = '';
                    refreshMenu();
                  },
                },
                I18N.t('cancel')
              )
            )
          )
        : null,
      importError
        ? h(
            'p',
            {
              id: 'pokax-import-error',
              class: 'message-error',
              style: 'margin:4px 0 0;font-size:12px;word-break:break-word',
            },
            importError
          )
        : null,
      h(
        'p',
        {style: 'margin:4px 0 0;font-size:11px;opacity:0.8;line-height:1.4'},
        I18N.t('importHint')
      )
    )
  );
};

if (typeof BattlePanel !== 'undefined') {
  BattlePanel.handleDrop = function (ev) {
    const file = ev && ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
    if (!file) return false;
    if (file.type && file.type.startsWith('image/')) return false;
    const name = file.name || '';
    if (/\.txt$/i.test(name) && PS.room && PS.room.type === 'teambuilder') return false;
    if (
      REPLAY_DROP_RE.test(name) ||
      file.type === 'text/html' ||
      file.type === 'application/json' ||
      file.type === 'application/gzip' ||
      file.type === 'application/zstd'
    ) {
      importReplayFile(file);
      return true;
    }
    return false;
  };

  if (BattlePanel.prototype.componentDidMount) {
    const origBattleDidMount = BattlePanel.prototype.componentDidMount;
    BattlePanel.prototype.componentDidMount = function () {
      const room = this.props && this.props.room;
      const isImported = Boolean(room && room.isImportedReplay && !room._importStarted);
      const prevSpectateFromStart = PS.prefs && PS.prefs.spectatefromstart;
      if (isImported && PS.prefs) PS.prefs.spectatefromstart = true;
      try {
        origBattleDidMount.call(this);
      } finally {
        if (isImported && PS.prefs) PS.prefs.spectatefromstart = prevSpectateFromStart;
      }
      if (isImported && room.battle) {
        room._importStarted = true;
        room.battle.isReplay = true;
        if (PS.prefs.getBattleSpeed() === 'off') {
          room.battle.pause();
          room.battle.seekTurn(0);
        } else if (room.battle.atQueueEnd || room.battle.ended) {
          room.battle.pause();
          room.battle.seekTurn(0);
          room.battle.play();
        }
        this.forceUpdate();
      }
    };
  }
}

if (typeof BattlePanel !== 'undefined' && BattlePanel.prototype.renderAfterBattleControls) {
  const origAfterBattle = BattlePanel.prototype.renderAfterBattleControls;
  BattlePanel.prototype.renderAfterBattleControls = function () {
    const base = origAfterBattle.call(this);
    const room = this.props && this.props.room;
    if (!room || room.isImportedReplay || room.connectMode === null || !/^battle-[a-zA-Z0-9-]+$/.test(room.id)) {
      return base;
    }
    const h = preact.h;
    const rid = encodeURIComponent(room.id);
    return h(
      preact.Fragment,
      null,
      base,
      h(
        'p',
        {style: 'margin-top:6px;display:flex;gap:8px;flex-wrap:wrap'},
        h(
          'a',
          {
            href: `/export-pkai/${rid}.pkai.gz`,
            download: `${room.id}.pkai.gz`,
            class: 'button',
          },
          h('i', {class: 'fa fa-download', 'aria-hidden': true}),
          ' ' + I18N.t('exportPkaiGz').replace(/^⬇\s*/, '')
        ),
        h(
          'a',
          {
            href: `/export-pkai/${rid}.pkai`,
            download: `${room.id}.pkai`,
            class: 'button',
          },
          h('i', {class: 'fa fa-download', 'aria-hidden': true}),
          ' ' + I18N.t('exportPkai').replace(/^⬇\s*/, '')
        )
      )
    );
  };
}

refreshMenu();
