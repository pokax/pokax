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

const origReceive = PS.receive.bind(PS);
PS.receive = function (data) {
  if (typeof data === 'string' && data.startsWith('|nametaken|') && !PS.user.named && autoLoginNum < 20) {
    autoLoginNum += 1;
    PS.send('/trn Player' + autoLoginNum + ',0');
    return;
  }
  return origReceive(data);
};

if (PS.user.challstr && !PS.user.named) tryAutoLogin();
if (PS.rooms.news) PS.leave('news');

let presetTeams = [];
let selectedTeam = '';

const refreshMenu = () => PS.mainmenu && PS.mainmenu.update(null);
PS.user.subscribe(refreshMenu);
PS.teams.subscribe(refreshMenu);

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

  return h(
    'div',
    {class: 'menugroup'},
    h('p', null, h('label', {class: 'label', for: 'pokax-team'}, 'Champions BSS Reg M-D · 选择队伍')),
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
              {label: '自定义队伍 (Teambuilder)'},
              customTeams.map(team =>
                h('option', {key: team.key, value: team.packedTeam}, team.name || 'Untitled')
              )
            )
          : null,
        presetTeams.length
          ? h(
              'optgroup',
              {label: '预设队伍 (Reg M-D)'},
              presetTeams.map(([name, packed]) => h('option', {key: name, value: packed}, name))
            )
          : h('option', {value: ''}, 'Loading teams...')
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
            (mon.species || mon.name || '') +
            (mon.item ? ' @ ' + mon.item : '') +
            (mon.moves && mon.moves.length ? '\n' + mon.moves.join(' / ') : ''),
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
          class: 'button mainmenu1 big',
          disabled: !canChallenge,
          style: 'width:100%',
          onClick: () => {
            PS.send('/utm ' + selectedTeam);
            PS.send('/challenge Pokax, gen9championsbssregmd');
          },
        },
        h('strong', null, '挑战 Pokax')
      )
    )
  );
};

if (typeof BattlePanel !== 'undefined' && BattlePanel.prototype.renderAfterBattleControls) {
  const origAfterBattle = BattlePanel.prototype.renderAfterBattleControls;
  BattlePanel.prototype.renderAfterBattleControls = function () {
    const base = origAfterBattle.call(this);
    const room = this.props && this.props.room;
    if (!room || !/^battle-[a-zA-Z0-9-]+$/.test(room.id)) return base;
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
            href: `/export-pkai/${rid}.pkai.jsonl`,
            download: `${room.id}.pkai.jsonl`,
            class: 'button',
          },
          h('i', {class: 'fa fa-download', 'aria-hidden': true}),
          ' Export PkAI (.jsonl)'
        ),
        h(
          'a',
          {
            href: `/export-pkai/${rid}.pkai.jsonl.zst`,
            download: `${room.id}.pkai.jsonl.zst`,
            class: 'button',
          },
          h('i', {class: 'fa fa-download', 'aria-hidden': true}),
          ' Export PkAI (.zst)'
        )
      )
    );
  };
}

refreshMenu();
