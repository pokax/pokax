// Use Showdown's native room UI, actions and team builder, with local guest login.
let autoLoginNum = 1;
User.prototype.receiveChallstr = function () {
  this.loaded = true;
  autoLoginNum = 1;
  app.send('/trn Player,0');
};
User.prototype.rename = function (name) {
  name = name.replace(/[|,;]+/g, '').trim();
  if (!toUserid(name)) {
    app.addPopupMessage('Usernames must contain at least one letter.');
    return;
  }
  app.send('/trn ' + name + ',0');
};
const origReceive = App.prototype.receive;
App.prototype.receive = function (data) {
  if (data.startsWith('|nametaken|') && !this.user.get('named') && autoLoginNum < 20) {
    autoLoginNum += 1;
    this.send('/trn Player' + autoLoginNum + ',0');
    return;
  }
  return origReceive.call(this, data);
};
Dex.resourcePrefix = 'https://play.pokemonshowdown.com/';
Dex.fxPrefix = Dex.resourcePrefix + 'fx/';
Config.roomsFirstOpenScript = null;
Storage.prefs('mute', true);
// Keep the native local storage, but skip the test client's public login proxy.
const localRequests = {get: $.get, post: $.post};
Storage.whenAppLoaded(() => Object.assign($, localRequests));
window.onload = async () => {
  const I18N = window.PokaxI18n || {
    t: k => k,
    speciesName: s => s || '',
    itemName: s => s || '',
    moveName: s => s || '',
  };
  const teams = await (await fetch('/teams.json')).json();
  window.app = new App();
  // Load saved or browser language immediately in classic client (native oldclient only loads on Options change)
  const savedLang = (Dex.prefs('serversettings') || {}).language;
  if (!savedLang && Dex.text && typeof Dex.text.getBrowserLanguage === 'function') {
    const browserInfo = Dex.text.findLanguage(Dex.text.getBrowserLanguage());
    if (browserInfo && browserInfo.legacyId && browserInfo.code !== 'en') {
      app.user.updateSetting('language', browserInfo.legacyId);
    }
  }
  const reloadBattlesText = () => {
    for (const roomid in app.rooms) {
      const battle = app.rooms[roomid] && app.rooms[roomid].battle;
      if (battle && typeof battle.resetToCurrentTurn === 'function') battle.resetToCurrentTurn();
    }
  };
  const menu = document.querySelector('#room- .mainmenu');
  const group = document.createElement('div');
  group.className = 'menugroup';
  group.innerHTML = `
    <p style="display:flex;align-items:center;justify-content:space-between;gap:8px">
      <label class="label" for="pokax-team" id="pokax-team-label" style="margin:0"></label>
      <select id="pokax-lang-select" class="textbox" style="width:auto;max-width:140px;padding:2px 6px;font-size:11px"></select>
    </p>
    <p><select id="pokax-team" style="width:100%;padding:6px"></select></p>
    <p id="pokax-preview" style="display:flex;justify-content:space-evenly"></p>
    <p><button type="button" class="button mainmenu1" disabled style="height:48px;font-size:16px">
      <strong id="pokax-challenge-label"></strong></button></p>`;
  menu.querySelector('.battleform').parentElement.hidden = true;
  document.querySelector('.news-embed')?.remove();
  menu.prepend(group);
  const select = group.querySelector('#pokax-team');
  const langSelect = group.querySelector('#pokax-lang-select');
  const button = group.querySelector('button');
  for (const [name, packed] of Object.entries(teams)) select.add(new Option(name, packed));

  const renderTeamIcons = () => {
    const icons = Storage.unpackTeam(select.value).map(mon => {
      const icon = document.createElement('span');
      icon.title =
        I18N.speciesName(mon.species) +
        (mon.item ? ' @ ' + I18N.itemName(mon.item) : '') +
        (mon.moves && mon.moves.length ? '\n' + mon.moves.map(mv => I18N.moveName(mv)).join(' / ') : '');
      icon.className = 'picon';
      icon.style.cssText = Dex.getPokemonIcon(mon);
      return icon;
    });
    group.querySelector('#pokax-preview').replaceChildren(...icons);
  };
  select.onchange = renderTeamIcons;

  const update = () => { button.disabled = !app.user.get('named'); };
  app.user.on('change:named', update);
  update();
  button.onclick = () => {
    app.send('/utm ' + select.value);
    app.send('/challenge Pokax, gen9championsbssregmd');
  };

  async function importReplayOld(body, filename, errorEl) {
    if (errorEl) errorEl.textContent = '';
    try {
      const res = await fetch('/import-replay?filename=' + encodeURIComponent(filename || 'replay'), {
        method: 'POST',
        body,
      });
      const payload = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(payload.error || 'Import failed (HTTP ' + res.status + ')');
      if (!payload.log) throw new Error('Server returned empty battle log');
      app.removeRoom('battle-uploadedreplay');
      const title = payload.title || I18N.t('importedReplay');
      app.receive('>battle-uploadedreplay\n|init|battle\n|title|' + title + '\n' + payload.log);
      app.receive('>battle-uploadedreplay\n|expire|Imported replay');
      const room = app.rooms && app.rooms['battle-uploadedreplay'];
      if (room && room.battle) {
        room.battle.isReplay = true;
        room.battle.pause();
        room.battle.seekTurn(0);
        room.battle.play();
      }
    } catch (err) {
      const msg = (err && err.message) || String(err);
      if (errorEl) errorEl.textContent = msg;
      else app.addPopupMessage(I18N.t('importFailed', {err: msg}));
    }
  }

  if (window.BattleRoom) {
    BattleRoom.readReplayFile = function (file) {
      void importReplayOld(file, file && file.name);
    };
  }
  const replayDropRe = /\.(html?|json|log|txt|pkai(\.jsonl)?(\.(gz|zst))?|jsonl(\.(gz|zst))?|gz|zst)$/i;
  window.addEventListener('drop', ev => {
    const file = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
    if (!file) return;
    if (file.type === 'text/html' || (file.type && file.type.startsWith('image/'))) return;
    if (/\.txt$/i.test(file.name || '') && app.curRoom && app.curRoom.id === 'teambuilder') return;
    if (replayDropRe.test(file.name || '') || file.type === 'application/json') {
      ev.preventDefault();
      void importReplayOld(file, file.name);
    }
  });

  const importGroup = document.createElement('div');
  importGroup.className = 'menugroup';
  importGroup.id = 'pokax-replay-import';
  importGroup.innerHTML = `
    <p><label class="label" id="pokax-import-heading"></label></p>
    <input type="file" id="pokax-replay-file" accept=".html,.htm,.json,.log,.txt,.pkai,.jsonl,.gz,.zst" style="display:none">
    <p style="display:flex;gap:6px">
      <button type="button" id="pokax-import-btn" class="button mainmenu2" style="flex:1"></button>
      <button type="button" id="pokax-paste-toggle" class="button"></button>
    </p>
    <div id="pokax-paste-box" style="display:none;margin-top:6px">
      <textarea id="pokax-paste-input" class="textbox" rows="5"
        style="width:100%;box-sizing:border-box;font-family:monospace;font-size:11px"></textarea>
      <p style="display:flex;gap:6px;margin-top:4px">
        <button type="button" id="pokax-paste-play" class="button mainmenu1" style="flex:1"></button>
        <button type="button" id="pokax-paste-cancel" class="button"></button>
      </p>
    </div>
    <p id="pokax-import-error" class="message-error" style="margin:4px 0 0;font-size:12px"></p>
    <p id="pokax-import-hint" style="margin:4px 0 0;font-size:11px;opacity:0.8"></p>`;
  group.after(importGroup);

  const fileInput = importGroup.querySelector('#pokax-replay-file');
  const importBtn = importGroup.querySelector('#pokax-import-btn');
  const pasteToggle = importGroup.querySelector('#pokax-paste-toggle');
  const pasteBox = importGroup.querySelector('#pokax-paste-box');
  const pasteInput = importGroup.querySelector('#pokax-paste-input');
  const pastePlay = importGroup.querySelector('#pokax-paste-play');
  const pasteCancel = importGroup.querySelector('#pokax-paste-cancel');
  const errorEl = importGroup.querySelector('#pokax-import-error');

  const syncLabels = () => {
    group.querySelector('#pokax-team-label').textContent = I18N.t('teamLabel');
    group.querySelector('#pokax-challenge-label').textContent = I18N.t('challengePokax');
    importGroup.querySelector('#pokax-import-heading').textContent = I18N.t('importHeading');
    importBtn.innerHTML = '<i class="fa fa-folder-open" aria-hidden="true"></i> ' + I18N.t('importBtn');
    pasteToggle.innerHTML = '<i class="fa fa-clipboard" aria-hidden="true"></i> ' + I18N.t('pasteBtn');
    pasteInput.placeholder = I18N.t('pastePlaceholder');
    pastePlay.textContent = I18N.t('pastePlay');
    pasteCancel.textContent = I18N.t('cancel');
    importGroup.querySelector('#pokax-import-hint').textContent = I18N.t('importHint');
    langSelect.replaceChildren();
    for (const lang of Dex.text.languages()) {
      langSelect.add(new Option(lang.name, lang.legacyId));
    }
    const curLang = ((Dex.prefs('serversettings') || {}).language) ||
      ((Dex.text.findLanguage(Dex.text.getLanguage()) || {}).legacyId) ||
      'english';
    langSelect.value = curLang;
    renderTeamIcons();
  };

  langSelect.onchange = () => {
    app.user.updateSetting('language', langSelect.value);
    void Dex.loadTextData().then(() => {
      syncLabels();
      reloadBattlesText();
    });
  };

  if (window.OptionsPopup && OptionsPopup.prototype && OptionsPopup.prototype.setLanguage) {
    const origSetLang = OptionsPopup.prototype.setLanguage;
    OptionsPopup.prototype.setLanguage = function (e) {
      origSetLang.call(this, e);
      void Dex.loadTextData().then(syncLabels);
    };
  }

  importBtn.onclick = () => fileInput.click();
  fileInput.onchange = () => {
    const file = fileInput.files && fileInput.files[0];
    fileInput.value = '';
    if (file) void importReplayOld(file, file.name, errorEl);
  };
  pasteToggle.onclick = () => {
    pasteBox.style.display = pasteBox.style.display === 'none' ? 'block' : 'none';
    errorEl.textContent = '';
  };
  pasteCancel.onclick = () => {
    pasteBox.style.display = 'none';
    errorEl.textContent = '';
  };
  pastePlay.onclick = () => {
    const text = (pasteInput.value || '').trim();
    if (!text) {
      errorEl.textContent = I18N.t('pasteEmptyError');
      return;
    }
    pasteBox.style.display = 'none';
    void importReplayOld(new Blob([text], {type: 'text/plain;charset=utf-8'}), 'pasted-replay.log', errorEl);
  };

  syncLabels();
  void Dex.loadTextData().then(() => {
    syncLabels();
    reloadBattlesText();
  });
};
