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
  const teams = await (await fetch('/teams.json')).json();
  window.app = new App();
  const menu = document.querySelector('#room- .mainmenu');
  const group = document.createElement('div');
  group.className = 'menugroup';
  group.innerHTML = `
    <p><label class="label" for="pokax-team">Champions BSS Reg M-D · 选择队伍</label></p>
    <p><select id="pokax-team" style="width:100%;padding:6px"></select></p>
    <p id="pokax-preview" style="display:flex;justify-content:space-evenly"></p>
    <p><button type="button" class="button mainmenu1" disabled style="height:48px;font-size:16px">
      <strong>挑战 Pokax</strong></button></p>`;
  menu.querySelector('.battleform').parentElement.hidden = true;
  document.querySelector('.news-embed')?.remove();
  menu.prepend(group);
  const select = group.querySelector('select');
  const button = group.querySelector('button');
  for (const [name, packed] of Object.entries(teams)) select.add(new Option(name, packed));
  select.onchange = () => {
    const icons = Storage.unpackTeam(select.value).map(mon => {
      const icon = document.createElement('span');
      icon.title = mon.species + ' @ ' + mon.item + '\n' + mon.moves.join(' / ');
      icon.className = 'picon';
      icon.style.cssText = Dex.getPokemonIcon(mon);
      return icon;
    });
    group.querySelector('#pokax-preview').replaceChildren(...icons);
  };
  select.onchange();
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
      const title = payload.title || 'Imported Replay';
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
      else app.addPopupMessage('导入对战日志失败：' + msg);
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
    <p><label class="label">对战日志导入 · 回放</label></p>
    <input type="file" id="pokax-replay-file" accept=".html,.htm,.json,.log,.txt,.pkai,.jsonl,.gz,.zst" style="display:none">
    <p style="display:flex;gap:6px">
      <button type="button" id="pokax-import-btn" class="button mainmenu2" style="flex:1">
        <i class="fa fa-folder-open" aria-hidden="true"></i> 导入日志播放</button>
      <button type="button" id="pokax-paste-toggle" class="button">
        <i class="fa fa-clipboard" aria-hidden="true"></i> 粘贴</button>
    </p>
    <div id="pokax-paste-box" style="display:none;margin-top:6px">
      <textarea id="pokax-paste-input" class="textbox" rows="5"
        placeholder="粘贴 PS 协议日志、HTML/JSON 回放或 PkAI JSONL..."
        style="width:100%;box-sizing:border-box;font-family:monospace;font-size:11px"></textarea>
      <p style="display:flex;gap:6px;margin-top:4px">
        <button type="button" id="pokax-paste-play" class="button mainmenu1" style="flex:1">解析并播放</button>
        <button type="button" id="pokax-paste-cancel" class="button">取消</button>
      </p>
    </div>
    <p id="pokax-import-error" class="message-error" style="margin:4px 0 0;font-size:12px"></p>
    <p style="margin:4px 0 0;font-size:11px;opacity:0.8">支持 PS .html/.json/.log 与 .pkai/.pkai.gz/.pkai.zst/.pkai.jsonl[.gz|.zst]</p>`;
  group.after(importGroup);

  const fileInput = importGroup.querySelector('#pokax-replay-file');
  const importBtn = importGroup.querySelector('#pokax-import-btn');
  const pasteToggle = importGroup.querySelector('#pokax-paste-toggle');
  const pasteBox = importGroup.querySelector('#pokax-paste-box');
  const pasteInput = importGroup.querySelector('#pokax-paste-input');
  const pastePlay = importGroup.querySelector('#pokax-paste-play');
  const pasteCancel = importGroup.querySelector('#pokax-paste-cancel');
  const errorEl = importGroup.querySelector('#pokax-import-error');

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
      errorEl.textContent = '请先粘贴对战日志内容';
      return;
    }
    pasteBox.style.display = 'none';
    void importReplayOld(new Blob([text], {type: 'text/plain;charset=utf-8'}), 'pasted-replay.log', errorEl);
  };
};
