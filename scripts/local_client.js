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
};
