// Launch the pinned server with process-local configuration, leaving config.js intact.
const {execFile} = require('node:child_process');
const fs = require('node:fs');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');
const server = process.cwd();
const root = path.resolve(__dirname, '..');
const web = path.resolve(__dirname, '../third_party/ps-web');
const port = Number(process.argv[2]);
const {StaticServer} = require(path.join(server, 'dist/lib/static-server'));
const files = new StaticServer(web);
const oldHtml = fs.readFileSync(path.join(web, 'testclient-old.html'), 'utf8')
  .replace('</head>', '<style>.mainmenu .menugroup[hidden] {display:none!important}</style></head>')
  .replace('https://play.pokemonshowdown.com/config/config.js', '/config/config.js')
  .replace('<script src="../config/testclient-key.js"></script>', '')
  .replace('Config.testclient = true;', `
    Config.testclient = true;
    Config.server = {id: 'pokax', host: 'localhost', port: ${port}};
    Config.defaultserver = Config.server;
  `)
  .replace(/<script>\s*window.onload =[\s\S]*?<\/script>/, '<script src="/pokax-i18n.js"></script>\n\t<script src="/pokax.js"></script>');
const newHtml = fs.readFileSync(path.join(web, 'testclient-new.html'), 'utf8')
  .replace('</head>', '\t<link rel="stylesheet" href="/champions-battle.css" />\n</head>')
  .replace('https://play.pokemonshowdown.com/iconbeta.png', '/iconbeta.png')
  .replace('https://play.pokemonshowdown.com/config/config.js', '/config/config.js')
  .replace('https://play.pokemonshowdown.com/data/pokedex-mini.js', '/data/pokedex-mini.js')
  .replace('https://play.pokemonshowdown.com/data/pokedex-mini-bw.js', '/data/pokedex-mini-bw.js')
  .replace('<script src="../config/testclient-key.js"></script>', '')
  .replace('Config.testclient = true;', `
    Config.testclient = true;
    Config.includes = null;
    Config.defaultserver = {id: 'pokax', host: 'localhost', port: ${port}, httpport: 0};
    Config.server = Config.defaultserver;
  `)
  .replace(
    '<script src="js/client-connection.js"></script>',
    `<script>PS.server.protocol = 'http'; PS.server.port = ${port}; PS.server.httpport = ${port};</script>\n\t<script src="js/client-connection.js"></script>`
  )
  .replace("<script> Net.defaultRoute = 'https://play.pokemonshowdown.com'; </script>", "<script>Net.defaultRoute = '';</script>")
  .replace(
    '<script src="js/client-endload.js?"></script>',
    '<script src="/pokax-i18n.js"></script>\n\t<script src="/pokax-new.js"></script>\n\t<script src="/champions-battle.js"></script>\n\t<script src="js/client-endload.js?"></script>'
  );
const oldInit = fs.readFileSync(path.join(__dirname, 'local_client.js'));
const newInit = fs.readFileSync(path.join(__dirname, 'local_client_new.js'));
const pokaxI18nJs = fs.readFileSync(path.join(__dirname, 'pokax_i18n.js'));
const championsCss = fs.readFileSync(path.join(__dirname, 'champions_battle.css'));
const championsJs = fs.readFileSync(path.join(__dirname, 'champions_battle.js'));
const championsStadiumBg = fs.readFileSync(path.join(__dirname, 'assets/champions_stadium.jpg'));
const championsPreviewBg = fs.readFileSync(path.join(__dirname, 'assets/champions_preview_court.jpg'));

function handleImportReplay(req, res) {
  if (req.method !== 'POST') {
    res.writeHead(405, {'Content-Type': 'application/json; charset=utf-8'}).end(JSON.stringify({error: 'Method Not Allowed'}));
    return;
  }
  const py = process.env.POKAX_PYTHON;
  if (!py) {
    res.writeHead(500, {'Content-Type': 'application/json; charset=utf-8'}).end(JSON.stringify({error: 'POKAX_PYTHON is not configured'}));
    return;
  }
  const parsedUrl = new URL(req.url, `http://localhost:${port}`);
  const sourceName = path.basename(parsedUrl.searchParams.get('filename') || 'replay');
  const maxBytes = 25 * 1024 * 1024;
  const chunks = [];
  let totalBytes = 0;
  let aborted = false;
  req.on('data', chunk => {
    if (aborted) return;
    totalBytes += chunk.length;
    if (totalBytes > maxBytes) {
      aborted = true;
      res.writeHead(413, {'Content-Type': 'application/json; charset=utf-8'}).end(
        JSON.stringify({error: 'Replay file too large (max 25 MB)'})
      );
      req.resume();
      return;
    }
    chunks.push(chunk);
  });
  req.on('error', err => {
    if (aborted || res.writableEnded) return;
    aborted = true;
    res.writeHead(400, {'Content-Type': 'application/json; charset=utf-8'}).end(
      JSON.stringify({error: `Upload failed: ${err.message}`})
    );
  });
  req.on('end', () => {
    if (aborted || res.writableEnded) return;
    const body = Buffer.concat(chunks);
    if (!body.length) {
      res.writeHead(400, {'Content-Type': 'application/json; charset=utf-8'}).end(
        JSON.stringify({error: 'Empty replay payload'})
      );
      return;
    }
    const tmpIn = path.join(
      os.tmpdir(),
      `pokax-import-${process.pid}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}.bin`
    );
    try {
      fs.writeFileSync(tmpIn, body);
    } catch (err) {
      res.writeHead(500, {'Content-Type': 'application/json; charset=utf-8'}).end(
        JSON.stringify({error: `Failed to stage replay: ${err.message}`})
      );
      return;
    }
    execFile(
      py,
      [
        path.join(root, 'scripts/convert_replay.py'),
        tmpIn,
        '--to',
        'playback-json',
        '--stdout',
        '--source-name',
        sourceName,
      ],
      {cwd: root, timeout: 30000, maxBuffer: 32 * 1024 * 1024},
      (err, stdout, stderr) => {
        fs.rmSync(tmpIn, {force: true});
        if (err) {
          const lines = String(stderr || err.message || '')
            .trim()
            .split('\n')
            .filter(Boolean);
          const rawMsg = lines[lines.length - 1] || 'Failed to parse replay';
          const cleanMsg = rawMsg.replace(/^ValueError:\s*/, '');
          res.writeHead(400, {'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store'}).end(
            JSON.stringify({error: cleanMsg})
          );
          return;
        }
        res.writeHead(200, {
          'Cache-Control': 'no-store',
          'Content-Type': 'application/json; charset=utf-8',
        });
        res.end(stdout);
      }
    );
  });
}

// Showdown's staticRequestHandler drains req before calling customhttpresponse, so intercept POST /import-replay here.
const origCreateServer = http.createServer;
http.createServer = function (...args) {
  const srv = origCreateServer.apply(this, args);
  const origEmit = srv.emit;
  srv.emit = function (event, req, res, ...rest) {
    if (event === 'request' && req && req.url && req.url.split('?', 1)[0] === '/import-replay') {
      handleImportReplay(req, res);
      return true;
    }
    return origEmit.call(this, event, req, res, ...rest);
  };
  return srv;
};

require(path.join(server, 'dist/server/config-loader'));
Object.assign(global.Config, {
  bindaddress: '127.0.0.1', port, ssl: null, lazysockets: false,
  noguestsecurity: true, noipchecks: true, nothrottle: true,
  watchconfig: false, backdoor: false, consoleips: [], repl: false,
  nofswriting: true, loginserver: 'http://127.0.0.1:1/', crashguard: false,
  subprocessescache: {...Object.fromEntries(Object.keys(global.Config.subprocessescache).map(key => [key, 0])), network: 0},
  customhttpresponse(req, res) {
    const url = req.url.split('?')[0];
    if (url === '/config/coil.json' || url === '/config/colors.json') {
      res.writeHead(200, {'Content-Type': 'application/json'}).end('{}');
      return true;
    }
    if (url === '/~~pokax/action.php') {
      res.writeHead(200, {'Content-Type': 'application/json'}).end(']null');
      return true;
    }
    const textLangMatch = /\/data\/text\/([a-z0-9-]+)\.js$/.exec(url);
    if (textLangMatch) {
      const langFile = path.join(web, 'data/text', `${textLangMatch[1]}.js`);
      if (fs.existsSync(langFile)) {
        res.writeHead(200, {'Content-Type': 'application/javascript; charset=utf-8', 'Cache-Control': 'public, max-age=3600'});
        fs.createReadStream(langFile).pipe(res);
      } else {
        res.writeHead(404, {'Content-Type': 'text/plain; charset=utf-8'}).end('Language pack not found');
      }
      return true;
    }
    const pkaiMatch = /^\/export-pkai\/(battle-[a-zA-Z0-9-]+)\.(pkai(?:\.gz|\.zst)?|pkai\.jsonl(?:\.gz|\.zst)?)$/.exec(url);
    if (pkaiMatch) {
      const [, roomId, ext] = pkaiMatch;
      const logDir = process.env.POKAX_LOG_DIR;
      const py = process.env.POKAX_PYTHON;
      const logPath = logDir ? path.join(logDir, `${roomId}.log`) : '';
      if (!logPath || !py || !fs.existsSync(logPath)) {
        res.writeHead(404, {'Content-Type': 'text/plain; charset=utf-8'}).end('Battle log not found');
        return true;
      }
      const tmpOut = path.join(os.tmpdir(), `pokax-${process.pid}-${Date.now()}-${roomId}.${ext}`);
      execFile(
        py,
        [path.join(root, 'scripts/convert_replay.py'), logPath, '-o', tmpOut, '--to', ext],
        {cwd: root, timeout: 30000},
        (err, _stdout, stderr) => {
          if (err || !fs.existsSync(tmpOut)) {
            fs.rmSync(tmpOut, {force: true});
            res.writeHead(500, {'Content-Type': 'text/plain; charset=utf-8'}).end(`Export failed: ${stderr || err}`);
            return;
          }
          const payload = fs.readFileSync(tmpOut);
          fs.rmSync(tmpOut, {force: true});
          const contentType = ext.endsWith('.gz')
            ? 'application/gzip'
            : ext.endsWith('.zst')
              ? 'application/zstd'
              : 'application/x-ndjson; charset=utf-8';
          res.writeHead(200, {
            'Cache-Control': 'no-store',
            'Content-Type': contentType,
            'Content-Disposition': `attachment; filename="${roomId}.${ext}"`,
          });
          res.end(payload);
        }
      );
      return true;
    }
    const isAppRoute = url === '/' || url === '/newclient' || (!url.startsWith('/showdown') && !/\.[a-z0-9]+$/i.test(url) && url !== '/oldclient');
    if (
      isAppRoute ||
      url === '/oldclient' ||
      url === '/pokax-i18n.js' ||
      url === '/pokax.js' ||
      url === '/pokax-new.js' ||
      url === '/champions-battle.css' ||
      url === '/champions-battle.js' ||
      url === '/champions-stadium.jpg' ||
      url === '/champions-preview-court.jpg' ||
      url === '/teams.json'
    ) {
      res.setHeader('Cache-Control', 'no-store');
      res.setHeader('Content-Security-Policy', `connect-src 'self' ws://localhost:${port}; script-src 'self' 'unsafe-inline' 'unsafe-eval'; frame-src 'none'; media-src https://play.pokemonshowdown.com`);
      if (isAppRoute) {
        res.setHeader('Content-Type', 'text/html; charset=utf-8');
        res.end(newHtml);
      } else if (url === '/oldclient') {
        res.setHeader('Content-Type', 'text/html; charset=utf-8');
        res.end(oldHtml);
      } else if (url === '/pokax-i18n.js') {
        res.setHeader('Content-Type', 'application/javascript; charset=utf-8');
        res.end(pokaxI18nJs);
      } else if (url === '/pokax-new.js') {
        res.setHeader('Content-Type', 'application/javascript');
        res.end(newInit);
      } else if (url === '/champions-battle.css') {
        res.setHeader('Content-Type', 'text/css; charset=utf-8');
        res.end(championsCss);
      } else if (url === '/champions-battle.js') {
        res.setHeader('Content-Type', 'application/javascript; charset=utf-8');
        res.end(championsJs);
      } else if (url === '/champions-stadium.jpg') {
        res.setHeader('Content-Type', 'image/jpeg');
        res.end(championsStadiumBg);
      } else if (url === '/champions-preview-court.jpg') {
        res.setHeader('Content-Type', 'image/jpeg');
        res.end(championsPreviewBg);
      } else if (url === '/pokax.js') {
        res.setHeader('Content-Type', 'application/javascript');
        res.end(oldInit);
      } else {
        res.setHeader('Content-Type', 'application/json');
        res.end(process.env.POKAX_TEAMS);
      }
    } else {
      void files.serve(req, res);
    }
    return true;
  },
});
require(path.join(server, 'dist/server/index'));
