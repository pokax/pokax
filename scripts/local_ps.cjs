// Launch the pinned server with process-local configuration, leaving config.js intact.
const {execFile} = require('node:child_process');
const fs = require('node:fs');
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
  .replace(/<script>\s*window.onload =[\s\S]*?<\/script>/, '<script src="/pokax.js"></script>');
const newHtml = fs.readFileSync(path.join(web, 'testclient-new.html'), 'utf8')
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
    '<script src="/pokax-new.js"></script>\n\t<script src="js/client-endload.js?"></script>'
  );
const oldInit = fs.readFileSync(path.join(__dirname, 'local_client.js'));
const newInit = fs.readFileSync(path.join(__dirname, 'local_client_new.js'));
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
    if (isAppRoute || url === '/oldclient' || url === '/pokax.js' || url === '/pokax-new.js' || url === '/teams.json') {
      res.setHeader('Cache-Control', 'no-store');
      res.setHeader('Content-Security-Policy', `connect-src 'self' ws://localhost:${port}; script-src 'self' 'unsafe-inline' 'unsafe-eval'; frame-src 'none'; media-src https://play.pokemonshowdown.com`);
      if (isAppRoute) {
        res.setHeader('Content-Type', 'text/html; charset=utf-8');
        res.end(newHtml);
      } else if (url === '/oldclient') {
        res.setHeader('Content-Type', 'text/html; charset=utf-8');
        res.end(oldHtml);
      } else if (url === '/pokax-new.js') {
        res.setHeader('Content-Type', 'application/javascript');
        res.end(newInit);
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
