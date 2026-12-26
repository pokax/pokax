'use strict';

const fs = require('fs');
const path = require('path');

function showdownPath() {
  if (process.env.POKAX_SHOWDOWN) {
    return path.resolve(process.env.POKAX_SHOWDOWN);
  }
  const repoRoot = path.resolve(__dirname, '..');
  const candidate = path.join(repoRoot, 'third_party', 'pokemon-showdown');
  if (!fs.existsSync(path.join(candidate, 'dist', 'sim'))) {
    throw new Error(
      `Pokémon Showdown not built at ${candidate}. Run scripts/setup_showdown.sh first.`
    );
  }
  return candidate;
}

module.exports = { showdownPath };
