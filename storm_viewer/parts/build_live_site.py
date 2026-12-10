"""Standalone live surge page for Cloudflare R2: storm_viewer/live_site/index.html.

The viewer's Live tab (parts/live.js) on a page of its own, with the viewer's styles and the shared helpers it uses
(copied from site/index.html, so the two stay in step). It loads live.json from the same address and checks for new
data every 30 s (window.LV_STANDALONE). Uploaded by the runner at start (live_surge.py --publish) or by r2.py page.
Run: python3 storm_viewer/parts/build_live_site.py
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE = HERE.parent / 'site' / 'index.html'
OUT = HERE.parent / 'live_site' / 'index.html'
VIEWER = 'https://claude.ai/artifact/Arn9q7LjB92vo6DfoZFMnT'
CONSTS = ['$', 'NS', 'el', 'sv', 'txt', 'f', 'html', 'widthOf', 'MONS', 'p2', 'LOFF', 'lt', 'hmU', 'hm', 'dl']
FUNCS = ['section', 'table', 'tipFor', 'showTip', 'niceTicks', 'movAvg']


def main():
    src = SITE.read_text()
    styles = '\n'.join(re.findall(r'<style>(.*?)</style>', src, re.S))
    fonts = '\n'.join(l for l in src.splitlines()[:12] if l.startswith('<link'))
    mark = src.index('// ---------- live surge warnings')
    main_js = src[src.rindex('<script>', 0, mark):mark]   # the viewer script that holds the Live tab, up to the tab
    lines = main_js.splitlines()
    helpers = []
    for name in CONSTS:                                   # one-line definitions, first one in the main script
        pat = re.compile(rf'^  const {re.escape(name)} = ')
        hit = [l for l in lines if pat.match(l)]
        assert hit, name
        helpers.append(hit[0])
    for name in FUNCS:                                    # function blocks: up to the closing brace at 2 spaces
        i = next(k for k, l in enumerate(lines) if l.startswith(f'  function {name}('))
        if lines[i].rstrip().endswith('}') and lines[i].count('{') == lines[i].count('}'):
            helpers.append(lines[i]); continue
        j = next(k for k in range(i + 1, len(lines)) if lines[k] == '  }')
        helpers += lines[i:j + 1]
    live = (HERE / 'live.js').read_text()
    touch = next((m.group(0) for m in re.finditer(r'<script>.*?</script>', src, re.S) if 'pointercancel' in m.group(0)), '')   # phone tap readouts
    page = f'''<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RELAMPAGO live surge warnings</title>
<meta name="description" content="Experimental live lightning-surge warnings for storms near Córdoba, Argentina, from GOES satellite lightning data.">
<link rel="preconnect" href="https://fonts.googleapis.com">
{fonts}
<style>{styles}
.top .lede a {{ color: inherit; }}
</style>
</head><body>
<header class="top"><div class="wrap">
  <h1>RELAMPAGO live surge warnings</h1>
  <p class="lede">Experimental research output, updated every minute while the runner is on: which storms near Córdoba are likely to see their lightning surge in the next 10 minutes, from GOES-19 satellite lightning (GLM) and cloud-top (ABI) data. Not an official warning. The research behind it is in the <a href="{VIEWER}">RELAMPAGO storm viewer</a>.</p>
</div></header>
<main class="wrap fnd" id="liv"><div class="status">Loading…</div></main>
<script>
window.LV_STANDALONE = true;
(() => {{
{chr(10).join(helpers)}

{live}
  function load() {{
    fetch('live.json?t=' + Date.now(), {{ cache: 'no-store' }})
      .then(r => {{ if (r.status === 404) throw new Error('none'); if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); }})
      .then(d => {{ LV = lvPrep(d); renderLive(); }})
      .catch(e => {{ $('#liv').replaceChildren(el('div', {{ class: 'status' }}, e.message === 'none' ? 'No run has been published yet. This page shows one as soon as the runner starts.' : 'Could not load the data (' + e.message + '). Trying again every 30 s.'));
        setTimeout(load, 30000); }});
  }}
  load();
  let rz; window.addEventListener('resize', () => {{ clearTimeout(rz); rz = setTimeout(() => {{ if (LV) renderLive(); }}, 200); }});
}})();
</script>
{touch}
</body></html>
'''
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page)
    print(f'{OUT}: {len(page) / 1e3:.0f} kB, helpers {", ".join(CONSTS + FUNCS)}')


if __name__ == '__main__':
    main()
