"""Insert parts/live.js and the Live tab into the viewer page: python3 parts/add_live_tab.py <page without the tab> <out>"""
import sys
from pathlib import Path
s = Path(sys.argv[1]).read_text(); part = (Path(__file__).parent / 'live.js').read_text()
R = [('<a href="#surges" id="tab-surges">Surges</a>', '<a href="#surges" id="tab-surges">Surges</a><a href="#live" id="tab-live">Live</a>'),
     ('<div id="view-houston" hidden>', '<div id="view-live" hidden><main class="wrap fnd" id="liv"><div class="status">Loading the live surge warnings…</div></main></div>\n<div id="view-houston" hidden>'),
     ('  // ---------- routing between the three views\n', part + '\n  // ---------- routing between the three views\n'),
     ("location.hash === '#cells' ? 'cells' : 'storms';", "location.hash === '#cells' ? 'cells' : location.hash === '#live' ? 'live' : 'storms';"),
     ("['storms', 'findings', 'recent', 'jumps', 'surges', 'houston', 'cells'].forEach(k =>", "['storms', 'findings', 'recent', 'jumps', 'surges', 'houston', 'cells', 'live'].forEach(k =>"),
     ("    if (v === 'cells') {", """    if (v === 'live') {
      if (!LV) fetch('live.json', { cache: 'no-store' }).then(r => { if (!r.ok) throw new Error(r.status); return r.json(); }).then(d => { LV = lvPrep(d); renderLive(); })
        .catch(e => { $('#liv').textContent = 'Could not load live.json (' + e.message + '). Build it with models/live/build_live_view.py and republish.'; });
      else renderLive();
    } else lvStop();
    if (v === 'cells') {"""),
     ("if (XD && location.hash === '#houston') renderSites(); }, 200); });", "if (XD && location.hash === '#houston') renderSites(); if (LV && location.hash === '#live') renderLive(); }, 200); });")]
for a, b in R:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
Path(sys.argv[2]).write_text(s); print('ok', len(s))
