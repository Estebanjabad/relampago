  // ---------- live surge warnings (live.json from models/live/build_live_view.py)
  let LV = null, lvT = null, lvSel = null, lvFollow = true, lvTimer = null, lvSpeed = 4, lvPoll = null, lvCur = {};
  const LVKEY = 'lv-state';
  try { const s = JSON.parse(sessionStorage.getItem(LVKEY) || 'null'); if (s) { lvSel = s.sel; lvFollow = s.follow !== false; lvT = s.t; } } catch (e) { /* no storage */ }
  const lvSave = () => { try { sessionStorage.setItem(LVKEY, JSON.stringify({ sel: lvSel, follow: lvFollow, t: lvT })); } catch (e) { /* no storage */ } };
  const lvPct = v => v == null ? '–' : (v < 0.01 ? '<1%' : Math.round(v * 100) + '%');
  const lvDate = i => new Date(new Date(LV.t0).getTime() + i * 60000);
  document.head.append(el('style', {}, txt(`
.lvstat { display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 13px; color: var(--ink-2); margin: 4px 0 10px; }
.lvstat b { color: var(--ink); font-weight: 600; }
.lvstat .on { color: var(--good); } .lvstat .off { color: var(--ink-3); }
.lvside .clock { font: 600 22px var(--f-mono); } .lvside .clock small { font: 13px var(--f-body); color: var(--ink-3); margin-left: 6px; }
.lvside .cnt { color: var(--ink-2); margin: 2px 0 10px; }
.lvside table { width: 100%; border-collapse: collapse; } .lvside th { text-align: left; font-weight: 600; color: var(--ink-2); font-size: 12px; padding: 3px 4px; border-bottom: 1px solid var(--rule); }
.lvside td { padding: 4px; border-bottom: 1px solid var(--grid); font-family: var(--f-mono); font-size: 12.5px; white-space: nowrap; }
.lvside tr.row { cursor: pointer; } .lvside tr.row:hover td { background: var(--chip); } .lvside tr.sel td { background: color-mix(in srgb, var(--model) 14%, transparent); }
.lvside .bar { display: inline-block; height: 8px; border-radius: 2px; background: var(--model); vertical-align: 0; margin-right: 6px; }
.lvside .al { color: var(--warn); font-family: var(--f-body); font-weight: 600; }
.lvside .none { color: var(--ink-3); font-family: var(--f-body); }
.lvmap circle.obj { cursor: pointer; }
.lvkeys { display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 12.5px; color: var(--ink-2); margin-top: 8px; } .lvkeys span { display: inline-flex; align-items: center; gap: 6px; }
.lvpanel .fchart { margin-top: 2px; } .lvpanel h3 { margin: 10px 0 2px; font-size: 13.5px; }
`)));

  function lvPrep(d) {
    d.byMin = Array.from({ length: d.n }, () => []);
    d.byId = new Map();
    d.objects.forEach(o => { o.k = new Map(); o.t.forEach((t, k) => { o.k.set(t, k); d.byMin[t].push(o); }); d.byId.set(o.id, o);
      o.pmax = Math.max(0, ...o.p.filter(v => v != null)); });
    d.maxp = d.byMin.map((os, t) => { let b = null; os.forEach(o => { const p = o.p[o.k.get(t)]; if (p != null && (b == null || p > b)) b = p; }); return b; });
    d.alerts = d.objects.flatMap(o => o.a.map(t => ({ t, o, p: o.p[o.k.get(t)], x: o.x[o.k.get(t)], y: o.y[o.k.get(t)] }))).sort((a, b) => a.t - b.t);
    d.fl = Array.from({ length: d.n }, () => []);
    d.flashes.forEach(([t, x, y]) => { if (t >= -9 && t < d.n) for (let a = Math.max(0, t); a < Math.min(d.n, t + 10); a++) d.fl[a].push([t, x, y]); });
    if (d.replay) {                                   // what happened: alert followed by a surge? surge warned?
      d.alerts.forEach(a => { const s = new Set(a.o.s); a.hit = [0, 1, 2, 3, 4, 5].some(k => s.has(a.t + k)); });
      d.onsets = d.objects.flatMap(o => { const s = new Set(o.s); return o.s.filter(t => !s.has(t - 1)).map(t => ({ t, o, warned: o.a.some(a => a >= t - 5 && a <= t) })); }).sort((a, b) => a.t - b.t);
    }
    const xs = [], ys = [];
    d.objects.forEach(o => o.t.forEach((t, k) => { if (o.g[k] >= 3) { xs.push(o.x[k]); ys.push(o.y[k]); } }));
    d.flashes.forEach(r => { if (Math.hypot(r[1], r[2]) < 130) { xs.push(r[1]); ys.push(r[2]); } });
    const q = (a, p) => { const b = a.slice().sort((u, v) => u - v); return b.length ? b[Math.floor(p * (b.length - 1))] : 0; };
    const x0 = q(xs, .01) - 10, x1 = q(xs, .99) + 10, y0 = q(ys, .01) - 10, y1 = q(ys, .99) + 10, w = Math.max(x1 - x0, y1 - y0, 60);
    d.ext = [(x0 + x1) / 2 - w / 2, -((y0 + y1) / 2 + w / 2), w];
    return d;
  }
  function lvStop() { if (lvTimer) { clearInterval(lvTimer); lvTimer = null; } const b = $('#lvplay'); if (b) { b.textContent = 'Play'; b.classList.remove('on'); } }
  function lvDefaultSel() {
    const a = LV.alerts.filter(a => a.t <= lvT); if (a.length) return a[a.length - 1].o.id;
    let best = null, bp = -1; LV.byMin[lvT].forEach(o => { const k = o.k.get(lvT), p = o.p[k] ?? -1 + o.g[k] / 1e4; if (p > bp) { bp = p; best = o.id; } });
    return best ?? (LV.objects[0] && LV.objects[0].id);
  }

  function lvMap(box) {
    const [vx, vy, w] = LV.ext, u = w / 100, t = lvT;
    const svg = sv('svg', { class: 'map lvmap', viewBox: `${vx} ${vy} ${w} ${w}`, role: 'img', 'aria-label': `Storm objects and their surge probability at ${hm(lvDate(t))} local time` });
    const ns = { 'vector-effect': 'non-scaling-stroke' };
    svg.append(sv('circle', { cx: 0, cy: 0, r: 100, fill: 'none', stroke: 'var(--rule)', 'stroke-width': 1, 'stroke-dasharray': '4 4', ...ns }));
    for (let r = 25; r < 100; r += 25) svg.append(sv('circle', { cx: 0, cy: 0, r, fill: 'none', stroke: 'var(--grid)', 'stroke-width': 1, ...ns }));
    svg.append(sv('path', { d: `M${-2 * u} 0H${2 * u}M0 ${-2 * u}V${2 * u}`, stroke: 'var(--ink-2)', 'stroke-width': 1.5, ...ns }));
    if (Math.abs(LV.center[0] + 31.7) < 0.01 && Math.abs(LV.center[1] + 64.1) < 0.01) {      // Córdoba city
      const cx = -7.6, cy = -31.1;
      svg.append(sv('rect', { x: cx - .8 * u, y: cy - .8 * u, width: 1.6 * u, height: 1.6 * u, fill: 'var(--ink-2)' }));
      const tx = sv('text', { x: cx + 1.6 * u, y: cy + .8 * u, 'font-size': 2.3 * u, fill: 'var(--ink-2)', 'font-family': 'var(--f-body)' }); tx.textContent = 'Córdoba'; svg.append(tx);
    }
    // GLM flashes of the last 10 min (darker = newer)
    const byAge = Array.from({ length: 10 }, () => '');
    LV.fl[t].forEach(([ft, x, y]) => { const a = t - ft; if (a < 0 || a > 9) return; const s = (a === 0 ? .45 : .3) * u; byAge[a] += `M${(x - s).toFixed(1)} ${(-y - s).toFixed(1)}h${(2 * s).toFixed(2)}v${(2 * s).toFixed(2)}h${(-2 * s).toFixed(2)}z`; });
    byAge.forEach((d, a) => { if (d) svg.append(sv('path', { d, fill: 'var(--glm)', 'fill-opacity': a === 0 ? .85 : .5 - a * .035 })); });
    const os = LV.byMin[t];
    // tracks: last 20 min
    os.forEach(o => { let d = ''; o.t.forEach((tt, k) => { if (tt > t || tt < t - 20) return; d += (d ? 'L' : 'M') + o.x[k] + ' ' + (-o.y[k]); });
      if (d.includes('L')) svg.append(sv('path', { d, fill: 'none', stroke: o.id === lvSel ? 'var(--ink)' : 'var(--ink-3)', 'stroke-width': o.id === lvSel ? 1.6 : 1, opacity: .7, ...ns })); });
    // alerts of the last 10 min
    LV.alerts.forEach(al => { const a = t - al.t; if (a < 0 || a > 9) return; const x = al.x, y = -al.y - 1.5 * u, s = 2.4 * u;
      svg.append(sv('path', { d: `M${x} ${y - s * 1.6}L${x + s} ${y}L${x - s} ${y}Z`, fill: 'var(--warn)', 'fill-opacity': 1 - a * .07, stroke: 'var(--surface)', 'stroke-width': 1.5, ...ns })); });
    // objects: size = GLM flashes in 10 min; fill = surge probability (hollow: not scored)
    const R = g => u * (1.2 + 1.6 * Math.log1p(g) / Math.LN10);
    [...os].sort((a, b) => (a.id === lvSel) - (b.id === lvSel)).forEach(o => {
      const k = o.k.get(t), p = o.p[k], x = o.x[k], y = -o.y[k], r = R(o.g[k]);
      const c = sv('circle', { class: 'obj', cx: x, cy: y, r, fill: p == null ? 'var(--surface)' : 'var(--model)', 'fill-opacity': p == null ? .6 : .12 + .88 * Math.min(1, p / .4),
        stroke: p == null ? 'var(--glm)' : 'var(--model)', 'stroke-width': 1.5, ...(p == null ? { 'stroke-dasharray': '2 2' } : {}), ...ns });
      const tl = sv('title'); tl.textContent = `Storm ${o.id}: ${p == null ? 'not scored' : 'surge chance ' + lvPct(p)}, ${o.g[k]} GLM flashes in 10 min`; c.append(tl);
      c.addEventListener('click', () => { lvSel = o.id; lvSave(); lvDraw(true); });
      svg.append(c);
      if (o.id === lvSel) svg.append(sv('circle', { cx: x, cy: y, r: r + 1.2 * u, fill: 'none', stroke: 'var(--ink)', 'stroke-width': 2, ...ns }));
      if (p != null && (p >= 0.05 || o.id === lvSel)) {
        const tx = sv('text', { x: x + r + .8 * u, y: y + .9 * u, 'font-size': 2.6 * u, 'font-family': 'var(--f-mono)', 'font-weight': 600, fill: 'var(--ink)', stroke: 'var(--surface)', 'stroke-width': .5 * u, 'paint-order': 'stroke' });
        tx.textContent = lvPct(p); svg.append(tx);
      }
    });
    const sb = sv('g'), bx = vx + 4 * u, by = vy + w - 4 * u;
    sb.append(sv('path', { d: `M${bx} ${by}H${bx + 25}`, stroke: 'var(--ink)', 'stroke-width': 2, ...ns }));
    const st = sv('text', { x: bx, y: by - 1.5 * u, 'font-size': 2.4 * u, fill: 'var(--ink-2)', 'font-family': 'var(--f-body)' }); st.textContent = '25 km'; sb.append(st); svg.append(sb);
    box.replaceChildren(svg);
  }

  function lvSide(side) {
    const t = lvT, d = lvDate(t), os = LV.byMin[t];
    const sc = os.filter(o => o.p[o.k.get(t)] != null).sort((a, b) => o2p(b) - o2p(a));
    function o2p(o) { return o.p[o.k.get(t)]; }
    side.replaceChildren();
    const ck = el('div', { class: 'clock' }, hm(d)); ck.append(el('small', {}, `local · ${hmU(d)} UTC · ${dl(d)}`)); side.append(ck);
    side.append(el('div', { class: 'cnt' }, `${os.length} storm object${os.length === 1 ? '' : 's'} tracked, ${sc.length} scored`));
    if (!sc.length) { side.append(el('div', { class: 'none' }, os.length ? 'No storm is old and active enough to be scored this minute.' : 'No lightning near the network this minute.')); return; }
    const tb = el('table'); tb.append(el('thead', {}, el('tr', {}, [el('th', {}, 'Storm'), el('th', {}, 'Surge chance'), el('th', { title: 'GLM flashes in the last 10 min' }, 'GLM/10 min'), el('th', {}, 'Age')])));
    const body = el('tbody');
    sc.slice(0, 14).forEach(o => {
      const k = o.k.get(t), p = o.p[k], alerted = o.a.some(a => a <= t && a > t - 10);
      const pc = el('td'); pc.append(el('span', { class: 'bar', style: `width:${Math.max(2, Math.round(70 * Math.min(1, p / .4)))}px` }), txt(lvPct(p)));
      if (alerted) pc.append(el('span', { class: 'al' }, ' ▲ alert'));
      const tr = el('tr', { class: 'row' + (o.id === lvSel ? ' sel' : ''), tabindex: '0' }, [el('td', {}, String(o.id)), pc, el('td', {}, String(o.g[k])), el('td', {}, (t - o.t[0]) + ' min')]);
      const pick = () => { lvSel = o.id; lvSave(); lvDraw(true); };
      tr.addEventListener('click', pick); tr.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); } });
      body.append(tr);
    });
    tb.append(body); side.append(tb);
    if (sc.length > 14) side.append(el('div', { class: 'none' }, `and ${sc.length - 14} more below 1%`));
  }

  // stacked time panels sharing one x axis (minute index a..b). panel: {h, title, top, ticks, fmt, unit, series:[{v,color,w,dash,op}], bands, hline, marks}
  function lvPanels(panels, a, b, label, tipRows, curKey) {
    const box = el('div', { class: 'fchart' }), tip = tipFor(box);
    requestAnimationFrame(() => {
      const W = widthOf(box), M = { l: 46, r: 14, t: 20, b: 6 }, gap = 30, axisH = 24;
      const H = panels.reduce((s, p) => s + p.h + gap, 0) + axisH - gap + M.t;
      const span = Math.max(1, b - a), X = i => M.l + (W - M.l - M.r) * (i - a) / span;
      const svg = sv('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': label });
      let y0 = M.t;
      panels.forEach(p => {
        const Y = v => y0 + p.h - p.h * Math.min(Math.max(v, 0), p.top) / p.top;
        if (p.title) { const tt = sv('text', { x: M.l, y: y0 - 7, class: 'tz', 'text-anchor': 'start' }); tt.textContent = p.title; svg.append(tt); }
        (p.bands || []).forEach(([s, e]) => svg.append(sv('rect', { x: X(s) - .5, y: y0, width: Math.max(2, X(e + 1) - X(s)), height: p.h, fill: 'var(--warn)', opacity: .16 })));
        p.ticks.forEach(v => { svg.append(sv('line', { x1: M.l, x2: W - M.r, y1: Y(v), y2: Y(v), stroke: 'var(--grid)' })); const tx = sv('text', { x: M.l - 6, y: Y(v) + 4, 'text-anchor': 'end' }); tx.textContent = p.fmt(v); svg.append(tx); });
        svg.append(sv('line', { x1: M.l, x2: W - M.r, y1: y0 + p.h, y2: y0 + p.h, stroke: 'var(--rule)' }));
        if (p.hline != null) svg.append(sv('line', { x1: M.l, x2: W - M.r, y1: Y(p.hline), y2: Y(p.hline), stroke: 'var(--warn)', 'stroke-width': 1.2, 'stroke-dasharray': '5 3' }));
        p.series.forEach(s => { let d = '', pen = false; s.v.forEach((v, j) => { const i = a + j; if (v == null) { pen = false; return; } d += (pen ? 'L' : 'M') + X(i).toFixed(1) + ' ' + Y(v).toFixed(1); pen = true; });
          svg.append(sv('path', { d, fill: 'none', stroke: s.color, 'stroke-width': s.w || 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round', ...(s.dash ? { 'stroke-dasharray': s.dash } : {}), ...(s.op ? { opacity: s.op } : {}) })); });
        (p.marks || []).forEach(m => { const x = X(m.i), y = Y(m.v) - 3, s = 5;
          if (m.kind === 'onset') svg.append(sv('path', { d: `M${x} ${y0 + p.h}V${y0 + p.h - 9}`, stroke: 'var(--lma)', 'stroke-width': 2.5, 'stroke-linecap': 'round' }));
          else svg.append(sv('path', { d: `M${x} ${y - s * 1.6}L${x + s} ${y}L${x - s} ${y}Z`, fill: m.hollow ? 'var(--surface)' : 'var(--warn)', stroke: m.hollow ? 'var(--warn)' : 'var(--surface)', 'stroke-width': 1.5 })); });
        y0 += p.h + gap;
      });
      const yb = y0 - gap;
      const stepMin = [5, 10, 15, 30, 60, 120, 180].find(s => span / s <= Math.max(3, Math.floor((W - M.l) / 70))) || 360;
      const a0 = new Date(LV.t0).getTime() / 60000 + a;
      for (let m = Math.ceil((a0 + LOFF) / stepMin) * stepMin - LOFF; m <= a0 + span; m += stepMin) {
        const x = X(a + m - a0); svg.append(sv('line', { x1: x, x2: x, y1: yb, y2: yb + 4, stroke: 'var(--ink-3)' }));
        const tx = sv('text', { x, y: yb + 16, 'text-anchor': 'middle' }); tx.textContent = hm(new Date(m * 60000)); svg.append(tx);
      }
      const cur = sv('line', { y1: M.t, y2: yb, stroke: 'var(--ink)', 'stroke-width': 1, opacity: .55 }); svg.append(cur);
      const setCur = i => { const ok = i >= a && i <= b; cur.setAttribute('visibility', ok ? 'visible' : 'hidden'); if (ok) { cur.setAttribute('x1', X(i)); cur.setAttribute('x2', X(i)); } };
      setCur(lvT); lvCur[curKey] = setCur;
      const hair = sv('line', { y1: M.t, y2: yb, stroke: 'var(--ink-3)', visibility: 'hidden', 'stroke-dasharray': '2 2' }); svg.append(hair);
      const hit = sv('rect', { x: M.l, y: 0, width: W - M.l - M.r, height: H, fill: 'transparent', style: 'cursor:pointer' }); svg.append(hit);
      const at = e => { const r = svg.getBoundingClientRect(), sx = (e.clientX - r.left) * W / r.width; return [Math.max(a, Math.min(b, Math.round(a + (sx - M.l) / (W - M.l - M.r) * span))), r]; };
      hit.addEventListener('pointermove', e => { const [i, r] = at(e); hair.setAttribute('x1', X(i)); hair.setAttribute('x2', X(i)); hair.setAttribute('visibility', 'visible');
        const d = lvDate(i); showTip(tip, box, X(i) * r.width / W, [`${hm(d)} local (${hmU(d)} UTC) · click to show this minute`, ...tipRows(i)]); });
      hit.addEventListener('pointerleave', () => { hair.setAttribute('visibility', 'hidden'); tip.hidden = true; });
      hit.addEventListener('click', e => { lvStop(); lvFollow = false; lvT = at(e)[0]; lvSave(); lvDraw(false); });
      box.prepend(svg);
    });
    return box;
  }
  const lvKey = (kind, color, label, dash) => { const sw = sv('svg', { width: 22, height: 12 });
    if (kind === 'line') sw.append(sv('line', { x1: 1, y1: 6, x2: 21, y2: 6, stroke: color, 'stroke-width': 2.5, 'stroke-linecap': 'round', ...(dash ? { 'stroke-dasharray': dash } : {}) }));
    else if (kind === 'band') sw.append(sv('rect', { x: 1, y: 0, width: 20, height: 12, fill: color, opacity: .3 }));
    else if (kind === 'tri') sw.append(sv('path', { d: 'M11 1L17 11H5Z', fill: dash ? 'var(--surface)' : color, stroke: color, 'stroke-width': 1.5 }));
    else if (kind === 'tick') sw.append(sv('path', { d: 'M11 2V11', stroke: color, 'stroke-width': 2.5, 'stroke-linecap': 'round' }));
    return el('span', {}, [sw, txt(label)]); };
  const ptop = v => { const m = Math.max(LV.thr * 1.6, v * 1.1); const tk = niceTicks(0, m, 3); return [Math.max(tk[tk.length - 1], m), tk]; };

  function lvOverview() {
    const n = LV.n, r5 = movAvg(LV.rate, 5);
    const [pt, ptk] = ptop(Math.max(0, ...LV.maxp.filter(v => v != null)));
    const rmax = Math.max(5, ...r5), rtk = niceTicks(0, rmax * 1.05, 3);
    const marks = LV.alerts.map(al => ({ i: al.t, v: al.p, hollow: LV.replay && !al.hit }));
    if (LV.replay) LV.onsets.forEach(o => marks.push({ i: o.t, v: 0, kind: 'onset' }));
    const box = lvPanels([
      { h: 90, title: 'GLM flashes per minute within 100 km (5-min mean)', top: Math.max(rtk[rtk.length - 1], rmax * 1.05), ticks: rtk, fmt: v => f(v, 0), series: [{ v: r5, color: 'var(--glm)', w: 1.8 }] },
      { h: 120, title: 'Highest surge chance among scored storms', top: pt, ticks: ptk, fmt: v => Math.round(v * 100) + '%', hline: LV.thr, series: [{ v: LV.maxp, color: 'var(--model)', w: 1.8 }], marks }],
      0, n - 1, 'Regional GLM flash rate and the highest surge chance per minute',
      i => { const al = LV.alerts.filter(a => a.t === i);
        return [['GLM flashes/min (100 km)', f(LV.rate[i], 0)], ['Highest surge chance', lvPct(LV.maxp[i])], ...al.map(a => ['▲ Alert, storm ' + a.o.id, lvPct(a.p) + (LV.replay ? (a.hit ? ', surge followed' : ', no surge') : '')])]; }, 'all');
    const keys = el('div', { class: 'lvkeys' }, [lvKey('line', 'var(--glm)', 'GLM flash rate'), lvKey('line', 'var(--model)', 'Highest surge chance'), lvKey('line', 'var(--warn)', `Alert threshold (${lvPct(LV.thr)})`, '5 3'),
      lvKey('tri', 'var(--warn)', LV.replay ? 'Alert followed by a surge' : 'Alert')]);
    if (LV.replay) keys.append(lvKey('tri', 'var(--warn)', 'Alert, no surge followed', true), lvKey('tick', 'var(--lma)', 'Surge began (scored storm, from LMA)'));
    return [box, keys];
  }

  function lvObject() {
    const o = LV.byId.get(lvSel); if (!o) return [el('p', { class: 'status' }, 'Click a storm on the map or in the list to see its history.')];
    const a = Math.max(0, o.t[0] - 5), b = Math.min(LV.n - 1, o.t[o.t.length - 1] + 5), L = b - a + 1;
    const at = (arr, i) => { const k = o.k.get(i); return k == null ? null : arr[k]; };
    const glm = Array.from({ length: L }, (_, j) => { const v = at(o.g, a + j); return v == null ? null : v / 10; });
    const p = Array.from({ length: L }, (_, j) => at(o.p, a + j));
    const series = [{ v: glm, color: 'var(--glm)', w: 1.8, dash: '1.5 3.5' }];
    let lma = null, bands = [];
    if (LV.replay && o.l) {
      const raw = Array.from({ length: L }, (_, j) => at(o.l, a + j));
      lma = raw.map((v, j) => v == null ? null : (j && raw[j - 1] != null ? (v + raw[j - 1]) / 2 : v));
      series.unshift({ v: lma, color: 'var(--lma)', w: 2.2 });
      const s = [...o.s].sort((u, v) => u - v); let i = 0;
      while (i < s.length) { let j = i; while (j + 1 < s.length && s[j + 1] === s[j] + 1) j++; bands.push([s[i], s[j]]); i = j + 1; }
    }
    const vmax = Math.max(5, ...series.flatMap(s => s.v.filter(v => v != null))), tk = niceTicks(0, vmax * 1.05, 3);
    const [pt, ptk] = ptop(o.pmax);
    const marks = o.a.map(t => ({ i: t, v: at(o.p, t), hollow: LV.replay && !LV.alerts.find(x => x.o === o && x.t === t).hit }));
    const age = o.t[o.t.length - 1] - o.t[0];
    const box = lvPanels([
      { h: 120, title: 'Flashes per minute', top: Math.max(tk[tk.length - 1], vmax * 1.05), ticks: tk, fmt: v => f(v, 0), series, bands },
      { h: 100, title: 'Surge chance (next 10 min)', top: pt, ticks: ptk, fmt: v => Math.round(v * 100) + '%', hline: LV.thr, series: [{ v: p, color: 'var(--model)', w: 2 }], marks, bands }],
      a, b, `Storm ${o.id}: flash rate and surge chance`,
      i => { const k = o.k.get(i); if (k == null) return [['Storm ' + o.id, 'not tracked']];
        const rows = [['GLM, last 10 min', f(o.g[k] / 10, 1) + '/min']];
        if (lma) rows.push(['LMA, 2-min mean', lma[i - a] == null ? '–' : f(lma[i - a], 1) + '/min']);
        rows.push(['Surge chance', o.p[k] == null ? 'not scored' : lvPct(o.p[k])]);
        if (o.m.includes(i)) rows.push(['Note', 'just merged: not scored']);
        if (o.a.includes(i)) rows.push(['▲ Alert', '']);
        if (LV.replay && o.s.includes(i)) rows.push(['A surge follows', 'yes']);
        return rows; }, 'obj');
    const keys = el('div', { class: 'lvkeys' }, []);
    if (lma) keys.append(lvKey('line', 'var(--lma)', 'LMA flash rate (what happened)'));
    keys.append(lvKey('line', 'var(--glm)', 'GLM, last-10-min mean', '1.5 3.5'), lvKey('line', 'var(--model)', 'Surge chance'), lvKey('line', 'var(--warn)', 'Alert threshold', '5 3'), lvKey('tri', 'var(--warn)', 'Alert'));
    if (lma) keys.append(lvKey('band', 'var(--warn)', 'Minutes followed by a surge (what the model tries to predict)'));
    const tr = el('p', { class: 'take' }, `Tracked for ${age} min, from ${hm(lvDate(o.t[0]))} to ${hm(lvDate(o.t[o.t.length - 1]))} local; most GLM flashes in 10 min ${Math.max(...o.g)}; highest surge chance ${lvPct(o.pmax)}; ${o.a.length} alert${o.a.length === 1 ? '' : 's'}.`);
    return [tr, box, keys];
  }

  function lvDraw(full) {
    $('#lvtime').value = lvT;
    const d = lvDate(lvT); $('#lvclock').textContent = hm(d);
    lvMap($('#lvmap')); lvSide($('#lvside'));
    Object.values(lvCur).forEach(fn => fn(lvT));
    if (full) { delete lvCur.obj; const sec = $('#lvobj'); sec.replaceChildren(el('h2', {}, lvSel == null ? 'Storm history' : `Storm ${lvSel}`), ...lvObject()); }
  }

  function lvLate() {                                  // warn when a running run's data stops arriving
    const e = $('#lvlate'); if (!e || !LV) return;
    const late = Math.round((Date.now() - new Date(LV.built).getTime()) / 60000);
    e.textContent = LV.running && late >= 4 ? `⚠ no update for ${late} min: the runner may have stopped or lost its connection` : '';
  }
  function renderLive() {
    lvStop(); lvCur = {};
    const root = $('#liv'); root.innerHTML = '';
    const n = LV.n;
    if (LV.replay && lvT == null) { const h = LV.alerts.find(a => a.hit); lvT = h ? h.t : n - 1; lvFollow = false; }
    if (lvT == null || lvFollow || lvT >= n) lvT = n - 1;
    if (lvSel == null || !LV.byId.has(lvSel)) lvSel = lvDefaultSel();
    const tr = LV.train;
    const take = `Every minute, a runner on the cluster tracks storms in GOES GLM lightning and gives each storm the <b>chance that its lightning surges</b>: that its LMA flash rate at least doubles, to 10 flashes/min or more, over the next 10 minutes. An <b>alert</b> fires when a storm's chance first rises past ${lvPct(LV.thr)}. Storms are scored once they are 10 min old, have at least 3 GLM flashes in 10 min and have not just merged with another. In cross-validation on the ${tr.episodes} RELAMPAGO surges, alerts at this setting warned ${Math.round(tr.warned * 100)}% of surges, with ${f(tr.wrong_h, 1)} wrong alerts per active storm hour. <i>Experimental research output, not an official warning.</i>`
      + (LV.replay ? ' <br><b>This is a replay of a past storm</b>, run minute by minute exactly as it would run live (it matches the batch pipeline input for input), with the LMA network’s observations added to show what really happened. The model was trained on this season, so its replays look somewhat better than the cross-validated figures.'
        : window.LV_STANDALONE ? ' This page checks for new data every 30 seconds: while the runner is on, the map moves to the newest minute by itself (unless you are looking back in time; press Latest to follow again).'
        : ' The page does not reach the cluster by itself: it shows the run as of its last update (time above). Ask Claude to update it, or to keep updating it every few minutes while a storm is on; an open page picks up a new update on its own or on reload.');
    const s = section('live', 'Live surge warnings', take);
    const d0 = lvDate(0), d1 = lvDate(n - 1), bt = new Date(LV.built);
    const stat = el('div', { class: 'lvstat' });
    stat.append(el('span', {}, [el('b', {}, LV.label)]), el('span', {}, `${dl(d0)}, ${hm(d0)}–${hm(d1)} local (${hmU(d0)}–${hmU(d1)} UTC)`));
    if (!LV.replay) stat.append(el('span', { class: LV.running ? 'on' : 'off' }, LV.running ? '● runner on' : '○ runner stopped: showing its last run'),
      el('span', {}, `updated ${dl(bt)}, ${hm(bt)} local`));
    if (!LV.replay) stat.append(el('span', { class: 'off', id: 'lvlate' }));
    stat.append(el('span', {}, `${LV.alerts.length} alert${LV.alerts.length === 1 ? '' : 's'}`));
    if (LV.replay) stat.append(el('span', {}, `${LV.alerts.filter(a => a.hit).length} followed by a surge · ${LV.onsets.filter(o => o.warned).length} of ${LV.onsets.length} surges warned`));
    const play = el('div', { class: 'cplay' });
    const pb = el('button', { type: 'button', id: 'lvplay' }, 'Play');
    const prev = el('button', { type: 'button', 'aria-label': 'Previous minute' }, '‹'), next = el('button', { type: 'button', 'aria-label': 'Next minute' }, '›');
    const rng = el('input', { type: 'range', id: 'lvtime', min: 0, max: n - 1, value: lvT, 'aria-label': 'Minute' });
    const spd = el('select', { 'aria-label': 'Speed' }); [[2, '2 min/s'], [4, '4 min/s'], [8, '8 min/s']].forEach(([v, l]) => { const o = el('option', { value: v }, l); if (v === lvSpeed) o.selected = true; spd.append(o); });
    const latest = el('button', { type: 'button' }, 'Latest');
    play.append(pb, prev, rng, next, spd, latest, el('span', { class: 'clock', id: 'lvclock' }, ''));
    const grid = el('div', { class: 'cmap' }), side = el('div', { class: 'cside lvside', id: 'lvside' });
    grid.append(el('div', { id: 'lvmap' }), side);
    const keys = el('div', { class: 'lvkeys' });
    keys.append(html(`<span><svg width="16" height="16"><circle cx="8" cy="8" r="6" fill="var(--model)" fill-opacity=".85" stroke="var(--model)" stroke-width="1.5"/></svg>Scored storm: darker = higher surge chance (full at 40%+)</span><span><svg width="16" height="16"><circle cx="8" cy="8" r="6" fill="var(--surface)" stroke="var(--glm)" stroke-width="1.5" stroke-dasharray="2 2"/></svg>Not scored (too young, too few flashes, or just merged)</span><span><svg width="34" height="16"><circle cx="5" cy="10" r="2.5" fill="none" stroke="var(--ink-2)"/><circle cx="14" cy="9" r="4" fill="none" stroke="var(--ink-2)"/><circle cx="27" cy="8" r="6" fill="none" stroke="var(--ink-2)"/></svg>Size: GLM flashes in 10 min (3 · 30 · 300)</span><span><svg width="14" height="14"><path d="M7 1L13 12H1Z" fill="var(--warn)"/></svg>Alert (shown for 10 min)</span><span><svg width="14" height="14"><rect x="5" y="5" width="4" height="4" fill="var(--glm)"/></svg>GLM flash, last 10 min</span><span><svg width="22" height="10"><line x1="1" y1="5" x2="21" y2="5" stroke="var(--ink-3)"/></svg>Track, last 20 min</span><span>Rings every 25 km around the LMA network centre; dashed: 100 km</span>`));
    s.append(stat, play, grid, keys);
    root.append(s);
    const ov = section('lvall', 'All storms over time', 'Click anywhere on the charts to show that minute on the map.', ...lvOverview());
    root.append(ov);
    const os = el('section', { class: 'f lvpanel', id: 'lvobj' }); root.append(os);
    if (LV.replay) {
      const rows = LV.alerts.map(a => ({ a }));
      root.append(section('lvalerts', 'Alerts in this replay', `An alert counts as followed by a surge when the storm’s LMA flash rate surged within 5 min after it. Surges are counted on scored storms only, as in the model’s evaluation; a surge counts as warned when an alert came up to 5 min before it began.`,
        table([{ label: 'Time (local)', get: r => hm(lvDate(r.a.t)) }, { label: 'Storm', get: r => String(r.a.o.id) }, { label: 'Surge chance', get: r => lvPct(r.a.p) },
               { label: 'Followed by a surge?', get: r => r.a.hit ? 'yes' : 'no' }], rows)));
    }
    const draw = full => lvDraw(full);
    rng.addEventListener('input', () => { lvFollow = +rng.value === n - 1; lvT = +rng.value; lvSave(); draw(false); });
    prev.addEventListener('click', () => { lvStop(); lvFollow = false; lvT = Math.max(0, lvT - 1); lvSave(); draw(false); });
    next.addEventListener('click', () => { lvStop(); lvT = Math.min(n - 1, lvT + 1); lvFollow = lvT === n - 1; lvSave(); draw(false); });
    latest.addEventListener('click', () => { lvStop(); lvFollow = true; lvT = n - 1; lvSave(); draw(false); });
    spd.addEventListener('change', () => { lvSpeed = +spd.value; if (lvTimer) { lvStop(); pb.click(); } });
    pb.addEventListener('click', () => {
      if (lvTimer) { lvStop(); return; }
      if (lvT >= n - 1) lvT = 0;
      lvFollow = false; pb.textContent = 'Pause'; pb.classList.add('on');
      lvTimer = setInterval(() => { lvT = Math.min(n - 1, lvT + 1); lvSave(); draw(false); if (lvT >= n - 1) lvStop(); }, 1000 / lvSpeed);
    });
    draw(true); lvLate();
    const SA = !!window.LV_STANDALONE;
    if (!lvPoll && (LV.running || SA)) lvPoll = setInterval(() => {   // pick up new data (standalone page: uploaded every minute)
      if (!SA && location.hash !== '#live') return;
      fetch(SA ? 'live.json?t=' + Date.now() : 'live.json', { cache: 'no-store' }).then(r => r.ok ? r.json() : null)
        .then(d => { if (d && d.built !== LV.built) { LV = lvPrep(d); if (!lvTimer) { const y = window.scrollY; renderLive(); requestAnimationFrame(() => requestAnimationFrame(() => window.scrollTo(0, y))); } } lvLate(); }).catch(() => lvLate());
    }, SA ? 30000 : 60000);
  }
