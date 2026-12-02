  // ---------- lightning surges (surges.json from models/jumps/build_surge_view.py)
  let SD = null, sOnly = true, sMode = 'nowcast';
  const pcs = v => v == null ? '–' : Math.round(v * 100) + '%';
  const SMOD = { gbm_nopred: 'LightGBM on satellite object features', glm_trend: 'GLM rate trend (logistic)', lma_past: 'True LMA trend (reference, not operational)', gbm_extra: 'LightGBM + 1-min ABI cooling' };
  function surgeChart(o, t0ms, { height = 150, label = '' } = {}) {
    const box = el('div', { class: 'fchart' }), tip = tipFor(box);
    requestAnimationFrame(() => {
      const strip = 16, W = widthOf(box), H = height + strip, M = { l: 40, r: 40, t: 10, b: 24 + strip };
      const L = o.l.length, span = Math.max(1, L - 1), l2 = r2of(o.l), g2 = r2of(o.g);
      const nowc = sMode === 'nowcast', obsMax = Math.max(10, ...l2.filter(v => v != null), ...(nowc ? o.fa : g2).filter(v => v != null));
      const vmax = nowc ? Math.max(obsMax, Math.min(1.3 * obsMax, Math.max(0, ...o.n90.filter(v => v != null)))) : obsMax;
      const tk = niceTicks(0, vmax * 1.08, H < 170 ? 3 : 4), top = Math.max(tk[tk.length - 1], vmax * 1.08);
      const pm = Math.max(o.thr * 1.5, 0.1, ...o.p.filter(v => v != null)), ptk = niceTicks(0, pm * 1.05, 3), ptop = Math.max(ptk[ptk.length - 1], pm * 1.05);
      const rise = sMode === 'rise', RLO = 0.25, RHI = 4;
      const X = i => M.l + (W - M.l - M.r) * i / span, Y = v => H - M.b - (H - M.t - M.b) * Math.min(v, top) / top;
      const YP = v => H - M.b - (H - M.t - M.b) * Math.min(v, ptop) / ptop;
      const YR = v => H - M.b - (H - M.t - M.b) * (Math.log2(Math.min(Math.max(v, RLO), RHI)) - Math.log2(RLO)) / (Math.log2(RHI) - Math.log2(RLO));
      const svg = sv('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': label });
      const inY = new Set(); o.y.forEach(([a, b]) => { for (let i = a; i <= b; i++) inY.add(i); });
      o.y.forEach(([a, b]) => svg.append(sv('rect', { x: X(a), y: M.t, width: Math.max(2, X(b + 1) - X(a)), height: H - M.t - M.b, fill: 'var(--warn)', opacity: 0.17 })));
      tk.forEach(t => { svg.append(sv('line', { x1: M.l, x2: W - M.r, y1: Y(t), y2: Y(t), stroke: 'var(--grid)' })); const tx = sv('text', { x: M.l - 6, y: Y(t) + 4, 'text-anchor': 'end' }); tx.textContent = f(t, 0); svg.append(tx); });
      if (!rise && !nowc) ptk.forEach(t => { const tx = sv('text', { x: W - M.r + 6, y: YP(t) + 4, fill: 'var(--compare)' }); tx.textContent = Math.round(t * 100) + '%'; svg.append(tx); });
      else if (rise) [[0.25, '¼×'], [0.5, '½×'], [1, '1×'], [2, '2×'], [4, '4×']].forEach(([v, l]) => { const tx = sv('text', { x: W - M.r + 6, y: YR(v) + 4, fill: 'var(--model)' }); tx.textContent = l; svg.append(tx); });
      const stepMin = [5, 10, 15, 30, 60, 120, 180].find(s => span / s <= Math.max(3, Math.floor((W - M.l) / 70))) || 360;
      const a0 = t0ms / 60000;
      for (let a = Math.ceil((a0 + LOFF) / stepMin) * stepMin - LOFF; a <= a0 + span; a += stepMin) {
        const x = X(a - a0); svg.append(sv('line', { x1: x, x2: x, y1: H - M.b, y2: H - M.b + 4, stroke: 'var(--ink-3)' }));
        const tx = sv('text', { x, y: H - strip - 8, 'text-anchor': 'middle' }); tx.textContent = hm(new Date(a * 60000)); svg.append(tx);
      }
      svg.append(sv('line', { x1: M.l, x2: W - M.r, y1: H - M.b, y2: H - M.b, stroke: 'var(--rule)' }));
      if (!rise && !nowc) svg.append(sv('line', { x1: M.l, x2: W - M.r, y1: YP(o.thr), y2: YP(o.thr), stroke: 'var(--compare)', 'stroke-width': 1, 'stroke-dasharray': '4 3', opacity: 0.8 }));
      else if (rise) [1, 2].forEach(v => svg.append(sv('line', { x1: M.l, x2: W - M.r, y1: YR(v), y2: YR(v), stroke: 'var(--model)', 'stroke-width': 1, 'stroke-dasharray': v === 1 ? '1 3' : '4 3', opacity: 0.7 })));
      const path = (v, Yf, attrs) => { let d = '', pen = false; v.forEach((y, i) => { if (y == null) { pen = false; return; } d += (pen ? 'L' : 'M') + X(i).toFixed(1) + ' ' + Yf(y).toFixed(1); pen = true; }); svg.append(sv('path', { d, fill: 'none', 'stroke-linejoin': 'round', 'stroke-linecap': 'round', ...attrs })); };
      const band = (lo, hi, Yf) => { let i = 0;               // range band, one polygon per run of forecast minutes
        while (i < L) { if (hi[i] == null) { i++; continue; } let j = i; while (j + 1 < L && hi[j + 1] != null) j++;
          let d = ''; for (let k = i; k <= j; k++) d += (k === i ? 'M' : 'L') + X(k).toFixed(1) + ' ' + Yf(hi[k]).toFixed(1);
          for (let k = j; k >= i; k--) d += 'L' + X(k).toFixed(1) + ' ' + Yf(lo[k]).toFixed(1);
          svg.append(sv('path', { d: d + 'Z', fill: 'var(--model)', opacity: 0.14, stroke: 'none' })); i = j + 1; } };
      if (nowc) {
        band(o.n10, o.n90, Y);
        path(o.ep, Y, { stroke: 'var(--glm)', 'stroke-width': 1.4 });
        path(l2, Y, { stroke: 'var(--lma)', 'stroke-width': 1.3, opacity: 0.55 });
        path(o.fa, Y, { stroke: 'var(--ink)', 'stroke-width': 1.5, 'stroke-dasharray': '3 2' });
        path(o.n50, Y, { stroke: 'var(--model)', 'stroke-width': 2 });
      } else {
        path(g2, Y, { stroke: 'var(--glm)', 'stroke-width': 1.6, 'stroke-dasharray': '1.5 3' });
        path(l2, Y, { stroke: 'var(--lma)', 'stroke-width': 2 });
      }
      if (!rise && !nowc) path(o.p, YP, { stroke: 'var(--compare)', 'stroke-width': 1.8 });
      else if (rise) {
        let i = 0;
        while (i < L) {                                   // 80% range band, one polygon per run of forecast minutes
          if (o.r50[i] == null) { i++; continue; }
          let j = i; while (j + 1 < L && o.r50[j + 1] != null) j++;
          let d = ''; for (let k = i; k <= j; k++) d += (k === i ? 'M' : 'L') + X(k).toFixed(1) + ' ' + YR(o.r90[k]).toFixed(1);
          for (let k = j; k >= i; k--) d += 'L' + X(k).toFixed(1) + ' ' + YR(o.r10[k]).toFixed(1);
          svg.append(sv('path', { d: d + 'Z', fill: 'var(--model)', opacity: 0.14, stroke: 'none' }));
          i = j + 1;
        }
        path(o.r50, YR, { stroke: 'var(--model)', 'stroke-width': 1.8 });
        path(o.ra, YR, { stroke: 'var(--ink)', 'stroke-width': 1.3, 'stroke-dasharray': '3 2', opacity: 0.75 });
      }
      const ys = H - strip + 2;
      svg.append(sv('line', { x1: M.l, x2: W - M.r, y1: ys, y2: ys, stroke: 'var(--grid)' }));
      o.al.forEach(([i, h]) => svg.append(sv('path', { d: `M${X(i) - 4.5} ${ys + 4}L${X(i)} ${ys - 4}L${X(i) + 4.5} ${ys + 4}Z`, fill: h ? 'var(--compare)' : 'var(--surface)', stroke: 'var(--compare)', 'stroke-width': 1.5 })));
      const hair = sv('line', { y1: M.t, y2: H - M.b, stroke: 'var(--ink-3)', visibility: 'hidden' }); svg.append(hair);
      const hit = sv('rect', { x: M.l, y: 0, width: W - M.l - M.r, height: H, fill: 'transparent' }); svg.append(hit);
      const move = e => {
        const r = svg.getBoundingClientRect(), sx = (e.clientX - r.left) * W / r.width;
        const i = Math.max(0, Math.min(L - 1, Math.round((sx - M.l) / (W - M.l - M.r) * span)));
        hair.setAttribute('x1', X(i)); hair.setAttribute('x2', X(i)); hair.setAttribute('visibility', 'visible');
        const d = new Date(t0ms + i * 60000);
        const lines = [`${hm(d)} local (${hmU(d)} UTC)`, ['LMA, 2-min mean', f(l2[i], 1) + '/min'], ['Raw GLM, 2-min mean', f(g2[i], 1) + '/min'],
          ['Nowcast, next-10-min mean', o.n50[i] == null ? 'not forecast' : `${f(o.n50[i], 1)}/min (80%: ${f(o.n10[i], 1)}–${f(o.n90[i], 1)})`],
          ['Actual next-10-min mean', o.fa[i] == null ? '–' : f(o.fa[i], 1) + '/min'], ['Flash-rate estimate, last 10 min', o.ep[i] == null ? '–' : f(o.ep[i], 1) + '/min'],
          ['Forecast rise, next 10 min', o.r50[i] == null ? 'not forecast' : `${f(o.r50[i], 2)}× (80%: ${f(o.r10[i], 2)}–${f(o.r90[i], 2)}×)`],
          ['Actual rise', o.ra[i] == null ? '–' : f(o.ra[i], 2) + '×'],
          ['Surge probability (LightGBM)', o.p[i] == null ? 'not forecast' : pcs(o.p[i])], ['GLM-trend probability', o.q[i] == null ? '–' : pcs(o.q[i])],
          ['Alert threshold', pcs(o.thr)], ['Surge in the next 10 min', inY.has(i) ? 'yes' : (o.p[i] == null ? '–' : 'no')]];
        o.al.filter(a => Math.abs(a[0] - i) <= 1).forEach(([_, h]) => lines.push(['Alert', h ? 'hit (surge within ±5 min)' : 'false alert']));
        showTip(tip, box, X(i) * r.width / W, lines);
      };
      hit.addEventListener('pointermove', move); hit.addEventListener('pointerdown', move);
      hit.addEventListener('pointerleave', () => { tip.hidden = true; hair.setAttribute('visibility', 'hidden'); });
      box.insertBefore(svg, tip);
    });
    return box;
  }
  function relChart(rows) {          // rows: [{name, color, pts: [[mean forecast, observed, n], ...]}]
    const box = el('div', { class: 'fchart' }), tip = tipFor(box);
    const k = el('div', { class: 'keys' }); rows.forEach(r => { const sw = sv('svg', { width: 14, height: 14 }); sw.append(sv('circle', { cx: 7, cy: 7, r: 5, fill: r.color })); k.append(el('span', {}, [sw, txt(r.name)])); }); box.prepend(k);
    requestAnimationFrame(() => {
      const W = Math.min(widthOf(box), 460), H = 300, M = { l: 46, r: 16, t: 12, b: 34 };
      const mx = Math.max(0.3, ...rows.flatMap(r => r.pts.flatMap(p => [p[0], p[1]]))) * 1.05, tk = niceTicks(0, mx, 4), top = Math.max(tk[tk.length - 1], mx);
      const X = v => M.l + (W - M.l - M.r) * v / top, Y = v => H - M.b - (H - M.t - M.b) * v / top;
      const svg = sv('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Reliability: forecast probability vs observed surge frequency', style: `max-width:${W}px` });
      tk.forEach(t => { svg.append(sv('line', { x1: M.l, x2: W - M.r, y1: Y(t), y2: Y(t), stroke: 'var(--grid)' })); svg.append(sv('line', { x1: X(t), x2: X(t), y1: M.t, y2: H - M.b, stroke: 'var(--grid)' }));
        const a = sv('text', { x: M.l - 6, y: Y(t) + 4, 'text-anchor': 'end' }); a.textContent = Math.round(t * 100) + '%'; svg.append(a);
        const b = sv('text', { x: X(t), y: H - M.b + 14, 'text-anchor': 'middle' }); b.textContent = Math.round(t * 100) + '%'; svg.append(b); });
      const xl = sv('text', { x: (M.l + W - M.r) / 2, y: H - 4, 'text-anchor': 'middle' }); xl.textContent = 'Forecast probability'; svg.append(xl);
      const yl = sv('text', { x: 4, y: M.t - 2 }); yl.textContent = 'Observed'; svg.append(yl);
      svg.append(sv('line', { x1: X(0), y1: Y(0), x2: X(top), y2: Y(top), stroke: 'var(--ink-3)', 'stroke-dasharray': '3 3' }));
      rows.forEach(r => {
        let d = ''; r.pts.forEach((p, i) => d += (i ? 'L' : 'M') + X(p[0]).toFixed(1) + ' ' + Y(p[1]).toFixed(1));
        svg.append(sv('path', { d, fill: 'none', stroke: r.color, 'stroke-width': 1.8 }));
        r.pts.forEach(p => { const c = sv('circle', { cx: X(p[0]), cy: Y(p[1]), r: Math.max(3, Math.min(8, Math.sqrt(p[2]) / 12)), fill: r.color, stroke: 'var(--surface)', 'stroke-width': 1.5 });
          c.addEventListener('pointermove', e => showTip(tip, box, e.clientX - box.getBoundingClientRect().left, [r.name, ['Mean forecast', pcs(p[0])], ['Observed', pcs(p[1])], ['Object-minutes', f(p[2], 0)]]));
          c.addEventListener('pointerleave', () => tip.hidden = true); svg.append(c); });
      });
      box.insertBefore(svg, tip);
    });
    return box;
  }
  function surgeResults() {
    const D0 = SD.defs[0], M = D0.models, out = [];
    const dname = d => `${f(d.definition.ratio, d.definition.ratio % 1 ? 1 : 0)}× and ≥ ${f(d.definition.min_rate, 0)}/min`;
    const op = (m, b) => (M[m] || {})['op_' + b] || {};
    const opCols = b => [
      { label: `Wrong alerts/h (≤ ${b})`, title: 'Achieved on the held-out storms with the threshold chosen on the training storms', get: r => f(r.m['op_' + b].wrong_per_h, 2) },
      { label: 'Surges warned', get: r => pcs(r.m['op_' + b].pod) },
      { label: 'Median lead', title: 'First alert to the minute the 3-min LMA mean reaches the surge level', get: r => r.m['op_' + b].lead_median == null ? '–' : f(r.m['op_' + b].lead_median, 0) + ' min' },
      { label: '≥ 5 min ahead', get: r => pcs(r.m['op_' + b].lead_ge5) }];
    const rows = ['gbm_nopred', 'glm_trend', 'lma_past'].filter(k => M[k]).map(k => ({ k, name: SMOD[k], m: M[k] }));
    const main = section('sres', 'Forecasting lightning surges',
      `A <b>surge</b> is a sustained rise of a storm object's LMA flash rate: the mean over the next 10 min is at least ${dname(D0)} its mean over the last 10 min (6-km GLM objects; object-minutes right around a merge are left out, since a merge doubles a rate without any change in the storm). Every minute each object gets a <b>probability of a surge in the next 10 min</b>. All numbers are for storms the models never saw (5-fold storm cross-validation, 30 storm groups): the probabilities are calibrated, and the alert threshold for an operating point of ≤ 1 or ≤ 2 wrong alerts per active hour is chosen on the training storms only. An alert counts as right if a surge minute of the same object lies within ±5 min; a surge counts as warned if an alert comes no more than 5 min before its first minute and no later than its last. ${f(D0.episodes, 0)} surges in ${f(D0.active_hours, 0)} active hours (base rate ${pcs(D0.base_rate)} of object-minutes). Built ${SD.built}.`,
      table([{ label: 'Forecaster', get: r => r.name }, { label: 'AUC', get: r => f(r.m.auc, 2) }, { label: 'Avg precision', get: r => f(r.m.ap, 2) },
        { label: 'Brier skill', title: 'vs the training base rate', get: r => f(r.m.bss, 2) }, ...opCols(1)], rows, { hl: r => r.k === 'gbm_nopred' }),
      table([{ label: 'Forecaster', get: r => r.name }, ...opCols(2)], rows, { hl: r => r.k === 'gbm_nopred' }));
    out.push(main);
    if (SD.nowcast) out.push(nowcastResults());
    if (SD.rise) out.push(riseResults());
    const rel = ['gbm_nopred', 'glm_trend'].filter(k => M[k]).map((k, i) => ({ name: SMOD[k], color: i ? 'var(--glm)' : 'var(--compare)', pts: M[k].reliability.filter(p => p[2] >= 30) }));
    out.push(section('srel', 'Are the probabilities right?', 'Calibrated probabilities against how often a surge followed (bins with at least 30 object-minutes; dot size = number of object-minutes). On the dashed line a forecast of 20% is followed by a surge 20% of the time.', relChart(rel)));
    const sens = SD.defs.map(d => ({ d, name: dname(d), g: d.models.gbm_nopred, t: d.models.glm_trend, l: d.models.lma_past }));
    out.push(section('ssens', 'Does it depend on how a surge is defined?', 'The same forecasters retrained for stricter and looser surges. Operating point: ≤ 1 wrong alert per active hour, threshold from the training storms.',
      table([{ label: 'Surge', get: r => r.name }, { label: 'Surges', get: r => `${f(r.d.episodes, 0)} (${f(r.d.episodes / r.d.active_hours, 1)}/h)` },
        { label: 'AUC LightGBM', get: r => f(r.g.auc, 2) }, { label: 'AUC GLM trend', get: r => f(r.t.auc, 2) }, { label: 'AUC LMA trend', get: r => f(r.l.auc, 2) },
        { label: 'Warned LightGBM', get: r => pcs(r.g.op_1.pod) }, { label: 'Warned GLM trend', get: r => pcs(r.t.op_1.pod) },
        { label: 'Lead LightGBM', get: r => r.g.op_1.lead_median == null ? '–' : `${f(r.g.op_1.lead_median, 0)} min (${pcs(r.g.op_1.lead_ge5)} ≥ 5)` },
        { label: 'Lead GLM trend', get: r => r.t.op_1.lead_median == null ? '–' : `${f(r.t.op_1.lead_median, 0)} min (${pcs(r.t.op_1.lead_ge5)} ≥ 5)` }], sens, { hl: r => r.d === D0 })));
    if (SD.abi) {
      const A = SD.abi, ar = ['gbm_extra', 'gbm_nopred', 'glm_trend'].filter(k => A.models[k]).map(k => ({ k, name: SMOD[k], m: A.models[k] }));
      out.push(section('sabi', 'Does 1-minute satellite cloud-top cooling help?',
        `Only for the ${f(A.samples, 0)} object-minutes (${f(A.episodes, 0)} surges) under a GOES-16 1-min mesoscale sector. Added per object: coldest and 10th-percentile 10.3 µm brightness temperature in its footprint, cold area below −38 and −58 °C, overshooting-top contrast, and their 5–15 min changes. Same cross-validation as above.`,
        table([{ label: 'Forecaster', get: r => r.name }, { label: 'AUC', get: r => f(r.m.auc, 2) }, { label: 'Avg precision', get: r => f(r.m.ap, 2) }, { label: 'Brier skill', get: r => f(r.m.bss, 2) }, ...opCols(1)], ar, { hl: r => r.k === 'gbm_extra' })));
    }
    if (SD.notes) { const ul = el('ul', { class: 'pts' }); SD.notes.forEach(n => { const li = el('li'); li.append(html(n)); ul.append(li); }); out.push(section('snotes', 'What this means', '', ul)); }
    return out;
  }
  function nowcastResults() {
    const N = SD.nowcast, sc = N.scores, ks = ['est_persist', 'lma_persist', 'est_x_rise', 'nowcast'];
    const sub = [['all', 'All'], ['big', 'Big objects'], ['before a fall', 'Before a fall'], ['before a rise', 'Before a rise']];
    const rows = ks.map(k => ({ k, name: N.names[k], s: Object.fromEntries(sub.map(([s]) => [s, sc[`${s}|${k}`]])) }));
    const s = section('snow', 'Nowcasting the next 10 minutes',
      `The flash-rate model and the rise forecast joined into one product: every minute, each storm object gets a forecast of its <b>mean LMA flash rate over the next 10 min</b>, with an 80% range, from satellite data only. A LightGBM quantile model uses the object features plus the flash-rate model's estimate (taken from estimators that never saw the storm). Compared with the simplest forecast, the flash-rate estimate held constant, and with the true LMA rate held constant (not available in practice). "Before a fall / rise": the next 10 min averaged ≤ 1/1.5 or ≥ 1.5× (and ≥ 10/min) the last 10.`,
      table([{ label: 'Forecaster', get: r => r.name }, ...sub.flatMap(([k, l]) => [
        { label: `${l}: typical error`, title: 'exp(mean |log error|): ×1.5 = typically 50% off', get: r => '×' + f(r.s[k].err_factor, 2) },
        { label: k === 'all' || k === 'big' ? 'median |error|' : 'forecast ÷ actual', get: r => k === 'all' || k === 'big' ? f(r.s[k].abs_err_flmin, 1) + '/min' : f(r.s[k].ratio_median, 2) + '×' }])],
        rows, { hl: r => r.k === 'nowcast' }));
    const c = N.coverage['0.1-0.9'];
    s.append(el('p', { class: 'hint' }, `80% range contains the truth: ${pcs(c.all)} overall, ${pcs(c.big)} on big objects, ${pcs(c.rise)} before a rise.`));
    if (SD.nowcast_notes) { const ul = el('ul', { class: 'take' }); SD.nowcast_notes.forEach(n => { const li = el('li'); li.append(html(n)); ul.append(li); }); s.append(ul); }
    return s;
  }
  function riseResults() {
    const R = SD.rise, P = R.point, C = R.coverage, U = R.surges;
    const pt = ['persistence (no change)', 'GLM trend, linear', 'LMA trend, linear (ref)', 'LightGBM median'];
    const ptName = { 'persistence (no change)': 'No change (persistence)', 'GLM trend, linear': 'GLM trend (linear)', 'LMA trend, linear (ref)': 'True LMA trend (reference, not operational)', 'LightGBM median': 'LightGBM, median forecast' };
    const rows = pt.map(k => ({ k, a: P['all|' + k], b: P['big|' + k] }));
    const s = section('srise', 'How much will it rise?',
      `Instead of a yes/no surge at one threshold, a second model forecasts the <b>rise factor</b>: the object's LMA rate over the next 10 min divided by its rate over the last 10 min (1× = no change, 2× = doubles). It gives a median and a range (13 quantiles, LightGBM, same object features and the same storm cross-validation), recalibrated on the training storms so the ranges are honest. Any surge threshold can then be read from the one forecast. "Big" = objects with at least 20 GLM flashes in their 10-min window.`,
      table([{ label: 'Forecaster', get: r => ptName[r.k] }, { label: 'Typical error (all)', title: 'Mean absolute error of the log rise factor, as a factor', get: r => '×' + f(Math.exp(r.a.mae), 2) },
        { label: 'Rank corr. (all)', get: r => r.k.startsWith('persistence') ? '–' : f(r.a.spearman, 2) }, { label: 'R² (all)', get: r => f(r.a.r2, 2) },
        { label: 'Typical error (big)', get: r => '×' + f(Math.exp(r.b.mae), 2) }, { label: 'R² (big)', get: r => f(r.b.r2, 2) }], rows, { hl: r => r.k === 'LightGBM median' }));
    const cv = [['0.1-0.9', '80%'], ['0.2-0.8', '60%'], ['0.05-0.95', '90%']].map(([k, l]) => ({ l, raw: C['raw|' + k], cal: C['calibrated|' + k] }));
    s.append(el('h3', {}, 'Are the ranges honest?'), table([{ label: 'Range', get: r => r.l }, { label: 'Contains the truth, uncalibrated', get: r => pcs(r.raw.all) },
      { label: 'After calibration', get: r => pcs(r.cal.all) }, { label: 'After calibration, big objects', get: r => pcs(r.cal.big) }], cv));
    const bf = R.by_forecast.map(b => { const [lo, hi] = b.bin.replace(/[(\]]/g, '').split(', ').map(Number); return { ...b, lab: hi >= 100 ? `above ${lo}×` : `${lo}–${hi}×` }; });
    s.append(el('h3', {}, 'What actually followed each forecast'), table([{ label: 'Forecast median rise', get: r => r.lab }, { label: 'Object-minutes', get: r => f(r.n, 0) },
      { label: 'Actual rise, median', get: r => f(r.median, 2) + '×' }, { label: 'Actual, 10–90%', get: r => `${f(r.p10, 2)}–${f(r.p90, 2)}×` }, { label: 'Doubled or more', get: r => pcs(r.share_ge2) }], bf));
    const sr = ['1.5', '2', '3'].flatMap(r => [['rise model P(>= r)', 'One rise model'], ['dedicated classifier', 'Yes/no classifier for this threshold']].map(([k, l]) => ({ r, l, k, m: U[`${r}x|${k}`] })));
    s.append(el('h3', {}, 'One rise model against a yes/no classifier for each surge size'), table([{ label: 'Surge', get: r => `${r.r}× and ≥ 10/min` }, { label: 'Forecaster', get: r => r.l },
      { label: 'AUC', get: r => f(r.m.auc, 2) }, { label: 'AUC big', get: r => f(r.m.auc_big, 2) }, { label: 'Avg precision', get: r => f(r.m.ap, 2) },
      { label: 'Warned ≤ 0.5 / 1 / 2 wrong/h', title: 'Best threshold over all storms, the same rule for both', get: r => r.m.warned.map(pcs).join(' / ') }], sr, { hl: r => r.k.startsWith('rise') }));
    if (SD.rise_notes) { const ul = el('ul', { class: 'take' }); SD.rise_notes.forEach(n => { const li = el('li'); li.append(html(n)); ul.append(li); }); s.append(ul); }
    return s;
  }
  function surgeKeys() {
    const k = el('div', { class: 'keys' });
    const add = (draw, t) => { const sw = sv('svg', { width: 24, height: 14 }); draw(sw); k.append(el('span', {}, [sw, txt(t)])); };
    if (sMode !== 'nowcast') {
      add(s => s.append(sv('line', { x1: 1, y1: 7, x2: 23, y2: 7, stroke: 'var(--lma)', 'stroke-width': 2.5, 'stroke-linecap': 'round' })), 'Object LMA flash rate (2-min mean, left axis)');
      add(s => s.append(sv('line', { x1: 1, y1: 7, x2: 23, y2: 7, stroke: 'var(--glm)', 'stroke-width': 2, 'stroke-dasharray': '1.5 3' })), 'Raw GLM (left axis)');
    }
    if (sMode === 'nowcast') {
      add(s => { s.append(sv('rect', { x: 1, y: 2, width: 22, height: 10, fill: 'var(--model)', opacity: 0.2 })); s.append(sv('line', { x1: 1, y1: 7, x2: 23, y2: 7, stroke: 'var(--model)', 'stroke-width': 2 })); }, 'Nowcast: mean LMA rate over the next 10 min, with 80% range');
      add(s => s.append(sv('line', { x1: 1, y1: 7, x2: 23, y2: 7, stroke: 'var(--ink)', 'stroke-width': 1.5, 'stroke-dasharray': '3 2' })), 'What the next 10 min actually averaged (LMA)');
      add(s => s.append(sv('line', { x1: 1, y1: 7, x2: 23, y2: 7, stroke: 'var(--glm)', 'stroke-width': 1.5 })), 'Flash-rate model, last-10-min mean (no-change forecast)');
      add(s => s.append(sv('line', { x1: 1, y1: 7, x2: 23, y2: 7, stroke: 'var(--lma)', 'stroke-width': 1.5, opacity: 0.6 })), 'LMA now (2-min mean)');
    } else if (sMode === 'rise') {
      add(s => { s.append(sv('rect', { x: 1, y: 2, width: 22, height: 10, fill: 'var(--model)', opacity: 0.2 })); s.append(sv('line', { x1: 1, y1: 7, x2: 23, y2: 7, stroke: 'var(--model)', 'stroke-width': 2 })); }, 'Forecast rise over the next 10 min, with 80% range (right axis)');
      add(s => s.append(sv('line', { x1: 1, y1: 7, x2: 23, y2: 7, stroke: 'var(--ink)', 'stroke-width': 1.5, 'stroke-dasharray': '3 2' })), 'Actual rise (next 10 min ÷ last 10 min of LMA)');
      add(s => s.append(sv('line', { x1: 1, y1: 7, x2: 23, y2: 7, stroke: 'var(--model)', 'stroke-width': 1.2, 'stroke-dasharray': '4 3' })), '2× (surge level)');
    } else {
      add(s => s.append(sv('line', { x1: 1, y1: 7, x2: 23, y2: 7, stroke: 'var(--compare)', 'stroke-width': 2, 'stroke-linecap': 'round' })), 'Surge probability, LightGBM (right axis)');
      add(s => s.append(sv('line', { x1: 1, y1: 7, x2: 23, y2: 7, stroke: 'var(--compare)', 'stroke-width': 1.2, 'stroke-dasharray': '4 3' })), 'Alert threshold (≤ 1 wrong alert/h)');
    }
    add(s => s.append(sv('rect', { x: 2, y: 1, width: 20, height: 12, rx: 2, fill: 'var(--warn)', opacity: 0.3 })), 'A surge follows within 10 min (truth)');
    add(s => { s.append(sv('path', { d: 'M3 12L8 3L13 12Z', fill: 'var(--compare)', stroke: 'var(--compare)', 'stroke-width': 1.5 })); s.append(sv('path', { d: 'M13 12L18 3L23 12Z', fill: 'var(--surface)', stroke: 'var(--compare)', 'stroke-width': 1.5 })); }, 'Alert: filled = right, hollow = wrong');
    return k;
  }
  function renderSurges() {
    const root = $('#sur'); root.innerHTML = '';
    surgeResults().forEach(s => root.append(s));
    const ctl = el('div', { class: 'jctl' });
    const cb = el('input', { type: 'checkbox', id: 'sonly' }); cb.checked = sOnly;
    cb.addEventListener('change', () => { sOnly = cb.checked; renderSurges(); });
    ctl.append(el('label', { class: 'check', for: 'sonly' }, [cb, txt(' Only objects with a surge (untick to add objects with only wrong alerts)')]));
    const ms = el('select', { id: 'smode' });
    [['nowcast', 'Nowcast of the next 10 min (flashes/min)'], ['rise', 'Rise forecast (how much)'], ['prob', 'Surge probability (yes/no at 2×)']].forEach(([v, t]) => { const op = el('option', { value: v }, t); if (v === sMode) op.selected = true; ms.append(op); });
    ms.addEventListener('change', () => { sMode = ms.value; renderSurges(); setTimeout(() => { const a = document.getElementById('f-sstorms'); if (a) a.scrollIntoView(); }, 50); });
    ctl.append(el('div', { class: 'ctl' }, [el('label', { for: 'smode' }, 'Show'), ms]));
    root.append(section('sstorms', 'Every storm', 'Each panel is one 6-km GLM object while it was tracked, with its out-of-fold forecasts (rise forecast or surge probability, chosen below). The forecast at a minute is about the 10 min that follow it. Times are Córdoba local time.', surgeKeys(), ctl));
    SD.days.forEach(Dd => {
      const objs = Dd.objs.filter(o => !sOnly || o.y.length);
      if (!objs.length) return;
      const t0 = new Date(Dd.t0).getTime(), end = Math.max(...Dd.objs.map(o => o.o + o.l.length));
      const s = el('section', { class: 'f' });
      s.append(el('h2', {}, `${dl(new Date(t0))} · ${hm(new Date(t0))}–${hm(new Date(t0 + end * 60000))} local`));
      const st = el('div', { class: 'stats' });
      const chip = (l, v) => { const c = el('span', { class: 'chip' }); c.append(txt(l + ' '), el('b', {}, v)); st.append(c); };
      chip('Surges', f(Dd.episodes, 0)); chip('Alerts', f(Dd.alerts, 0)); chip('Right', f(Dd.hits, 0)); chip('Objects shown', f(objs.length, 0));
      const g = el('div', { class: 'jgrid' });
      objs.forEach(o => {
        const box = el('div', { class: 'jcell' }), h = el('div', { class: 'jh' }), ct0 = t0 + o.o * 60000;
        h.append(el('span', {}, [txt('Object '), el('b', {}, String(o.id))]), el('span', {}, `${hm(new Date(ct0))}–${hm(new Date(ct0 + (o.l.length - 1) * 60000))}`),
          el('span', {}, `${f(o.dist, 0)} km out`), el('span', {}, [el('b', {}, String(o.y.length)), txt(` surge${o.y.length === 1 ? '' : 's'}`)]),
          el('span', {}, [el('b', {}, String(o.al.length)), txt(` alert${o.al.length === 1 ? '' : 's'}`), ...(o.al.length ? [txt(' ('), el('b', {}, String(o.al.filter(a => a[1]).length)), txt(' right)')] : [])]));
        box.append(h, surgeChart(o, ct0, { height: 140, label: `Object ${o.id} LMA rate and surge probability` }));
        g.append(box);
      });
      s.append(st, g); root.append(s);
    });
  }

