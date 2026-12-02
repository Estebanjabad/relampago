  // ---------- Houston transfer test (sites.json from models/houston/build_sites_view.py)
  let XD = null, xSite = 'houston';
  const XOFF = { houston: -300, relampago: -180 };                       // local time: Houston CDT (UTC-5), Córdoba UTC-3
  const XNAME = { houston: 'Houston', relampago: 'RELAMPAGO' };
  const xOther = s => s === 'houston' ? 'relampago' : 'houston';
  const XSER = s => [
    ['lma', 'True LMA (strict rule)', 'var(--lma)', 2.4, null],
    ['within', `Model trained on ${XNAME[s]}`, 'var(--model)', 2, null],
    ['pooled', 'Model trained on both sites', 'var(--compare)', 1.8, null],
    ['transfer', `Model trained on ${XNAME[xOther(s)]} only`, 'var(--radar)', 1.8, '6 4'],
    ['glm', 'Raw GLM', 'var(--glm)', 1.6, '1.5 3.5']];
  const XARM = { within: 'Same site only', pooled: 'Both sites', pooled_site: 'Both sites + site input', transfer: 'Other site only',
                 glm_k_within: 'GLM × ratio, same site', glm_k_transfer: 'GLM × ratio, other site' };
  const xlt = (d, s) => new Date(d.getTime() + XOFF[s] * 60000);
  const xhm = (d, s) => hmU(xlt(d, s));
  const xdl = (d, s) => { const x = xlt(d, s); return `${x.getUTCDate()} ${MONS[x.getUTCMonth()]} ${x.getUTCFullYear()}`; };
  function xKeys(s) {
    const k = el('div', { class: 'keys' });
    XSER(s).forEach(([, name, color, , dash]) => { const sw = sv('svg', { width: 22, height: 8 }); sw.append(sv('line', { x1: 1, y1: 4, x2: 21, y2: 4, stroke: color, 'stroke-width': 2.5, 'stroke-linecap': 'round', ...(dash ? { 'stroke-dasharray': dash } : {}) })); k.append(el('span', {}, [sw, txt(name)])); });
    return k;
  }
  function siteChart(ev, s) {
    const box = el('div', { class: 'fchart' });
    const tip = tipFor(box), S = XSER(s), n = ev.s.lma.length, t0 = new Date(ev.t0).getTime(), step = ev.step;
    requestAnimationFrame(() => {
      const W = widthOf(box), H = Math.round(Math.min(280, Math.max(200, W * 0.26))), M = { l: 46, r: 14, t: 12, b: 28 };
      const span = Math.max(1, (n - 1) * step);
      const vmax = Math.max(5, ...S.flatMap(([k]) => ev.s[k].filter(v => v != null)));
      const tk = niceTicks(0, vmax * 1.05, 4), top = Math.max(tk[tk.length - 1], vmax * 1.05);
      const X = i => M.l + (W - M.l - M.r) * i * step / span, Y = v => H - M.b - (H - M.t - M.b) * v / top;
      const svg = sv('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `True and estimated LMA flash rate, ${XNAME[s]}, ${xdl(new Date(t0), s)}` });
      tk.forEach(t => { svg.append(sv('line', { x1: M.l, x2: W - M.r, y1: Y(t), y2: Y(t), stroke: 'var(--grid)' })); const tx = sv('text', { x: M.l - 6, y: Y(t) + 4, 'text-anchor': 'end' }); tx.textContent = f(t, 0); svg.append(tx); });
      const yl = sv('text', { x: 4, y: M.t + 8 }); yl.textContent = '/min'; svg.append(yl);
      ev.s.lma.forEach((v, i) => { if (v == null) svg.append(sv('rect', { x: X(i) - (X(1) - X(0)) / 2, y: M.t, width: Math.max(1, X(1) - X(0)), height: H - M.t - M.b, fill: 'var(--drop)', opacity: 0.25 })); });
      const tz = sv('text', { x: W - M.r, y: M.t + 8, 'text-anchor': 'end', class: 'tz' }); tz.textContent = `local time (UTC−${-XOFF[s] / 60})`; svg.append(tz);
      const stepMin = [30, 60, 120, 180, 360].find(m => span / m <= Math.max(4, Math.floor((W - M.l) / 80))) || 720;
      const a0 = t0 / 60000;
      for (let a = Math.ceil((a0 + XOFF[s]) / stepMin) * stepMin - XOFF[s]; a <= a0 + span; a += stepMin) {
        const x = M.l + (W - M.l - M.r) * (a - a0) / span;
        svg.append(sv('line', { x1: x, x2: x, y1: H - M.b, y2: H - M.b + 4, stroke: 'var(--ink-3)' }));
        const tx = sv('text', { x, y: H - 9, 'text-anchor': 'middle' }); tx.textContent = xhm(new Date(a * 60000), s); svg.append(tx);
      }
      svg.append(sv('line', { x1: M.l, x2: W - M.r, y1: H - M.b, y2: H - M.b, stroke: 'var(--rule)' }));
      [...S].reverse().forEach(([k, , color, w, dash]) => {
        let d = '', pen = false; ev.s[k].forEach((v, i) => { if (v == null) { pen = false; return; } d += (pen ? 'L' : 'M') + X(i).toFixed(1) + ' ' + Y(Math.min(v, top)).toFixed(1); pen = true; });
        svg.append(sv('path', { d, fill: 'none', stroke: color, 'stroke-width': w, 'stroke-linejoin': 'round', 'stroke-linecap': 'round', ...(dash ? { 'stroke-dasharray': dash } : {}) }));
      });
      const hair = sv('line', { y1: M.t, y2: H - M.b, stroke: 'var(--ink-3)', visibility: 'hidden' }); svg.append(hair);
      const dots = S.map(([, , color]) => { const c = sv('circle', { r: 3.5, fill: color, stroke: 'var(--surface)', 'stroke-width': 1.5, visibility: 'hidden' }); svg.append(c); return c; });
      const hit = sv('rect', { x: M.l, y: 0, width: W - M.l - M.r, height: H, fill: 'transparent' }); svg.append(hit);
      const move = e => {
        const r = svg.getBoundingClientRect(), sx = (e.clientX - r.left) * W / r.width;
        const i = Math.max(0, Math.min(n - 1, Math.round((sx - M.l) / (W - M.l - M.r) * span / step)));
        hair.setAttribute('x1', X(i)); hair.setAttribute('x2', X(i)); hair.setAttribute('visibility', 'visible');
        S.forEach(([k], j) => { const v = ev.s[k][i]; dots[j].setAttribute('visibility', v == null ? 'hidden' : 'visible'); if (v != null) { dots[j].setAttribute('cx', X(i)); dots[j].setAttribute('cy', Y(Math.min(v, top))); } });
        const d = new Date(t0 + i * step * 60000);
        showTip(tip, box, X(i) * r.width / W, [`${xhm(d, s)} local (${hmU(d)} UTC) · 5-min mean`, ...S.map(([k, name]) => [name, ev.s[k][i] == null ? 'not covered' : f(ev.s[k][i], 0) + '/min']),
          ['Same-site model ÷ GLM', ev.s.glm[i] >= 1 && ev.s.within[i] != null ? '×' + f(ev.s.within[i] / ev.s.glm[i], 1) : '–']]);
      };
      hit.addEventListener('pointermove', move); hit.addEventListener('pointerdown', move);
      hit.addEventListener('pointerleave', () => { tip.hidden = true; hair.setAttribute('visibility', 'hidden'); dots.forEach(c => c.setAttribute('visibility', 'hidden')); });
      box.insertBefore(svg, tip);
    });
    return box;
  }
  function renderSites() {
    const root = $('#hou'), D = XD; root.innerHTML = '';
    const ci = c => c ? `${sgn(c.d)} [${sgn(c.ci[0])}, ${sgn(c.ci[1])}]` : '';
    const ci3 = c => c ? `${sgn(c[0])} [${sgn(c[1])}, ${sgn(c[2])}]` : '';
    const intro = el('p', { class: 'take' });
    intro.append(html(`Can storms from another LMA network help? The <b>Houston LMA</b> (June–September 2022) is seen by the same GOES-16 GLM and ABI as RELAMPAGO. Both sites were rebuilt with the same pipeline and the same flash rule: <b>at least 10 sources with χ² ≤ 1</b>, the rule the Houston files use. That keeps about 60% of the thesis's RELAMPAGO flashes, so every number and line on this page is on that <b>strict</b> count, not the thesis count. Houston: ${f(D.sites.houston.storm_groups, 0)} storm groups, ${f(D.sites.houston.lma, 0)} LMA flashes. RELAMPAGO: ${f(D.sites.relampago.storm_groups, 0)} storm groups, ${f(D.sites.relampago.lma, 0)} flashes. GLM sees fewer of Houston's flashes (LMA per GLM flash ${f(D.sites.houston.lma_per_glm, 2)} vs ${f(D.sites.relampago.lma_per_glm, 2)}). All estimates are out-of-fold (5-fold storm-group cross-validation). Built ${D.built}.`));
    root.append(intro);
    const rr = ['within', 'pooled', 'pooled_site', 'transfer', 'glm_k_within', 'glm_k_transfer'];
    root.append(section('xrate', 'Flash-rate model', 'Log error on active 10-min periods (≥ 10 LMA flashes/min); lower is better. The ranges are 95% storm-bootstrap intervals of the difference from the same-site model. <b>The model transfers</b>: trained only on the other continent, it still beats the site\'s own GLM × ratio. <b>Pooling the sites doesn\'t help</b>, even with a site input: each site\'s LMA level relative to GLM is its own.',
      table([{ label: 'Training', get: r => XARM[r] },
             { label: 'Houston', get: r => f(D.rate.houston[r].logRMSE_10min_active) }, { label: 'vs same site', get: r => ci(D.rate_diff['houston|' + r]) },
             { label: 'RELAMPAGO', get: r => f(D.rate.relampago[r].logRMSE_10min_active) }, { label: 'vs same site', get: r => ci(D.rate_diff['relampago|' + r]) }],
            rr, { hl: r => r === 'within' })));
    const sr = ['within', 'pooled', 'pooled_site', 'transfer'];
    root.append(section('xsurge', 'Surge, rise and nowcast models', `Same definitions as the Surges tab, on the strict count: Houston ${D.surge_sites.houston.episodes} surges, RELAMPAGO ${D.surge_sites.relampago.episodes}. Surge AUC (higher is better), rise-factor R² (higher is better) and nowcast typical error (× factor, lower is better). <b>The surge warning signs are universal</b>: a model trained only on Houston ranks RELAMPAGO's surges as well as RELAMPAGO's own (AUC ${f(D.surge.relampago.transfer.auc)} vs ${f(D.surge.relampago.within.auc)}). <b>Pooling helps Houston</b> (the smaller set) but <b>not RELAMPAGO</b>: its changes are within the noise.`,
      table([{ label: 'Training', get: r => XARM[r] },
             { label: 'Houston AUC', get: r => f(D.surge.houston[r].auc) }, { label: 'rise R²', get: r => f(D.surge.houston[r].rise_r2) }, { label: 'nowcast', get: r => '×' + f(D.surge.houston[r].nowcast_err) },
             { label: 'RELAMPAGO AUC', get: r => f(D.surge.relampago[r].auc) }, { label: 'rise R²', get: r => f(D.surge.relampago[r].rise_r2) }, { label: 'nowcast', get: r => '×' + f(D.surge.relampago[r].nowcast_err) }],
            sr, { hl: r => r === 'within' }),
      table([{ label: 'Change vs same site', get: r => XARM[r] },
             { label: 'Houston AUC', get: r => ci3((D.surge_diff['houston|' + r] || {}).auc) }, { label: 'Houston rise R²', get: r => ci3((D.surge_diff['houston|' + r] || {}).rise_r2) },
             { label: 'RELAMPAGO AUC', get: r => ci3((D.surge_diff['relampago|' + r] || {}).auc) }, { label: 'RELAMPAGO rise R²', get: r => ci3((D.surge_diff['relampago|' + r] || {}).rise_r2) }],
            ['pooled', 'pooled_site', 'transfer'])));
    const ctl = el('div', { class: 'jctl' }), sel = el('select', { id: 'xsite' });
    [['houston', 'Houston storms (2022)'], ['relampago', 'RELAMPAGO storms (2018–19)']].forEach(([v, t]) => { const op = el('option', { value: v }, t); if (v === xSite) op.selected = true; sel.append(op); });
    sel.addEventListener('change', () => { xSite = sel.value; renderSites(); setTimeout(() => { const a = document.getElementById('f-xstorms'); if (a) a.scrollIntoView(); }, 50); });
    ctl.append(el('div', { class: 'ctl' }, [el('label', { for: 'xsite' }, 'Site'), sel]));
    const s = xSite;
    root.append(section('xstorms', 'Every storm', `Each panel is one storm episode with at least 3,000 strict-rule LMA flashes, as 5-min means. Every estimate is out-of-fold: the storm was never in its model's training. Times are ${XNAME[s]} local time. Shaded = minutes without data. The dotted grey line is raw GLM, as in the Storms tab, so the gap to it shows how much each model corrects. The chips give each estimate's total relative to the true LMA and its log error on this storm's active 10-min periods; GLM × ratio (GLM scaled by the site's average LMA/GLM) is the baseline score.`, xKeys(s), ctl));
    D.storms[s].forEach(ev => {
      const t0 = new Date(ev.t0), t1 = new Date(t0.getTime() + (ev.s.lma.length - 1) * ev.step * 60000);
      const sec = el('section', { class: 'f' });
      sec.append(el('h2', {}, `${xdl(t0, s)} · ${xhm(t0, s)}–${xdl(t1, s) !== xdl(t0, s) ? xdl(t1, s) + ' ' : ''}${xhm(t1, s)} local`));
      const st = el('div', { class: 'stats' });
      const chip = (l, v) => { const c = el('span', { class: 'chip' }); c.append(txt(l + ' '), el('b', {}, v)); st.append(c); };
      chip('LMA flashes', f(ev.tot.lma, 0)); chip('GLM flashes', f(ev.tot.glm, 0)); chip('Peak', f(ev.peak, 0) + '/min');
      [['within', 'Same site'], ['pooled', 'Both sites'], ['transfer', 'Other site'], ['glm_k_within', 'GLM × ratio']].forEach(([k, l]) => chip(`${l}: total ×${f(ev.tot[k] / ev.tot.lma, 2)}, error`, ev.err[k] == null ? '–' : f(ev.err[k], 2)));
      sec.append(st, siteChart(ev, s));
      root.append(sec);
    });
  }

