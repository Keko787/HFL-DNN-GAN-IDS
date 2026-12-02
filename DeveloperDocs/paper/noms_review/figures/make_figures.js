#!/usr/bin/env node
// Draw the NOMS paper's two overview figures as vector PDFs.
//
//   fig_ferry_concept.pdf   the setting: no network path, a drone carries updates,
//                           and the band trades reach for speed (column width)
//   fig_ferry_overview.pdf  how Ferry works: route planner and feasibility check,
//                           collection pass, the drone's decision at each stop,
//                           server merge, delivery pass (full text width)
//
// They redraw the author's two draft figures with the paper's terms (drone, data
// source, band, flight, stop, collection and delivery passes, T_lim). Each figure is
// written as SVG and printed to PDF by Chromium, so text stays vector.
//
// Usage: node make_figures.js [preview-dir]   (preview-dir gets PNG previews)
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const OUT = __dirname;
const PREVIEW = process.argv[2] || null;

const C = {
  ink: '#1f2a37', body: '#4a5361', blue: '#2660a3', orange: '#a9541f',
  orangeArrow: '#c2662d', panel: '#f3f5f7', zone: '#e7eff8', zoneInner: '#d9e6f5',
  check: '#e4ebf6', rule: '#c5ccd3', path: '#9aa3ab',
};
const SANS = "'Liberation Sans', Arial, Helvetica, sans-serif";
const SERIF = "'Liberation Serif', 'Times New Roman', Times, serif";

// ---- text: runs are [text, style]; style n (plain), b (bold), i (math italic),
// ---- s (math italic subscript), r (upright subscript)
function rich(x, y, runs, o = {}) {
  const size = o.size || 27;
  const shift = 0.3 * size;
  let low = false;
  const spans = runs.map(([t, st]) => {
    const attrs = [];
    const sub = st === 's' || st === 'r';
    if (sub && !low) { attrs.push(`dy="${shift.toFixed(1)}"`); low = true; }
    if (!sub && low) { attrs.push(`dy="${(-shift).toFixed(1)}"`); low = false; }
    if (st === 'i' || st === 's') attrs.push(`font-family="${SERIF}" font-style="italic"`);
    if (sub) attrs.push(`font-size="${(0.72 * size).toFixed(1)}"`);
    if (st === 'i') attrs.push(`font-size="${(1.08 * size).toFixed(1)}"`);
    if (st === 'b') attrs.push('font-weight="bold"');
    const txt = t.replace(/&/g, '&amp;').replace(/</g, '&lt;');
    return `<tspan ${attrs.join(' ')}>${txt}</tspan>`;
  }).join('');
  const anchor = o.anchor || 'middle';
  const weight = o.bold ? ' font-weight="bold"' : '';
  const rot = o.rotate ? ` transform="rotate(${o.rotate} ${x} ${y})"` : '';
  return `<text x="${x}" y="${y}" font-family="${SANS}" font-size="${size}" fill="${o.fill || C.body}" text-anchor="${anchor}"${weight}${rot}>${spans}</text>`;
}
const txt = (x, y, s, o = {}) => rich(x, y, [[s, 'n']], o);

const line = (pts, o = {}) =>
  `<polyline points="${pts.map(p => p.join(',')).join(' ')}" fill="none" stroke="${o.stroke || C.ink}" stroke-width="${o.w || 3}"` +
  (o.dash ? ` stroke-dasharray="${o.dash}"` : '') + (o.cap ? ` stroke-linecap="${o.cap}"` : '') +
  (o.end ? ` marker-end="url(#${o.end})"` : '') + (o.start ? ` marker-start="url(#${o.start})"` : '') + '/>';

const box = (x, y, w, h, o = {}) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${o.rx ?? 10}" fill="${o.fill || '#ffffff'}" stroke="${o.stroke || C.ink}" stroke-width="${o.w ?? 3}"/>`;

const badge = (x, y, n, fill) =>
  `<circle cx="${x}" cy="${y}" r="18" fill="${fill}"/>` + txt(x, y + 8.5, String(n), { size: 24, bold: true, fill: '#ffffff' });

function arrowheads(size) {
  const m = (id, fill) =>
    `<marker id="${id}" viewBox="0 0 10 10" refX="8.6" refY="5" markerUnits="userSpaceOnUse" markerWidth="${size}" markerHeight="${size}" orient="auto-start-reverse">` +
    `<path d="M0,0.6 L10,5 L0,9.4 Z" fill="${fill}"/></marker>`;
  return m('ah-ink', C.ink) + m('ah-blue', C.blue) + m('ah-orange', C.orangeArrow) + m('ah-body', C.body);
}

// ---- icons, drawn as symbols
const ICONS = `
<symbol id="drone" viewBox="0 0 100 70">
  <ellipse cx="31" cy="7" rx="12" ry="1.8" fill="#c9ced3"/><ellipse cx="69" cy="7" rx="12" ry="1.8" fill="#c9ced3"/>
  <rect x="29" y="7" width="4" height="7" rx="1" fill="#6b7580"/><rect x="67" y="7" width="4" height="7" rx="1" fill="#6b7580"/>
  <line x1="6" y1="17" x2="94" y2="17" stroke="#a7afb7" stroke-width="3" stroke-linecap="round"/>
  <ellipse cx="14" cy="11" rx="15" ry="2.2" fill="#c9ced3"/><ellipse cx="86" cy="11" rx="15" ry="2.2" fill="#c9ced3"/>
  <rect x="11.5" y="11" width="5" height="8" rx="1.2" fill="#5d6873"/><rect x="83.5" y="11" width="5" height="8" rx="1.2" fill="#5d6873"/>
  <path d="M30,30 Q34,15 50,15 Q66,15 70,30 Z" fill="#ffffff" stroke="#c3c9cf" stroke-width="1.6"/>
  <rect x="27" y="25" width="46" height="9" rx="4.5" fill="#ffffff" stroke="#c3c9cf" stroke-width="1.6"/>
  <circle cx="30" cy="29.5" r="2.3" fill="#e8574b"/><circle cx="70" cy="29.5" r="2.3" fill="#e8574b"/>
  <path d="M38,34 Q33,46 31,62 M62,34 Q67,46 69,62" fill="none" stroke="#c3c9cf" stroke-width="2.6" stroke-linecap="round"/>
  <path d="M26,62 L36,62 M64,62 L74,62" stroke="#c3c9cf" stroke-width="2.6" stroke-linecap="round"/>
  <rect x="46" y="34" width="8" height="7" fill="#4b5560"/>
  <rect x="40" y="41" width="20" height="13" rx="2.5" fill="#8c96a0"/>
  <circle cx="51" cy="47.5" r="4.6" fill="#36404a"/><circle cx="51" cy="47.5" r="1.9" fill="#a3abb3"/>
</symbol>
<symbol id="source" viewBox="0 0 70 56">
  <g fill="none" stroke="#b9c0c6" stroke-width="1.6" stroke-linecap="round">
    <path d="M29,4 A9,9 0 0 0 29,18"/><path d="M41,4 A9,9 0 0 1 41,18"/>
    <path d="M25,1 A13,13 0 0 0 25,21"/><path d="M45,1 A13,13 0 0 1 45,21"/>
  </g>
  <line x1="35" y1="5" x2="35" y2="27" stroke="#7d8790" stroke-width="2.8" stroke-linecap="round"/>
  <rect x="31" y="25" width="8" height="5" rx="1" fill="#36404a"/>
  <rect x="4" y="30" width="62" height="20" rx="3.5" fill="#e3e9e7" stroke="#b5bfbb" stroke-width="1.2"/>
  <rect x="9" y="34.5" width="52" height="11" rx="2" fill="#2f3a45"/>
  <circle cx="14.5" cy="40" r="1.8" fill="#f2c94c"/><circle cx="20" cy="40" r="1.8" fill="#eb5757"/><circle cx="25.5" cy="40" r="1.8" fill="#27ae60"/>
  <rect x="48" y="38.5" width="3.4" height="3.4" fill="#6b7682"/><rect x="54" y="38.5" width="3.4" height="3.4" fill="#6b7682"/>
  <rect x="10" y="50" width="7" height="3" rx="1" fill="#36404a"/><rect x="53" y="50" width="7" height="3" rx="1" fill="#36404a"/>
</symbol>
<symbol id="server" viewBox="0 0 80 74">
  <rect x="2" y="2" width="76" height="30" rx="7" fill="#2f3a45"/><rect x="2" y="37" width="76" height="30" rx="7" fill="#2f3a45"/>
  <g fill="#5d6975">
    <rect x="11" y="11" width="15" height="3.4" rx="1.2"/><rect x="11" y="19" width="15" height="3.4" rx="1.2"/>
    <rect x="31" y="11" width="9" height="3.4" rx="1.2"/><rect x="31" y="19" width="9" height="3.4" rx="1.2"/>
    <rect x="11" y="46" width="15" height="3.4" rx="1.2"/><rect x="11" y="54" width="15" height="3.4" rx="1.2"/>
    <rect x="31" y="46" width="9" height="3.4" rx="1.2"/><rect x="31" y="54" width="9" height="3.4" rx="1.2"/>
  </g>
  <g fill="#7b8691"><circle cx="49" cy="14" r="1.3"/><circle cx="54" cy="14" r="1.3"/><circle cx="49" cy="20" r="1.3"/><circle cx="54" cy="20" r="1.3"/>
    <circle cx="49" cy="49" r="1.3"/><circle cx="54" cy="49" r="1.3"/><circle cx="49" cy="55" r="1.3"/><circle cx="54" cy="55" r="1.3"/></g>
  <circle cx="68" cy="17" r="3.4" fill="#3ddc84"/><circle cx="68" cy="52" r="3.4" fill="#3ddc84"/>
  <rect x="9" y="67" width="9" height="5" rx="1" fill="#2f3a45"/><rect x="62" y="67" width="9" height="5" rx="1" fill="#2f3a45"/>
</symbol>`;

const use = (id, x, y, w, h, extra = '') => `<use href="#${id}" x="${x}" y="${y}" width="${w}" height="${h}"${extra}/>`;

function svgDoc(vb, widthIn, body, ahSize) {
  const [, , w, h] = vb;
  const heightIn = widthIn * h / w;
  return {
    heightIn,
    svg: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="${vb.join(' ')}" width="${widthIn}in" height="${heightIn.toFixed(4)}in">` +
      `<defs>${arrowheads(ahSize)}${ICONS}</defs>${body}</svg>`,
  };
}

// ---------------------------------------------------------------- concept figure
// Kept flat and small: one row, every label at 20 units (6.8 pt at column width).
function concept() {
  const b = [];
  const F = 20;
  // the field: narrow-band reach (dashed) and wide-band reach (solid) around the data sources
  b.push(`<circle cx="470" cy="100" r="98" fill="${C.zone}" stroke="${C.blue}" stroke-width="2.4" stroke-dasharray="8,6"/>`);
  b.push(`<circle cx="468" cy="104" r="46" fill="${C.zoneInner}" stroke="${C.blue}" stroke-width="2.4"/>`);
  b.push(use('source', 431, 76, 36, 29), use('source', 467, 76, 36, 29), use('source', 449, 110, 36, 29));
  b.push(txt(470, 171, 'Data sources', { size: F }));
  b.push(use('drone', 500, 64, 56, 39));
  b.push(txt(582, 74, 'Wide band', { size: F, bold: true, fill: C.ink, anchor: 'start' }));
  b.push(txt(582, 96, 'get close, fast', { size: F, anchor: 'start' }));
  // server, the drone link, and the missing network path
  b.push(use('server', 6, 50, 50, 46));
  b.push(txt(31, 118, 'Server', { size: F }));
  b.push(line([[64, 62], [343, 62]], { stroke: C.blue, w: 3, start: 'ah-blue', end: 'ah-blue' }));
  b.push(txt(200, 24, 'Drone carries', { size: F, bold: true, fill: C.blue }));
  b.push(txt(200, 46, 'updates and model', { size: F, bold: true, fill: C.blue }));
  b.push(use('drone', 347, 40, 66, 46));
  b.push(txt(338, 92, 'Narrow band', { size: F, bold: true, fill: C.ink, anchor: 'end' }));
  b.push(txt(338, 114, 'reach far, slow', { size: F, anchor: 'end' }));
  b.push(line([[31, 128], [31, 164], [395, 164]], { stroke: C.path, w: 2.2, dash: '7,6' }));
  b.push(line([[191, 155], [209, 173]], { stroke: C.body, w: 2.6, cap: 'round' }), line([[209, 155], [191, 173]], { stroke: C.body, w: 2.6, cap: 'round' }));
  b.push(txt(200, 194, 'no network path', { size: F }));
  return svgDoc([0, 2, 736, 198], 3.5, b.join('\n'), 14);
}

// ---------------------------------------------------------------- overview figure
// Compact layout (29 Nov): the same parts as the author's draft, packed into less
// height so the full-width figure costs less of the page; labels stay at 7-8.5 pt.
function overview() {
  const b = [];
  const T = (x, y, s, o = {}) => b.push(txt(x, y, s, o));
  const R = (x, y, runs, o = {}) => b.push(rich(x, y, runs, o));
  const title = (x, y, s, fill = C.ink) => T(x, y, s, { size: 28, bold: true, fill });
  const body = (x, y, runs, o = {}) => R(x, y, runs, { size: 26, ...o });
  const head = (x, y, runs, fill) => R(x, y, runs, { size: 31, bold: true, fill, anchor: 'start' });
  const rule = (x1, x2, y, stroke, w = 3) => b.push(line([[x1, y], [x2, y]], { stroke, w }));
  const dotted = { stroke: C.body, w: 2.5, dash: '3,6' };
  const loop = { stroke: C.body, w: 2.5, dash: '4,6', end: 'ah-body' };

  // the two passes' panels first, so arrows into them are drawn on top
  b.push(`<rect x="635" y="88" width="790" height="304" rx="16" fill="${C.panel}"/>`);
  b.push(`<rect x="790" y="490" width="635" height="112" rx="16" fill="${C.panel}"/>`);

  // left column: the server
  head(220, 60, [['Server', 'n']], C.ink); rule(220, 578, 76, C.rule, 2);
  b.push(`<path d="M220,98 A179,12 0 0 1 578,98 L578,170 A179,12 0 0 1 220,170 Z" fill="#ffffff" stroke="${C.ink}" stroke-width="3"/>`);
  b.push(`<ellipse cx="399" cy="98" rx="179" ry="12" fill="#ffffff" stroke="${C.ink}" stroke-width="3"/>`);
  title(399, 136, 'Data-source state');
  body(399, 164, [['D', 'i'], ['j', 's'], [', ', 'n'], ['w', 'i'], ['j', 's'], [', misses', 'n']]);
  b.push(line([[399, 183], [399, 207]], { end: 'ah-ink' }));
  b.push(box(220, 210, 358, 76, { stroke: C.blue, w: 3.5 })); b.push(badge(222, 213, 1, C.ink));
  title(399, 241, 'Route planner');
  body(399, 272, [['one band ', 'n'], ['b', 'i'], [', stops ', 'n'], ['π', 'i']]);
  b.push(line([[290, 287], [290, 311]], dotted));
  T(306, 305, 'before takeoff', { size: 24, anchor: 'start' });
  b.push(box(220, 312, 358, 106, { fill: C.check, stroke: C.blue, rx: 12 }));
  title(399, 343, 'One feasibility check');
  body(399, 373, [['deadlines met; return +', 'n']]);
  body(399, 403, [['upload within ', 'n'], ['T', 'i'], ['lim', 'r']]);
  b.push(box(220, 444, 358, 76)); b.push(badge(222, 447, 3, C.ink));
  title(399, 475, 'Server merge');
  body(399, 506, [['staleness ', 'n'], ['s', 'i'], ['(', 'n'], ['V', 'i'], [' − ', 'n'], ['v', 'i'], ['m', 's'], [')', 'n']]);
  b.push(line([[140, 490], [216, 490]], { end: 'ah-ink' }));
  T(100, 530, 'other', { size: 26, anchor: 'start' }); T(100, 558, 'drones', { size: 26, anchor: 'start' });
  b.push(line([[257, 521], [257, 538]], { end: 'ah-ink' }));
  b.push(use('server', 214, 541, 64, 58));
  T(296, 566, 'Global model', { size: 30, bold: true, fill: C.ink, anchor: 'start' });
  body(296, 595, [['version ', 'n'], ['V', 'i']], { anchor: 'start' });
  b.push(line([[506, 570], [802, 570]], { end: 'ah-ink' }));
  b.push(line([[220, 466], [180, 466], [180, 140], [216, 140]], loop));
  T(152, 303, 'next flight', { size: 26, rotate: -90 });

  // middle, top: the collection pass
  b.push(badge(654, 51, 2, C.blue));
  head(690, 60, [['Collection pass: gather updates', 'n']], C.blue); rule(635, 1425, 76, C.blue);
  T(652, 120, 'Plan: 1.4 MHz', { size: 28, bold: true, fill: C.ink, anchor: 'start' });
  T(652, 150, 'far reach, slow', { size: 26, anchor: 'start' });
  T(1412, 120, 'Switch: 20 MHz', { size: 28, bold: true, fill: C.ink, anchor: 'end' });
  T(1412, 150, 'in reach, fast', { size: 26, anchor: 'end' });
  b.push(`<circle cx="1000" cy="205" r="100" fill="${C.zone}" stroke="${C.blue}" stroke-width="3" stroke-dasharray="10,8"/>`);
  b.push(use('source', 970, 112, 56, 45), use('source', 902, 160, 56, 45), use('source', 1040, 144, 56, 45));
  b.push(use('drone', 957, 196, 86, 60));
  b.push(`<circle cx="1310" cy="262" r="68" fill="${C.zone}" stroke="${C.blue}" stroke-width="3" stroke-dasharray="10,8"/>`);
  b.push(use('source', 1300, 218, 56, 45));
  b.push(use('drone', 1240, 256, 76, 53));
  b.push(box(660, 280, 108, 48, { rx: 8 }));
  T(714, 313, 'Dock', { size: 28, bold: true, fill: C.ink });
  b.push(line([[578, 250], [612, 250], [612, 304], [656, 304]], { end: 'ah-ink' }));
  R(586, 238, [['b', 'i'], [', ', 'n'], ['π', 'i']], { size: 26, anchor: 'start' });
  b.push(line([[764, 282], [952, 240]], { stroke: C.blue, w: 4, end: 'ah-blue' }));
  b.push(line([[1050, 196], [1238, 258]], { stroke: C.blue, w: 4, end: 'ah-blue' }));
  b.push(line([[1268, 318], [771, 318]], { stroke: C.blue, w: 4, end: 'ah-blue' }));
  R(782, 356, [['drone aggregates ', 'n'], ['Δ', 'n'], ['m', 's']], { size: 26, anchor: 'start', fill: C.blue });
  T(1335, 356, 'missed: priority', { size: 26, anchor: 'end' });
  T(1335, 384, 'rises next flight', { size: 26, anchor: 'end' });
  b.push(`<g opacity="0.45">${use('source', 1348, 336, 56, 45)}</g>`);
  b.push(line([[714, 328], [714, 482], [582, 482]], { end: 'ah-ink' }));
  T(726, 420, 'land, upload', { size: 26, anchor: 'start' });

  // right column, top: the drone's decision at each stop
  head(1480, 60, [['Drone, at each stop', 'n']], C.blue); rule(1480, 1838, 76, C.blue);
  const step = (y, t1, runs) => {
    b.push(box(1480, y, 358, 76, { stroke: C.blue, w: 3.5 }));
    title(1659, y + 31, t1);
    body(1659, y + 62, runs);
  };
  step(90, 'Pick band', [['fastest in reach (SNR)', 'n']]);
  b.push(line([[1659, 166], [1659, 187]], { end: 'ah-ink' }));
  step(190, 'Exchange models', [['collect update Δ', 'n'], ['θ', 'i'], ['j', 's']]);
  b.push(line([[1659, 266], [1659, 287]], { end: 'ah-ink' }));
  step(290, 'Re-plan rest', [['reorder or drop stops', 'n']]);
  b.push(`<rect x="1500" y="378" width="318" height="36" rx="18" fill="${C.check}" stroke="${C.blue}" stroke-width="2.5"/>`);
  T(1659, 404, 'same feasibility check', { size: 24, fill: C.blue });
  b.push(line([[1840, 328], [1872, 328], [1872, 128], [1844, 128]], loop));
  T(1884, 222, 'next', { size: 26, anchor: 'start' }); T(1884, 252, 'stop', { size: 26, anchor: 'start' });
  b.push(line([[1377, 240], [1478, 240]], dotted));

  // bottom: the delivery pass and the data sources
  b.push(badge(808, 453, 4, C.orange));
  head(842, 463, [['Delivery pass: return model ', 'n'], ['V', 'i']], C.orange); rule(790, 1425, 478, C.orange);
  body(806, 520, [['nearest first, on band ', 'n'], ['b', 'i']], { anchor: 'start' });
  T(1412, 520, 'incl. missed', { size: 26, anchor: 'end' });
  b.push(box(806, 548, 100, 44, { rx: 8 }));
  T(856, 578, 'Dock', { size: 26, bold: true, fill: C.ink });
  b.push(use('drone', 916, 540, 64, 45));
  const dash = { stroke: C.orangeArrow, w: 3.5, dash: '12,8', end: 'ah-orange' };
  b.push(line([[986, 572], [1036, 572]], dash), line([[1226, 572], [1342, 572]], dash));
  for (const x of [1042, 1102, 1162, 1350]) b.push(use('source', x, 548, 56, 45));
  b.push(line([[1410, 572], [1478, 572]], dotted));
  head(1480, 463, [['Data sources', 'n']], C.orange); rule(1480, 1838, 478, C.orange);
  b.push(box(1480, 520, 358, 80));
  title(1659, 552, 'Train offline');
  body(1659, 584, [['on ', 'n'], ['V', 'i'], [' until the next visit', 'n']]);

  return svgDoc([86, 28, 1874, 582], 516 / 72, b.join('\n'), 20);
}

async function main() {
  const browser = await chromium.launch();
  const page = await browser.newPage();
  for (const [name, fig] of [['fig_ferry_concept', concept()], ['fig_ferry_overview', overview()]]) {
    fs.writeFileSync(path.join(OUT, `${name}.svg`), fig.svg + '\n');
    const w = fig.svg.match(/width="([\d.]+)in"/)[1];
    await page.setContent(`<!doctype html><html><head><style>@page{size:${w}in ${fig.heightIn.toFixed(4)}in;margin:0}` +
      `html,body{margin:0;padding:0;background:#fff}svg{display:block}</style></head><body>${fig.svg}</body></html>`);
    await page.pdf({ path: path.join(OUT, `${name}.pdf`), width: `${w}in`, height: `${fig.heightIn.toFixed(4)}in`,
      printBackground: true, pageRanges: '1' });
    if (PREVIEW) {
      await page.setViewportSize({ width: Math.ceil(w * 96), height: Math.ceil(fig.heightIn * 96) });
      await page.screenshot({ path: path.join(PREVIEW, `${name}.png`), scale: 'device', fullPage: true });
    }
    console.log(`${name}: ${(w * 72).toFixed(0)} x ${(fig.heightIn * 72).toFixed(0)} pt`);
  }
  await browser.close();
}
main().catch(e => { console.error(e); process.exit(1); });
