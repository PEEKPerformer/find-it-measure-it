'use strict';
/* Submission video for problem 1.22, drawn frame by frame on one canvas.

   Every frame is a pure function of time, so the same code plays live in a browser
   (video.html) and exports exact frames (video.html?export=1, driven by build.py).
   Hand-drawn strokes are jittered polylines from a seeded generator; real footage is a
   frame sequence recorded from the running demo (outputs/video/clips/). */

const W = 1920, H = 1080, FPS = 30;
const C = { paper: '#fbf8f1', ink: '#23252b', blue: '#257de0', orange: '#f47230', aqua: '#00a884',
  gray: '#878a92', light: '#cfd1d6', red: '#d64545' };
const FONT = '"Bradley Hand", "Chalkboard SE", "Noteworthy", cursive';
const CAM = { x: 1712, y: 866, r: 158 };          // webcam circle (the presenter goes here)
const VP = { x: 70, y: 170, w: 1380, h: 776 };    // where demo footage is shown

let DATA = null, TIMING = null, SCRIPT = null;
let BOIL = 0;
const q = new URLSearchParams(location.search);
const canvas = document.getElementById('c');
const ctx = canvas.getContext('2d');

// ---------------------------------------------------------------- math and randomness
function rng(seed) {
  let a = seed >>> 0;
  return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
const ease = (x) => { x = clamp(x); return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2; };
const E = (u, a, b) => ease((u - a) / (b - a));           // eased progress of a cue from a to b
const L = (u, a, b) => clamp((u - a) / (b - a));          // linear progress
const lerp = (a, b, t) => a + (b - a) * t;
function pw(u, pairs) {                                   // piecewise-linear map
  if (u <= pairs[0][0]) return pairs[0][1];
  for (let i = 1; i < pairs.length; i++) {
    if (u <= pairs[i][0]) { const [u0, v0] = pairs[i - 1], [u1, v1] = pairs[i]; return lerp(v0, v1, (u - u0) / (u1 - u0 || 1)); }
  }
  return pairs[pairs.length - 1][1];
}

// ---------------------------------------------------------------- hand-drawn primitives
function resample(pts, step = 7) {
  const out = [pts[0]];
  for (let i = 1; i < pts.length; i++) {
    const [x0, y0] = pts[i - 1], [x1, y1] = pts[i];
    const n = Math.max(1, Math.round(Math.hypot(x1 - x0, y1 - y0) / step));
    for (let k = 1; k <= n; k++) out.push([x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n]);
  }
  return out;
}
function wobble(pts, seed, amp) {
  const r = rng(seed), P = resample(pts), n = P.length;
  const f1 = 0.004 + r() * 0.004, f2 = 0.018 + r() * 0.02, p1 = r() * 6.28, p2 = r() * 6.28, p3 = r() * 6.28;
  let s = 0; const out = [];
  for (let i = 0; i < n; i++) {
    const a = P[Math.max(0, i - 1)], b = P[Math.min(n - 1, i + 1)];
    let dx = b[0] - a[0], dy = b[1] - a[1]; const len = Math.hypot(dx, dy) || 1; dx /= len; dy /= len;
    if (i > 0) s += Math.hypot(P[i][0] - P[i - 1][0], P[i][1] - P[i - 1][1]);
    const d = amp * (0.75 * Math.sin(s * f1 * 6.28 + p1) + 0.3 * Math.sin(s * f2 * 6.28 + p2)) + (r() - 0.5) * amp * 0.2;
    const e = amp * 0.6 * Math.sin(s * f1 * 4.1 + p3);
    out.push([P[i][0] - dy * d + dx * e, P[i][1] + dx * d + dy * e]);
  }
  return out;
}
function strokePts(P, p) {
  if (p <= 0) return;
  const n = Math.max(2, Math.ceil(P.length * Math.min(1, p)));
  ctx.beginPath(); ctx.moveTo(P[0][0], P[0][1]);
  for (let i = 1; i < n; i++) ctx.lineTo(P[i][0], P[i][1]);
  ctx.stroke();
}
// sk: a sketched stroke through pts. Two passes; only the lighter one "boils" from frame to frame.
function sk(pts, o = {}) {
  const { seed = 1, p = 1, w = 4, color = C.ink, amp = 2.2, double = true, alpha = 1 } = o;
  if (p <= 0) return;
  ctx.save(); ctx.lineCap = 'round'; ctx.lineJoin = 'round'; ctx.strokeStyle = color; ctx.globalAlpha = alpha;
  ctx.lineWidth = w; strokePts(wobble(pts, seed * 7919 + 1, amp), p);
  if (double) { ctx.globalAlpha = alpha * 0.5; ctx.lineWidth = w * 0.65; strokePts(wobble(pts, seed * 104729 + 13 + BOIL * 977, amp * 1.25), p); }
  ctx.restore();
}
const rectPts = (x, y, w, h) => [[x - 3, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y - 4]];
function arcPts(cx, cy, rx, ry, a0, a1, n = 40) {
  const out = [];
  for (let i = 0; i <= n; i++) { const a = a0 + (a1 - a0) * i / n; out.push([cx + rx * Math.cos(a), cy + ry * Math.sin(a)]); }
  return out;
}
const ringPts = (cx, cy, rx, ry = rx, a0 = -2.2) => arcPts(cx, cy, rx, ry, a0, a0 + 6.6, 64);
function hatch(x, y, w, h, o = {}) {
  const { seed = 1, color = C.light, gap = 12, p = 1, lw = 2.5, clipW = w, alpha = 1 } = o;
  if (p <= 0 || clipW <= 0) return;
  ctx.save(); ctx.beginPath(); ctx.rect(x, y, clipW, h); ctx.clip();
  ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.lineCap = 'round'; ctx.globalAlpha = alpha;
  const r = rng(seed * 31 + 5), n = Math.ceil((w + h) / gap), m = Math.ceil(n * Math.min(1, p));
  for (let i = 0; i < m; i++) {
    const s = i * gap + (r() - 0.5) * gap * 0.5;
    const a = [x + s + (r() - 0.5) * 3, y - 2], b = [x + s - h + (r() - 0.5) * 3, y + h + 2];
    ctx.beginPath(); ctx.moveTo(a[0], a[1]);
    ctx.quadraticCurveTo((a[0] + b[0]) / 2 + (r() - 0.5) * 5, (a[1] + b[1]) / 2 + (r() - 0.5) * 5, b[0], b[1]); ctx.stroke();
  }
  ctx.restore();
}
function txt(s, x, y, o = {}) {
  const { size = 44, color = C.ink, p = 1, align = 'left', alpha = 1 } = o;
  if (p <= 0) return 0;
  ctx.save(); ctx.font = `bold ${size}px ${FONT}`; ctx.fillStyle = color; ctx.globalAlpha = alpha; ctx.textBaseline = 'alphabetic';
  const full = ctx.measureText(s).width;
  const x0 = align === 'center' ? x - full / 2 : align === 'right' ? x - full : x;
  ctx.fillText(s.slice(0, Math.ceil(s.length * Math.min(1, p))), x0, y);
  ctx.restore(); return full;
}
function arrow(pts, o = {}) {
  sk(pts, o);
  const p = o.p === undefined ? 1 : o.p;
  if (p < 0.95) return;
  const [x1, y1] = pts[pts.length - 1], [x0, y0] = pts[pts.length - 2];
  const a = Math.atan2(y1 - y0, x1 - x0), hl = o.head || 26;
  for (const da of [2.6, -2.6]) sk([[x1, y1], [x1 + hl * Math.cos(a + da), y1 + hl * Math.sin(a + da)]], { ...o, p: 1, seed: (o.seed || 1) + 3 + da, amp: 1 });
}
function bar(x, y, len, h, color, g, seed, o = {}) {
  if (g <= 0) return;
  const Lg = Math.max(6, len * ease(g));
  hatch(x, y, Math.max(len, 6), h, { seed, color, gap: o.gap || 6.5, lw: o.lw || 3.4, clipW: Lg, alpha: o.alpha || 0.9 });
  sk(rectPts(x, y, Lg, h), { seed: seed + 1, color: o.edge || color, w: 3, amp: 1.3 });
}
function cross(x, y, s, p, seed) {
  sk([[x - s, y - s], [x + s, y + s]], { seed, p: L(p, 0, 0.5), color: C.red, w: 7, amp: 1.5 });
  sk([[x + s, y - s], [x - s, y + s]], { seed: seed + 1, p: L(p, 0.5, 1), color: C.red, w: 7, amp: 1.5 });
}
function stopwatch(cx, cy, r, color, p, angle) {
  sk(ringPts(cx, cy, r), { seed: cx + cy, p, color, w: 5 });
  sk([[cx, cy - r - 2], [cx, cy - r - 16]], { seed: cx + 2, p: L(p, 0.6, 0.8), color, w: 6, double: false });
  sk([[cx - 12, cy - r - 18], [cx + 12, cy - r - 18]], { seed: cx + 3, p: L(p, 0.7, 0.9), color, w: 6, double: false });
  if (p > 0.9) sk([[cx, cy], [cx + (r - 14) * Math.sin(angle), cy - (r - 14) * Math.cos(angle)]], { seed: cx + 4, color, w: 5, amp: 0.8, double: false });
}
let paperTex = null;
function paper() {
  if (!paperTex) {
    paperTex = document.createElement('canvas'); paperTex.width = W; paperTex.height = H;
    const g = paperTex.getContext('2d'); g.fillStyle = C.paper; g.fillRect(0, 0, W, H);
    const r = rng(42);
    for (let i = 0; i < 2600; i++) { g.fillStyle = `rgba(90,70,40,${0.02 + r() * 0.035})`; g.fillRect(r() * W, r() * H, 1 + r() * 2.2, 1 + r() * 2.2); }
    const v = g.createRadialGradient(W / 2, H / 2, H * 0.45, W / 2, H / 2, H * 1.05);
    v.addColorStop(0, 'rgba(0,0,0,0)'); v.addColorStop(1, 'rgba(80,60,30,0.10)'); g.fillStyle = v; g.fillRect(0, 0, W, H);
  }
  ctx.drawImage(paperTex, 0, 0);
}
function camRing() {
  sk(ringPts(CAM.x, CAM.y, CAM.r + 7), { seed: 901, color: C.blue, w: 6, amp: 2.5 });
  if (!TIMING.webcam) txt('you, on webcam', CAM.x, CAM.y + 10, { size: 30, color: C.light, align: 'center' });
}

// ---------------------------------------------------------------- real footage
const frames = new Map();
function frameUrl(clip, tf) {
  const n = DATA.clips[clip].frames;
  return `/clips/${DATA.clips[clip].dir}/${String(clamp(Math.round(tf * FPS) + 1, 1, n)).padStart(4, '0')}.jpg`;
}
function loadFrame(url) {
  if (frames.has(url)) return frames.get(url).ready;
  const img = new Image(); const rec = { img, ok: false };
  rec.ready = new Promise((res) => { img.onload = () => { rec.ok = true; res(); }; img.onerror = () => res(); });
  img.src = url; frames.set(url, rec);
  if (frames.size > 90) frames.delete(frames.keys().next().value);
  return rec.ready;
}
const stills = new Map();                                 // still images, kept for the whole session
function still(url) {
  let r = stills.get(url);
  if (!r) {
    const img = new Image(); r = { img, ok: false };
    r.ready = new Promise((res) => { img.onload = () => { r.ok = true; res(); }; img.onerror = () => res(); });
    img.src = url; stills.set(url, r);
  }
  return r;
}
let lastFrame = null;
function footage(clip, tf, crop) {
  const rec = frames.get(frameUrl(clip, tf));
  const img = rec && rec.ok ? rec.img : lastFrame;
  ctx.save(); ctx.fillStyle = '#fff'; ctx.fillRect(VP.x, VP.y, VP.w, VP.h);
  if (img) { ctx.imageSmoothingQuality = 'high'; ctx.drawImage(img, crop.x, crop.y, crop.w, crop.h, VP.x, VP.y, VP.w, VP.h); lastFrame = img; }
  ctx.restore();
  sk(rectPts(VP.x - 4, VP.y - 4, VP.w + 8, VP.h + 8), { seed: 77, w: 5, amp: 2.4 });
}
const toVP = (fx, fy, crop) => [VP.x + (fx - crop.x) / crop.w * VP.w, VP.y + (fy - crop.y) / crop.h * VP.h];
const CROP_TOP = { x: 0, y: 0, w: 1440, h: 810 }, CROP_MAIN = { x: 0, y: 196, w: 1440, h: 810 };
const CROP_TYPE = { x: 0, y: 30, w: 1000, h: 562.5 }, CROP_REVEAL = { x: 390, y: 300, w: 1000, h: 562.5 };   // zoomed in, so the demo's own text is readable
const mixCrop = (a, b, t) => ({ x: lerp(a.x, b.x, t), y: lerp(a.y, b.y, t), w: lerp(a.w, b.w, t), h: lerp(a.h, b.h, t) });

// ---------------------------------------------------------------- scenes
const DEMO_MAP = [[0, 1.2], [0.22, 2.3], [0.31, 5.3], [0.33, 6.0], [0.40, 7.6], [0.63, 9.9], [0.66, 10.3], [0.75, 12.5],
  [0.82, 15.0], [0.84, 15.2], [0.90, 16.4], [1, 19.3]];
const HEIGHT_MAP = [[0, 1.2], [0.10, 2.0], [0.16, 2.6], [0.32, 4.9], [0.36, 5.4], [0.42, 6.0], [0.52, 8.6], [0.56, 8.9], [0.62, 9.5], [1, 11.8]];
const INTRO_MAP = [[0, 0], [1, 1]];   // identity: the timing file's warp table pins the intro cues to the spoken words

const SCENES = {
  intro: {
    draw(u0, d, T) {
      const u = pw(u0, INTRO_MAP);
      txt('Find It, Measure It', 120, 160, { size: 104 });   // on screen from the first frame
      sk([[120, 188], [935, 181]], { seed: 11, p: E(u, 0.05, 0.1), color: C.orange, w: 7 });
      txt('problem 1.22  ·  an SEM and an AFM in one instrument', 124, 248, { size: 40, color: C.gray, p: L(u, 0.07, 0.16) });
      // the sample
      hatch(250, 832, 800, 78, { seed: 22, p: E(u, 0.12, 0.22), color: C.light, gap: 15 });
      sk(rectPts(250, 832, 800, 78), { seed: 21, p: E(u, 0.08, 0.16) });
      sk(arcPts(372, 832, 16, 15, Math.PI, 2 * Math.PI, 14), { seed: 23, p: E(u, 0.14, 0.18), w: 4 });
      sk(arcPts(842, 832, 22, 19, Math.PI, 2 * Math.PI, 14), { seed: 24, p: E(u, 0.15, 0.19), w: 4 });
      sk(arcPts(940, 832, 10, 10, Math.PI, 2 * Math.PI, 10), { seed: 25, p: E(u, 0.16, 0.2), w: 4 });
      txt('sample', 268, 956, { size: 34, color: C.gray, p: L(u, 0.16, 0.2) });
      // SEM column and beam
      const pS = E(u, 0.12, 0.22);
      sk([[550, 300], [750, 300], [705, 560], [595, 560], [550, 296]], { seed: 31, p: pS, w: 5 });
      sk([[575, 400], [725, 400]], { seed: 32, p: E(u, 0.18, 0.22), w: 3, color: C.gray });
      sk([[588, 480], [712, 480]], { seed: 33, p: E(u, 0.19, 0.23), w: 3, color: C.gray });
      txt('SEM', 650, 368, { size: 54, align: 'center', p: L(u, 0.18, 0.22) });
      sk([[632, 562], [649, 822]], { seed: 34, p: E(u, 0.2, 0.26), color: C.blue, w: 4 });
      sk([[668, 562], [651, 822]], { seed: 35, p: E(u, 0.2, 0.26), color: C.blue, w: 4 });
      // AFM holder, cantilever and tip
      const pA = E(u, 0.22, 0.32);
      sk(rectPts(930, 762, 190, 66), { seed: 41, p: pA, w: 5 });
      txt('AFM', 1025, 810, { size: 46, align: 'center', p: L(u, 0.26, 0.3) });
      sk([[930, 800], [700, 808], [664, 810], [653, 827], [684, 812]], { seed: 42, p: E(u, 0.26, 0.34), w: 5, color: C.orange });
      // the shared spot
      const pX = E(u, 0.3, 0.36);
      for (let k = 0; k < 4; k++) { const a = k * Math.PI / 4; sk([[651 - 17 * Math.cos(a), 834 - 17 * Math.sin(a)], [651 + 17 * Math.cos(a), 834 + 17 * Math.sin(a)]], { seed: 50 + k, p: pX, color: C.red, w: 4, amp: 0.6, double: false }); }
      txt('same spot', 430, 760, { size: 40, color: C.red, p: L(u, 0.3, 0.36) });
      arrow([[560, 772], [600, 790], [628, 816]], { seed: 55, p: E(u, 0.32, 0.38), color: C.red, w: 4, head: 18 });
      // how long each one takes
      stopwatch(390, 440, 52, C.blue, E(u, 0.36, 0.44), T * 5);
      txt('~ 1 min', 390, 566, { size: 62, color: C.blue, align: 'center', p: L(u, 0.4, 0.46) });
      txt('one image', 390, 610, { size: 34, color: C.gray, align: 'center', p: L(u, 0.44, 0.5) });
      stopwatch(1050, 520, 52, C.orange, E(u, 0.52, 0.6), T * 0.6);
      txt('14–31 min', 1050, 646, { size: 62, color: C.orange, align: 'center', p: L(u, 0.56, 0.62) });
      txt('one AFM scan', 1050, 690, { size: 34, color: C.gray, align: 'center', p: L(u, 0.6, 0.66) });
      // what the software does, and the headline result
      txt('Read the fast images.', 1240, 360, { size: 62, color: C.ink, p: L(u, 0.72, 0.78) });
      txt('Send the AFM only', 1240, 438, { size: 62, color: C.ink, p: L(u, 0.77, 0.83) });
      txt('where it is needed.', 1240, 516, { size: 62, color: C.ink, p: L(u, 0.81, 0.87) });
      txt('under half the AFM time', 1240, 616, { size: 54, color: C.blue, p: L(u, 0.88, 0.94) });
      txt('of one full scan, on 3 of 4 fields', 1240, 676, { size: 40, color: C.blue, p: L(u, 0.92, 0.97) });
      sk([[1240, 700], [1640, 693]], { seed: 61, p: E(u, 0.95, 0.99), color: C.blue, w: 6 });
    },
  },

  demo: {
    clip: (u) => ['a', pw(u, DEMO_MAP)],
    draw(u, d, T) {
      txt('The real thing: a typed request becomes an AFM plan', 70, 112, { size: 58, p: L(u, 0, 0.1) });
      const crop = mixCrop(mixCrop(mixCrop(CROP_TOP, CROP_TYPE, E(u, 0.15, 0.22)), CROP_MAIN, E(u, 0.31, 0.38)), CROP_REVEAL, E(u, 0.86, 0.92));
      const k = 1440 / crop.w;
      footage('a', pw(u, DEMO_MAP), crop);
      const steps = [
        [0.22, ['1  type a request'], C.ink],
        [0.47, ['2  it ranks features', '    and proposes scans'], C.ink],
        [0.64, ['3  hide the AFM data,', '    plan without it'], C.orange],
        [0.83, ['4  compare with what', '    the AFM measured'], C.blue],
      ];
      let y = 236;
      steps.forEach(([t0, lines, color], i) => {
        const on = u >= t0, cur = on && (i === steps.length - 1 || u < steps[i + 1][0]);
        lines.forEach((ln, k) => txt(ln, 1486, y + k * 46, { size: 39, color: cur ? color : C.gray, p: L(u, t0 + k * 0.02, t0 + 0.05 + k * 0.02) }));
        y += lines.length * 46 + 34;
      });
      // registration: the dashed AFM outline in the footage is where the scan really is
      if (u > 0.32 && u < 0.62) {
        txt('registered first:', 1486, 500, { size: 36, color: C.red, p: L(u, 0.32, 0.36) });
        txt('this AFM scan sat 12 µm', 1486, 544, { size: 36, color: C.red, p: L(u, 0.37, 0.41) });
        txt('off its stage coordinates', 1486, 588, { size: 36, color: C.red, p: L(u, 0.39, 0.44) });
        const [x, y2] = toVP(683, 338, crop);
        sk(ringPts(x - 22, y2 - 14, 112, 30), { seed: 75, p: E(u, 0.33, 0.38), color: C.red, w: 5 });
      }
      // pointers into the footage
      if (u > 0.22 && u < 0.31) { const [x, y2] = toVP(960, 88, crop); arrow([[1500, 262], [1465, 275], [x + 8, y2 + 6]], { seed: 71, p: E(u, 0.22, 0.27), color: C.red, w: 5, head: 20 }); }
      if (u > 0.65 && u < 0.82) { const [x, y2] = toVP(1132, 261, crop); sk(ringPts(x, y2, 132, 30), { seed: 72, p: E(u, 0.65, 0.71), color: C.orange, w: 5 }); }
      if (u > 0.90) { const [x, y2] = toVP(1066, 624, crop); sk(ringPts(x, y2, 256 * k, 90 * k), { seed: 73, p: E(u, 0.90, 0.95), color: C.blue, w: 6 });
        arrow([[1560, 640], [1480, 668], [x + 262 * k, y2 + 30 * k]], { seed: 74, p: E(u, 0.93, 0.98), color: C.blue, w: 5, head: 22 }); }
    },
  },

  minutes: {
    draw(u, d, T) {
      const M = DATA.minutes, X0 = 370, S = 24, BH = 27, GAP = 7;
      txt('AFM minutes to find 3 real targets', 120, 112, { size: 62, p: L(u, 0, 0.08) });
      txt('(AFM data hidden while planning; shorter is better)', 124, 160, { size: 32, color: C.gray, p: L(u, 0.05, 0.12) });
      const kinds = [['ours', 'my plan', C.blue, 0.15, 0.24], ['scan', 'one big AFM scan', C.aqua, 0.28, 0.34],
        ['random', 'random order', C.gray, 0.37, 0.43], ['se', 'plain SE image only', C.ink, 0.57, 0.61]];
      // legend
      let lx = 372;
      kinds.forEach(([k, label, color, a], i) => {
        const pl = i === 3 ? L(u, 0.54, 0.58) : L(u, a - 0.03, a + 0.01);
        if (pl <= 0) { lx += 268; return; }
        bar(lx, 196, 44, 24, color, pl, 500 + i, { gap: 6 });
        txt(label, lx + 56, 219, { size: 32, color, p: pl });
        lx += [220, 330, 262, 260][i];
      });
      // axis
      sk([[X0, 232], [X0, 962]], { seed: 81, p: E(u, 0.04, 0.1), w: 4 });
      sk([[X0 - 2, 962], [X0 + 45 * S, 962]], { seed: 82, p: E(u, 0.06, 0.13), w: 4 });
      [0, 10, 20, 30, 40].forEach((m, i) => {
        const x = X0 + m * S; sk([[x, 956], [x, 972]], { seed: 83 + i, p: L(u, 0.1, 0.13), w: 3, double: false });
        txt(String(m), x, 1008, { size: 32, align: 'center', color: C.gray, p: L(u, 0.1, 0.13) });
      });
      txt('minutes', X0 + 45 * S + 14, 1008, { size: 32, color: C.gray, p: L(u, 0.1, 0.14) });
      const rowsY = [262, 436, 610, 806];
      M.forEach((f, r) => {
        const y0 = rowsY[r], wire = r === 3;
        const shift = wire ? 0.72 : 0;                       // the wire row comes last
        const pLab = wire ? L(u, 0.83, 0.87) : L(u, 0.08, 0.14);
        txt(f.name, X0 - 22, y0 + 64, { size: 46, align: 'right', p: pLab });
        if (f.note) txt(f.note, X0 - 22, y0 + 100, { size: 28, align: 'right', color: C.gray, p: pLab });
        const order = [['ours', C.blue], ['se', C.ink], ['scan', C.aqua], ['random', C.gray]];
        order.forEach(([k, color], j) => {
          let a, b;
          if (wire) { a = 0.84 + j * 0.012; b = a + 0.05; }
          else if (k === 'ours') { a = 0.15 + r * 0.03; b = a + 0.07; }
          else if (k === 'scan') { a = 0.28 + r * 0.02; b = a + 0.06; }
          else if (k === 'random') { a = 0.37 + r * 0.015; b = a + 0.05; }
          else { a = r === 0 ? 0.57 : 0.72 + (r - 1) * 0.02; b = a + 0.06; }
          const g = L(u, a, b), y = y0 + j * (BH + GAP), len = f[k] * S;
          bar(X0 + 3, y, len, BH, color, g, 600 + r * 10 + j, { gap: k === 'se' ? 9 : 6.5, lw: k === 'se' ? 2.6 : 3.4 });
          if (g > 0.85) txt(f[k].toFixed(1), X0 + len + 14, y + 23, { size: 30, color, p: L(g, 0.85, 1) });
        });
      });
      // what the picture says, one sample at a time
      const n1 = L(u, 0.58, 0.63);
      txt('brass: the plain SE', 1486, 292, { size: 38, p: n1 }); txt('image does as well', 1486, 336, { size: 38, p: L(u, 0.60, 0.65) });
      if (u > 0.60) sk(ringPts(X0 + 7 * S + 26, rowsY[0] + 31, 108, 40), { seed: 91, p: E(u, 0.60, 0.66), color: C.red, w: 4 });
      txt('polymer film: needs', 1486, 520, { size: 38, color: C.blue, p: L(u, 0.73, 0.77) });
      txt('the backscatter', 1486, 564, { size: 38, color: C.blue, p: L(u, 0.75, 0.79) });
      txt('detector (BSD)', 1486, 608, { size: 38, color: C.blue, p: L(u, 0.77, 0.81) });
      // while one sample is being talked about, the other rows fade back
      const focus = [[0.57, 0.72, [0]], [0.72, 0.83, [1, 2]], [0.83, 1.05, [3]]];
      rowsY.forEach((y0, r) => {
        let dim = 0;
        for (const [a, b, rows] of focus) if (!rows.includes(r)) dim = Math.max(dim, Math.min(E(u, a, a + 0.03), 1 - E(u, b, b + 0.03)));
        if (dim > 0) { ctx.save(); ctx.globalAlpha = 0.72 * dim; ctx.drawImage(paperTex, 20, y0 - 12, 1450, 160, 20, y0 - 12, 1450, 160); ctx.restore(); }
      });
      if (u > 0.90) {
        const xs = X0 + M[3].scan * S;
        sk(ringPts(xs - 40, rowsY[3] + 2 * (BH + GAP) + 13, 170, 30), { seed: 92, p: E(u, 0.90, 0.94), color: C.aqua, w: 5 });
        const yr = rowsY[3] + 2 * (BH + GAP);
        txt('one big scan wins', 1236, yr + 25, { size: 36, color: C.aqua, p: L(u, 0.92, 0.97) });
        arrow([[1224, yr + 14], [xs + 150, yr + 14]], { seed: 93, p: E(u, 0.93, 0.97), color: C.aqua, w: 4, head: 18 });
      }
    },
  },

  scores: {
    draw(u, d, T) {
      txt('How good are the pieces?', 120, 112, { size: 62, p: L(u, 0, 0.1) });
      txt('scored against the slow measurements  ·  no hand labels', 124, 164, { size: 36, color: C.gray, p: L(u, 0.02, 0.10) });
      // left: overlap with the slow map
      const X0 = 500, S = 480;
      txt('overlap with the slow map (0 to 1)', 150, 270, { size: 42, p: L(u, 0.10, 0.17) });
      DATA.dice.forEach((r, i) => {
        const y = 330 + i * 170, a = 0.20 + i * 0.05;
        txt(r.label, X0 - 22, y + 30, { size: 36, align: 'right', p: L(u, 0.13 + i * 0.03, 0.18 + i * 0.03) });
        txt(r.versus, X0 - 22, y + 68, { size: 28, align: 'right', color: C.gray, p: L(u, 0.15 + i * 0.03, 0.20 + i * 0.03) });
        bar(X0, y, r.ours * S, 34, C.blue, L(u, a, a + 0.08), 700 + i * 4);
        if (u > a + 0.07) txt(r.ours.toFixed(2), X0 + r.ours * S + 14, y + 28, { size: 34, color: C.blue, p: L(u, a + 0.07, a + 0.1) });
        bar(X0, y + 44, r.base * S, 34, C.gray, L(u, a + 0.05, a + 0.12), 702 + i * 4);
        if (u > a + 0.11) txt(r.base.toFixed(2), X0 + r.base * S + 14, y + 72, { size: 34, color: C.gray, p: L(u, a + 0.11, a + 0.14) });
      });
      sk([[X0 - 4, 310], [X0 - 4, 830]], { seed: 95, p: E(u, 0.11, 0.18), w: 4 });
      bar(506, 862, 44, 24, C.blue, L(u, 0.17, 0.20), 720); txt('mine', 562, 885, { size: 32, color: C.blue, p: L(u, 0.17, 0.21) });
      bar(680, 862, 44, 24, C.gray, L(u, 0.20, 0.23), 721); txt('a plain threshold', 736, 885, { size: 32, color: C.gray, p: L(u, 0.20, 0.24) });
      // right: found or missed, by size
      txt('AFM features it also', 1090, 270, { size: 42, p: L(u, 0.42, 0.47) });
      txt('finds, by their size', 1090, 316, { size: 42, p: L(u, 0.44, 0.49) });
      const base = 860, HH = 400, R = DATA.recall, order = [2, 3, 1, 0];
      sk([[1076, base], [1530, base]], { seed: 96, p: E(u, 0.44, 0.49), w: 4 });
      R.forEach((r, i) => {
        const x = 1090 + i * 113, rank = order.indexOf(i), a = rank < 2 ? 0.47 + rank * 0.04 : 0.63 + (rank - 2) * 0.03;
        const g = L(u, a, a + 0.08), h = r.frac * HH * ease(g), small = i < 2, col = small ? C.orange : C.blue;
        if (g > 0) { hatch(x, base - h, 78, h, { seed: 730 + i, color: col, gap: 6.5, lw: 3.4, alpha: 0.9 }); sk(rectPts(x, base - h, 78, h), { seed: 740 + i, color: col, w: 3, amp: 1.3 }); }
        if (g > 0.9) txt(r.frac.toFixed(2), x + 39, base - h - 14, { size: 36, align: 'center', color: col, p: 1 });
        txt(r.label, x + 39, base + 38, { size: 26, align: 'center', color: C.gray, p: L(u, 0.45, 0.5) });
        sk(ringPts(x + 39, base + 80, 5 + i * 5), { seed: 750 + i, p: L(u, 0.45, 0.5), w: 3, color: C.gray, double: false });
      });
      txt('feature size on the AFM, in µm', 1300, base + 142, { size: 28, align: 'center', color: C.gray, p: L(u, 0.46, 0.52) });
      txt('small ones:', 1082, 560, { size: 30, color: C.orange, p: L(u, 0.66, 0.69) });
      txt('mostly missed', 1082, 598, { size: 30, color: C.orange, p: L(u, 0.68, 0.72) });
      const G = DATA.height, f1 = (a) => a.map((v) => v.toFixed(1)).join(', ');
      txt('height from the four BSD quadrants, error vs AFM (nm):', 150, 968, { size: 34, p: L(u, 0.73, 0.82) });
      txt(`mine ${f1(G.ours)}`, 150, 1016, { size: 34, color: C.blue, p: L(u, 0.82, 0.88) });
      txt(`the instrument's own ${f1(G.vendor)}`, 470, 1016, { size: 34, color: C.orange, p: L(u, 0.87, 0.94) });
    },
  },

  height: {
    clip: (u) => ['b', pw(u, HEIGHT_MAP)],
    draw(u, d, T) {
      txt('Height from the four backscatter quadrants', 70, 112, { size: 58, p: L(u, 0, 0.14) });
      footage('b', pw(u, HEIGHT_MAP), CROP_MAIN);
      const who = u < 0.36 ? 0 : u < 0.56 ? 1 : 2;
      const rows = [['ours, from the', 'four BSD quadrants', C.blue, 0.10], ['the AFM', '(slow reference)', C.ink, 0.36], ["the instrument's", 'own reconstruction', C.orange, 0.56]];
      rows.forEach(([a, b, color, t0], i) => {
        const y = 236 + i * 128, cur = who === i;
        txt(a, 1500, y, { size: 39, color: cur ? color : C.gray, p: L(u, t0, t0 + 0.06) });
        txt(b, 1500, y + 44, { size: 39, color: cur ? color : C.gray, p: L(u, t0 + 0.03, t0 + 0.09) });
        if (cur) arrow([[1490, y + 6], [1466, y + 6]], { seed: 97 + i, color, w: 5, head: 16, p: 1 });
      });
      const G = DATA.height;
      txt('error vs AFM, in nm', 1486, 600, { size: 32, color: C.gray, p: L(u, 0.60, 0.68) });
      txt('ours     ' + G.ours.map((v) => v.toFixed(1)).join('   '), 1486, 642, { size: 32, color: C.blue, p: L(u, 0.66, 0.74) });
      txt('theirs   ' + G.vendor.map((v) => v.toFixed(1)).join('   '), 1486, 682, { size: 32, color: C.orange, p: L(u, 0.72, 0.82) });
    },
  },

  contrast: {
    stills: ['/build/contrast_brass.png', '/build/contrast_polymer.png'],
    draw(u, d, T) {
      txt('What is each feature?', 120, 112, { size: 62, p: L(u, 0, 0.08) });
      txt('a verdict, a probability and the channels behind it, for every feature', 124, 164, { size: 34, color: C.gray, p: L(u, 0.03, 0.12) });
      const IX = 120, IW = 1180;
      const row = (url, y, h, p, seed) => {
        if (p <= 0) return;
        const r = still(url);
        ctx.save(); ctx.globalAlpha = clamp(p); ctx.fillStyle = '#fff'; ctx.fillRect(IX, y, IW, h);
        if (r.ok) { ctx.imageSmoothingQuality = 'high'; ctx.drawImage(r.img, IX, y, IW, h); }
        ctx.restore();
        sk(rectPts(IX - 4, y - 4, IW + 8, h + 8), { seed, p: clamp(p * 1.5), w: 5, amp: 2.2 });
      };
      // brass: the same inclusion in SE, BSD sum, BSD height, AFM height and the EDS zinc fraction
      row('/build/contrast_brass.png', 206, 273, L(u, 0.08, 0.14), 141);
      txt('brass inclusion', 1340, 262, { size: 46, p: L(u, 0.10, 0.16) });
      txt('a pit, 0.4–0.5 µm deep', 1340, 330, { size: 46, color: C.blue, p: L(u, 0.17, 0.24) });
      txt('no sign of a third phase:', 1340, 398, { size: 42, color: C.orange, p: L(u, 0.26, 0.32) });
      txt('Cu and Zn drop together; no Pb, Fe or S', 1340, 448, { size: 30, color: C.gray, p: L(u, 0.32, 0.40) });
      if (u > 0.30 && u < 0.46) sk(ringPts(IX + IW * 0.9, 206 + 273 * 0.58, 104, 122), { seed: 142, p: E(u, 0.30, 0.36), color: C.orange, w: 5 });
      // polymer: one domain in the same five channels (the last one is AFM stiffness)
      row('/build/contrast_polymer.png', 510, 232, L(u, 0.42, 0.48), 143);
      txt('polymer domain', 1340, 562, { size: 46, p: L(u, 0.43, 0.49) });
      txt('BSD "composition"', 1340, 626, { size: 42, color: C.blue, p: L(u, 0.48, 0.54) });
      txt('mostly tracks height', 1340, 676, { size: 42, color: C.blue, p: L(u, 0.52, 0.58) });
      if (u > 0.50 && u < 0.62) { sk(ringPts(IX + IW * 0.3, 510 + 116, 104, 108), { seed: 144, p: E(u, 0.50, 0.55), color: C.blue, w: 5 }); sk(ringPts(IX + IW * 0.7, 510 + 116, 104, 108), { seed: 145, p: E(u, 0.53, 0.58), color: C.blue, w: 5 }); }
      // how often the fast call is right, and what happens when it cannot be made
      txt('backscatter slopes say "relief":', 120, 850, { size: 44, p: L(u, 0.62, 0.70) });
      txt('the AFM agrees 29 times in 30', 760, 850, { size: 44, color: C.blue, p: L(u, 0.72, 0.80) });
      txt('(they make that call for 1 relief feature in 4)', 764, 890, { size: 28, color: C.gray, p: L(u, 0.78, 0.84) });
      txt('channels cannot settle it:', 120, 950, { size: 44, p: L(u, 0.84, 0.90) });
      txt('it says "undetermined"', 760, 950, { size: 44, color: C.orange, p: L(u, 0.90, 0.96) });
      txt('347 of 924 features', 764, 1000, { size: 32, color: C.gray, p: L(u, 0.94, 0.99) });
    },
  },

  close: {
    draw(u, d, T) {
      txt('Type a request. Get a targeted AFM plan.', 120, 150, { size: 76, p: L(u, 0.02, 0.12) });
      txt('under half the AFM time of one full scan, on 3 of 4 fields (recorded data)', 124, 222, { size: 44, color: C.blue, p: L(u, 0.12, 0.22) });
      // the loop: every step is a tool an agent can call, and each AFM result goes back into the plan
      const nodes = [['request', 300, 360, 250], ['plan', 800, 360, 250], ['AFM scan', 800, 590, 250], ['AFM result', 280, 590, 290]];
      nodes.forEach(([label, x, y, w], i) => {
        const p0 = 0.26 + i * 0.04;
        sk(rectPts(x, y, w, 84), { seed: 160 + i, p: E(u, p0, p0 + 0.05), w: 5, color: i === 3 ? C.blue : C.ink });
        txt(label, x + w / 2, y + 56, { size: 44, align: 'center', color: i === 3 ? C.blue : C.ink, p: L(u, p0 + 0.02, p0 + 0.06) });
      });
      arrow([[562, 402], [788, 402]], { seed: 170, p: E(u, 0.29, 0.33), w: 5, head: 20 });
      arrow([[925, 456], [925, 578]], { seed: 171, p: E(u, 0.33, 0.37), w: 5, head: 20 });
      arrow([[788, 632], [582, 632]], { seed: 172, p: E(u, 0.37, 0.41), w: 5, head: 20, color: C.blue });
      arrow([[560, 580], [800, 452]], { seed: 173, p: E(u, 0.41, 0.45), w: 5, head: 20, color: C.blue });
      txt('update', 612, 498, { size: 32, color: C.blue, p: L(u, 0.42, 0.46) });
      txt('each step: a tool an agent can call', 610, 744, { size: 38, align: 'center', color: C.gray, p: L(u, 0.27, 0.36) });
      txt('Claude, with only these tools:', 1180, 370, { size: 40, p: L(u, 0.46, 0.51) });
      txt('3 targets in 10 of 10 sessions', 1180, 422, { size: 40, color: C.blue, p: L(u, 0.52, 0.58) });
      txt('on the 3 fields with backscatter', 1182, 460, { size: 28, color: C.gray, p: L(u, 0.55, 0.60) });
      txt('the slow channel', 1180, 540, { size: 40, p: L(u, 0.60, 0.64) });
      txt('grades the fast one', 1180, 588, { size: 40, p: L(u, 0.62, 0.67) });
      txt("today's limit: data", 1180, 658, { size: 42, color: C.orange, p: L(u, 0.68, 0.72) });
      txt('4 fields: hand-written rules still', 1182, 696, { size: 28, color: C.gray, p: L(u, 0.72, 0.76) });
      txt('match the language models I tried', 1182, 730, { size: 28, color: C.gray, p: L(u, 0.74, 0.78) });
      txt('next: the real instrument', 120, 826, { size: 46, p: L(u, 0.88, 0.94) });
      txt(SCRIPT.repo_url || 'link in the description', 120, 900, { size: 54, color: C.blue, p: L(u, 0.90, 0.97) });
      sk([[120, 922], [1240, 916]], { seed: 120, p: E(u, 0.95, 0.99), color: C.blue, w: 5 });
      txt('Brenden Ferland  ·  University of Connecticut  ·  built by directing Claude coding agents', 120, 990, { size: 34, color: C.gray, p: L(u, 0.80, 0.86) });
    },
  },
};

// ---------------------------------------------------------------- timeline
function shotAt(T) {
  const S = TIMING.shots;
  for (let i = S.length - 1; i >= 0; i--) if (T >= S[i].start) return S[i];
  return S[0];
}
async function renderAt(T, wait) {
  const s = shotAt(T), sc = SCENES[s.id], t = clamp(T - s.start, 0, s.dur);
  const w = TIMING.warp && TIMING.warp[s.id], u = w ? pw(t / s.dur, w) : t / s.dur;   // a take pins drawings to spoken words
  if (sc.clip) {
    const [clip, tf] = sc.clip(u); const p = loadFrame(frameUrl(clip, tf));
    if (wait) await p;
    for (let k = 1; k <= 4 && !wait; k++) loadFrame(frameUrl(clip, tf + k * 4 / FPS));
  }
  if (sc.stills) { const ps = sc.stills.map((s) => still(s).ready); if (wait) await Promise.all(ps); }
  BOIL = Math.floor(T * 6) % 3;
  ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.globalAlpha = 1;
  paper();
  sc.draw(u, s.dur, t);
  camRing();
  const fade = Math.max(1 - t / 0.25, 1 - (s.dur - t) / 0.25, 0);       // fade through paper between shots
  if (fade > 0 && !(s === TIMING.shots[0] && t < 0.25)) { ctx.save(); ctx.globalAlpha = clamp(fade); ctx.drawImage(paperTex, 0, 0); ctx.restore(); camRing(); }
}

async function exportFrames() {
  document.body.classList.add('export');
  const N = Math.ceil(TIMING.total * FPS), from = +(q.get('from') || 0), to = q.get('to') ? Math.min(N, +q.get('to')) : N, step = +(q.get('step') || 1);
  const tag = q.get('tag') || 'frame';
  window.__total = N; window.__progress = from;
  for (let i = from; i < to; i += step) {
    await renderAt(i / FPS, true);
    const blob = await new Promise((r) => canvas.toBlob(r, 'image/jpeg', 0.95));
    // a dropped or stalled upload would leave a hole in the frame sequence and hang the build, so retry it
    for (let k = 0; ; k++) {
      try {
        const r = await fetch(`/${tag}/${String(i).padStart(5, '0')}.jpg`, { method: 'POST', body: blob, signal: AbortSignal.timeout(20000) });
        if (r.ok) break;
        throw new Error(`upload refused: ${r.status}`);
      } catch (e) {
        if (k >= 5) { window.__error = String(e); throw e; }
        await new Promise((r) => setTimeout(r, 500 * (k + 1)));
      }
    }
    window.__progress = i;
  }
  window.__done = true;
}

function livePlayer() {
  const audio = document.getElementById('audio'), seek = document.getElementById('seek'), clock = document.getElementById('clock');
  const line = document.getElementById('line'), btn = document.getElementById('play');
  audio.src = '/build/' + TIMING.audio;
  let T = 0, playing = false, t0 = 0;
  const fmt = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
  function show() {
    renderAt(T, false);
    seek.value = Math.round(1000 * T / TIMING.total); clock.textContent = `${fmt(T)} / ${fmt(TIMING.total)}`;
    const s = shotAt(T), sh = SCRIPT.shots.find((x) => x.id === s.id);
    line.innerHTML = `<span class="shot">shot ${TIMING.shots.indexOf(s) + 1} of ${TIMING.shots.length} · ${s.dur.toFixed(1)} s</span>${sh.narration}`;
  }
  function tick() {
    if (!playing) return;
    T = audio.paused ? (performance.now() - t0) / 1000 : audio.currentTime;
    if (T >= TIMING.total) { T = TIMING.total; playing = false; btn.textContent = 'Play'; }
    show(); requestAnimationFrame(tick);
  }
  function toggle() {
    playing = !playing; btn.textContent = playing ? 'Pause' : 'Play';
    if (playing) { if (T >= TIMING.total - 0.05) T = 0; audio.currentTime = T; t0 = performance.now() - T * 1000; audio.play().catch(() => {}); requestAnimationFrame(tick); }
    else audio.pause();
  }
  btn.onclick = toggle;

  // ---- record a take on this page: one shot at a time, a key press between shots
  const recBtn = document.getElementById('rec'), cam = document.getElementById('cam'), count = document.getElementById('count'), hint = document.getElementById('hint');
  const IDLE_HINT = 'Space plays the draft. Record uses your camera and microphone here, one shot at a time, and then builds the final video.';
  const REC_HINT = 'Space: done with this shot, go to the next  ·  R: say this shot again  ·  ←: back one shot  ·  Esc: cancel';
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  let rec = null;
  hint.textContent = IDLE_HINT;
  const recNow = () => (performance.now() - rec.t0) / 1000;
  function recLoop() {
    if (!rec || rec.state !== 'shot') return;
    const s = TIMING.shots[rec.i], el = (performance.now() - rec.shotT0) / 1000;
    T = s.start + Math.min(el, s.dur - 0.3);                    // the shot's pictures play once as a guide, then hold
    renderAt(T, false); requestAnimationFrame(recLoop);
  }
  function beginShot(i, t) {
    rec.i = i; rec.segs.length = i; rec.segs[i] = { start: t }; rec.shotT0 = performance.now(); rec.state = 'shot';
    line.innerHTML = `<span class="shot"><b class="dot">●</b> recording · shot ${i + 1} of ${SCRIPT.shots.length}</span>${SCRIPT.shots[i].narration}`;
    requestAnimationFrame(recLoop);
  }
  function recCleanup() {
    if (rec) { rec.stream.getTracks().forEach((t) => t.stop()); }
    meterOff();
    cam.srcObject = null; count.textContent = ''; document.body.classList.remove('rec'); recBtn.classList.remove('on'); recBtn.textContent = 'Record';
    rec = null;
  }
  // Camera and microphone. The browser's default microphone is often the laptop's, so a plugged-in one is preferred:
  // a USB microphone by its name, or any microphone whose name contains ?mic=<text>.
  const micEl = document.getElementById('mic'), micBtn = document.getElementById('micbtn');
  let meterOn = null;
  async function openMedia() {
    const V = { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } };
    // No browser processing: automatic gain pumps between sentences and noise suppression dulls a good microphone.
    // The build levels the voice afterward (high-pass, then loudness to -16 LUFS).
    const A = { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: { ideal: 1 }, sampleRate: { ideal: 48000 } };
    const stream = await navigator.mediaDevices.getUserMedia({ video: V, audio: A });
    const want = (q.get('mic') || '').toLowerCase();
    const ins = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'audioinput' && d.deviceId !== 'default' && d.deviceId !== 'communications');
    const pick = want ? ins.find((d) => d.label.toLowerCase().includes(want))
      : ins.find((d) => /usb|atr|yeti|rode|shure|scarlett|samson|podcast/i.test(d.label) && !/iphone|ipad|teams|zoom|virtual|blackhole|loopback|aggregate/i.test(d.label));
    const cur = stream.getAudioTracks()[0];
    if (pick && cur.getSettings().deviceId !== pick.deviceId) {
      try {
        const a = await navigator.mediaDevices.getUserMedia({ audio: { ...A, deviceId: { exact: pick.deviceId } } });
        stream.removeTrack(cur); cur.stop(); stream.addTrack(a.getAudioTracks()[0]);
      } catch (e) { /* keep the default microphone */ }
    }
    return stream;
  }
  function meter(stream) {                                         // microphone name and a live level, so a dead input shows before a take
    const ac = new AudioContext(), an = ac.createAnalyser(); an.fftSize = 1024;
    ac.createMediaStreamSource(stream).connect(an);
    const buf = new Float32Array(an.fftSize), name = stream.getAudioTracks()[0].label.replace(/\s*\([0-9a-f]{4}:[0-9a-f]{4}\)/i, '');
    const dB = (x) => 20 * Math.log10(Math.max(x, 1e-5));
    let hold = 0, peak = 0; const quiet = []; meterOn = stream;
    const tick = () => {
      if (meterOn !== stream) { ac.close(); return; }
      an.getFloatTimeDomainData(buf); let p = 0, e = 0; for (const v of buf) { p = Math.max(p, Math.abs(v)); e += v * v; }
      hold = Math.max(p, hold * 0.92); peak = Math.max(peak, p);
      quiet.push(dB(Math.sqrt(e / buf.length))); if (quiet.length > 600) quiet.shift();
      const floor = [...quiet].sort((a, b) => a - b)[Math.floor(quiet.length * 0.1)];           // the room, between words
      const n = Math.max(0, Math.min(12, Math.round((dB(hold) + 48) / 4)));
      const verdict = peak >= 0.94 ? 'too loud: back off a little' : dB(peak) < -24 ? 'quiet: move closer to the mic' : floor > -45 ? 'level good, room is noisy' : 'good';
      micEl.textContent = `mic: ${name}  ${'▮'.repeat(n)}${'▯'.repeat(12 - n)}  loudest ${dB(peak).toFixed(0)} dB · room ${floor.toFixed(0)} dB · ${verdict}`;
      requestAnimationFrame(tick);
    };
    tick();
  }
  function meterOff() { meterOn = null; micEl.textContent = ''; }
  // text size: A- and A+ (or the - and + keys), remembered between visits
  const setFs = (px) => { const v = Math.max(24, Math.min(72, px)); document.documentElement.style.setProperty('--fs', v + 'px'); localStorage.setItem('fimi_fs', v); };
  const getFs = () => parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--fs')) || 40;
  if (localStorage.getItem('fimi_fs')) setFs(+localStorage.getItem('fimi_fs'));
  document.getElementById('fsdown').onclick = (e) => { e.target.blur(); setFs(getFs() - 4); };
  document.getElementById('fsup').onclick = (e) => { e.target.blur(); setFs(getFs() + 4); };
  document.addEventListener('keydown', (e) => { if (e.key === '+' || e.key === '=') setFs(getFs() + 4); else if (e.key === '-' || e.key === '_') setFs(getFs() - 4); });
  let check = null;
  function micCheckStop() {
    if (!check) return;
    check.getTracks().forEach((t) => t.stop()); check = null; meterOff();
    cam.srcObject = null; document.body.classList.remove('check'); micBtn.textContent = 'Mic check'; hint.textContent = IDLE_HINT;
  }
  micBtn.onclick = async () => {
    micBtn.blur();
    if (check) { micCheckStop(); return; }
    if (rec) return;
    try { check = await openMedia(); } catch (e) { hint.textContent = `Could not open the camera and microphone (${e.message}). Allow them for this page and try again.`; return; }
    cam.srcObject = check; cam.play().catch(() => {}); document.body.classList.add('check'); micBtn.textContent = 'Stop check';
    hint.textContent = 'Nothing is being recorded. Read a sentence at the volume you will use: the loudest level should land between -18 and -6 dB. Stay quiet for a few seconds to read the room. Check that you are framed in the circle.';
    meter(check);
  };
  async function recStart() {
    if (playing) toggle();
    micCheckStop();
    let stream;
    try { stream = await openMedia(); }
    catch (e) { hint.textContent = `Could not open the camera and microphone (${e.message}). Allow them for this page and press Record again.`; return; }
    const mime = ['video/webm;codecs=vp9,opus', 'video/webm;codecs=vp8,opus', 'video/webm', 'video/mp4'].find((m) => MediaRecorder.isTypeSupported(m)) || '';
    const mr = new MediaRecorder(stream, mime ? { mimeType: mime, videoBitsPerSecond: 5e6, audioBitsPerSecond: 128000 } : {});
    rec = { stream, mr, chunks: [], i: 0, segs: [], state: 'countdown' };
    rec.ext = (mr.mimeType || mime).includes('mp4') ? 'mp4' : 'webm';
    mr.ondataavailable = (e) => { if (e.data.size) rec.chunks.push(e.data); };
    cam.srcObject = stream; cam.play().catch(() => {}); meter(stream);
    document.body.classList.add('rec'); recBtn.classList.add('on'); recBtn.textContent = 'Cancel'; hint.textContent = REC_HINT;
    line.innerHTML = `<span class="shot">get ready · shot 1 of ${SCRIPT.shots.length}</span>${SCRIPT.shots[0].narration}`;
    T = 0; renderAt(0, false);
    const me = rec;
    await new Promise((r) => { mr.onstart = r; mr.start(1000); });
    me.t0 = performance.now();
    for (const k of [3, 2, 1]) { count.textContent = k; await sleep(800); if (rec !== me) return; }
    count.textContent = '';
    beginShot(0, recNow());
  }
  function recNext() {
    if (!rec || rec.state !== 'shot') return;
    const t = recNow();
    if (t - rec.segs[rec.i].start < 1.0) return;                 // a double press
    rec.segs[rec.i].end = t;
    if (rec.i < SCRIPT.shots.length - 1) beginShot(rec.i + 1, t); else recFinish();
  }
  async function recFinish() {
    const me = rec; me.state = 'saving'; hint.textContent = 'Saving the recording…';
    await sleep(700);
    const blob = await new Promise((r) => { me.mr.onstop = () => r(new Blob(me.chunks, { type: me.mr.mimeType })); me.mr.stop(); });
    const segs = me.segs, ext = me.ext;
    recCleanup();
    const d = new Date(), p2 = (n) => String(n).padStart(2, '0');
    const id = `${d.getFullYear()}${p2(d.getMonth() + 1)}${p2(d.getDate())}_${p2(d.getHours())}${p2(d.getMinutes())}${p2(d.getSeconds())}`;
    line.innerHTML = '<span class="shot">take saved</span>Building the video with your voice and camera. This takes a minute or two.';
    try {
      let r = await fetch(`/take/${id}.${ext}`, { method: 'POST', body: blob }); if (!r.ok) throw new Error('upload ' + r.status);
      r = await fetch(`/take/${id}.json`, { method: 'POST', body: JSON.stringify({ id, ext, shots: SCRIPT.shots.map((s, i) => ({ id: s.id, start: segs[i].start, end: segs[i].end })) }) });
      if (!r.ok) throw new Error('upload ' + r.status);
    } catch (e) { hint.textContent = `Could not hand the recording to the build (${e.message}). Is build.py --serve still running?`; return; }
    for (;;) {
      await sleep(1500);
      const st = await fetch('/take-status', { cache: 'no-store' }).then((x) => x.json()).catch(() => ({ state: 'building', msg: 'waiting for the build' }));
      if (st.state === 'building') { hint.textContent = 'Building: ' + st.msg; continue; }
      if (st.state === 'done') {
        line.innerHTML = `<span class="shot">done</span>${st.path}`;
        hint.innerHTML = `${st.msg} <a href="/out/${st.out}" target="_blank">Play it</a> <button id="reveal">Show in Finder</button> Not happy with it? Press Record for another take; every take is kept.`;
        document.getElementById('reveal').onclick = () => fetch('/reveal', { method: 'POST' });
      } else { line.innerHTML = '<span class="shot">the build failed</span>' + st.msg; hint.textContent = IDLE_HINT; }
      return;
    }
  }
  function recCancel() {
    if (!rec) return;
    const me = rec; try { me.mr.stop(); } catch (e) { /* not started yet */ }
    recCleanup(); hint.textContent = 'Recording canceled; nothing was saved. ' + IDLE_HINT; show();
  }
  recBtn.onclick = () => { recBtn.blur(); if (rec) recCancel(); else recStart(); };
  document.addEventListener('keydown', (e) => {
    if (rec) {
      if (e.code === 'Space' || e.code === 'ArrowRight' || e.code === 'Enter') { e.preventDefault(); recNext(); }
      else if (e.code === 'KeyR' && rec.state === 'shot') { beginShot(rec.i, recNow()); }
      else if (e.code === 'ArrowLeft' && rec.state === 'shot' && rec.i > 0) { beginShot(rec.i - 1, recNow()); }
      else if (e.code === 'Escape') recCancel();
      return;
    }
    if (e.code === 'Space') { e.preventDefault(); toggle(); }
  });
  seek.oninput = () => { T = seek.value / 1000 * TIMING.total; audio.currentTime = T; t0 = performance.now() - T * 1000; show(); };
  T = +(q.get('t') || 0); show(); setTimeout(show, 400);
}

(async function main() {
  const j = (u) => fetch(u, { cache: 'no-store' }).then((r) => r.json());
  [DATA, TIMING, SCRIPT] = await Promise.all([j('/build/data.json'), j('/build/timing.json'), j('/script.json')]);
  await document.fonts.load(`bold 40px ${FONT}`);
  if (q.get('export')) exportFrames(); else livePlayer();
})();
