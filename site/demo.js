// Simulated gaze only: the pointer stands in for the eyes. No camera, no network, nothing stored.
{
const $ = id => document.getElementById(id);
const stage = $('stage'), over = $('over'), say = $('say'), box = $('box'), win = $('win'), menu = $('menu');
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const files = {
  Recipes: 'Lemon pasta, flatbread, and the soup that needs a whole afternoon.',
  Letters: 'Two drafts and one that is ready to send.',
  Music: 'Seven albums, sorted by the weather they suit.',
  Garden: 'Water the tomatoes. Move the mint before it takes over.',
};
const DWELL = 500, NOISE = 13, JUMP = 58, R = 18;
// Average miss in degrees, measured on 114 held-out dots with the same gaze network. 1 degree = 1/56.6 of the screen width.
const MISS = { calon: .75, caloff: 6.3 }, WIDTH_DEG = 56.6;

const folder = '<svg viewBox="0 0 50 44" aria-hidden="true"><path d="M3 8a4 4 0 0 1 4-4h12l5 6h19a4 4 0 0 1 4 4v22H3Z" fill="#d98a1f"/><path d="M3 16h44v21a4 4 0 0 1-4 4H7a4 4 0 0 1-4-4Z" fill="#ffc857"/><path d="M3 16h44v3H3Z" fill="#ffe09a"/></svg>';
$('icons').innerHTML = Object.keys(files).map(n => `<div class="ic" data-t="${n}">${folder}${n}</div>`).join('');
$('task').innerHTML = ['Start', 'Files', 'Mail'].map(n => `<span data-t="${n}">${n}</span>`).join('');

let gaze = null, est = null, shown = null, shut = false, hidden = 0;
let latched = null, dwellOn = null, dwellAt = 0, farAt = 0, cool = 0;
let human = -1e9, away = null, sayTimer;

const tell = t => { say.textContent = t; clearTimeout(sayTimer); sayTimer = setTimeout(() => { say.textContent = ''; }, 3200); };
const rect = el => { const a = el.getBoundingClientRect(), s = stage.getBoundingClientRect(); return { x: a.left - s.left, y: a.top - s.top, w: a.width, h: a.height }; };
const dist = (p, r) => Math.hypot(Math.max(r.x - p.x, 0, p.x - r.x - r.w), Math.max(r.y - p.y, 0, p.y - r.y - r.h));
const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
const pick = el => document.querySelectorAll('.on').forEach(e => e.classList.remove('on')) || (el && el.classList.add('on'));

function nearest(p) {
  let best = null, d = 26;
  for (const el of stage.querySelectorAll('[data-t]')) {
    if (!el.getClientRects().length) continue;
    const k = dist(p, rect(el));
    if (k < d) { d = k; best = el; }
  }
  return best;
}
function open(name) {
  $('winname').textContent = name;
  $('wintext').textContent = files[name] || 'This is a pretend window.';
  win.hidden = false;
}
function release() { latched = null; dwellOn = null; box.hidden = true; }

function act(kind) {
  if (!$('em').checked) return tell('Turn on “Control with your eyes” to click with a wink.');
  if (shut) return tell('Open your eyes first.');
  hidden = performance.now() + (kind === 'double' ? 420 : 200);
  if (!latched) return tell('Nothing is selected yet. Look at an object until the ring fills.');
  const el = latched, name = el.dataset.t;
  menu.hidden = true;
  if (kind === 'right') {
    const r = rect(el);
    pick(el); menu.hidden = false;
    menu.style.left = Math.min(r.x + r.w * .7, stage.clientWidth - 130) + 'px';
    menu.style.top = Math.min(r.y + r.h * .6, stage.clientHeight - 175) + 'px';
    tell(`Right wink: right-click on ${name}`);
  } else if (name === 'Close') {
    win.hidden = true; release(); cool = performance.now() + 600; tell('Window closed');
  } else if (kind === 'double' || !(name in files)) {
    pick(el); open(name); tell(`${kind === 'double' ? 'Double blink' : 'Left wink'}: opened ${name}`);
  } else { pick(el); tell(`Left wink: selected ${name}`); }
}

// Pointer = eyes
const local = e => { const s = stage.getBoundingClientRect(); return { x: e.clientX - s.left, y: e.clientY - s.top }; };
const take = () => { if (performance.now() - human > 5000) { say.textContent = ''; } human = performance.now(); };
for (const type of ['pointermove', 'pointerdown']) stage.addEventListener(type, e => { take(); gaze = local(e); away = null; });
document.addEventListener('pointermove', e => {
  if (e.pointerType === 'touch' || !e.target.closest || e.target.closest('#demo') || performance.now() - human > 5000) return;
  const p = local(e), w = stage.clientWidth, h = stage.clientHeight;
  away = Math.atan2(p.y - h / 2, p.x - w / 2);
});
stage.addEventListener('click', e => { if (e.detail < 2) act('left'); });
stage.addEventListener('dblclick', () => act('double'));
stage.addEventListener('contextmenu', e => { e.preventDefault(); act('right'); });
for (const [id, kind] of [['wl', 'left'], ['wr', 'right'], ['bb', 'double']]) $(id).addEventListener('click', () => { take(); act(kind); });
$('shut').addEventListener('click', e => { take(); shut = !shut; e.currentTarget.setAttribute('aria-pressed', shut); e.currentTarget.textContent = shut ? 'Open eyes' : 'Close eyes'; if (shut) { release(); tell('Eyes closed: the circle hides.'); } });
$('em').addEventListener('change', () => { take(); release(); });
for (const id in MISS) $(id).addEventListener('change', () => {
  take(); release(); menu.hidden = true;
  tell(id === 'calon' ? 'Calibrated: the circle lands where you look.' : 'Without calibration: the circle misses where you look.');
});
$('controls').addEventListener('pointermove', take);

// Where the tracker thinks you look: a steady miss that drifts a little across the screen, held inside its edges
function aim(g, w, h) {
  const u = g.x / w, v = g.y / h, turn = .42 + .22 * Math.sin(3 * u + 2 * v);
  const d = MISS[$('calon').checked ? 'calon' : 'caloff'] * w / WIDTH_DEG * (1 + .12 * Math.sin(4 * u - 3 * v));
  return { x: Math.max(0, Math.min(w, g.x + d * Math.cos(turn))), y: Math.max(0, Math.min(h, g.y + d * Math.sin(turn))) };
}

// Plays by itself until someone takes over
const at = (n, dx = .5, dy = .45) => () => { const el = stage.querySelector(`[data-t="${n}"]`); const r = rect(el); return r.w ? { x: r.x + r.w * dx, y: r.y + r.h * dy } : { x: stage.clientWidth / 2, y: stage.clientHeight / 2 }; };
const script = [
  [1700, at('Recipes')], [1500, null, 'double'], [1500, () => { const r = rect($('wintext')); return { x: r.x + r.w / 2, y: r.y + r.h / 2 }; }],
  [1500, at('Garden')], [1500, null, 'left'], [1500, at('Music')], [1800, null, 'right'],
  [1500, at('Close')], [1400, null, 'left'], [1600, 'away'],
];
let step = -1, stepEnd = 0;
function auto(now) {
  if (now < stepEnd) return;
  step = (step + 1) % script.length;
  const [ms, to, kind] = script[step];
  stepEnd = now + ms;
  away = to === 'away' ? 0 : null;
  if (to === 'away') tell('Looking away: an arrow shows which way.');
  else if (to) gaze = to();
  if (kind && $('em').checked && latched) act(kind);
}

let last = 0;
function frame(now) {
  if (now - human > 5000 && !calm && !shut) auto(now);
  const w = stage.clientWidth, h = stage.clientHeight;
  if (!gaze) gaze = at('Recipes')();
  if (now - last > 33) {                                  // a 30 fps camera
    last = now;
    const a = aim(gaze, w, h), p = { x: a.x + gauss() * NOISE, y: a.y + gauss() * NOISE };
    if (!est || Math.hypot(p.x - est.x, p.y - est.y) > JUMP) est = p;       // a saccade: jump
    else est = { x: est.x + (p.x - est.x) * .12, y: est.y + (p.y - est.y) * .12 };   // a fixation: average
  }
  shown = shown ? { x: shown.x + (est.x - shown.x) * .55, y: shown.y + (est.y - shown.y) * .55 } : est;

  let ring = 0;
  const looking = !shut && away === null;
  if ($('em').checked && looking && now > cool) {
    if (latched && (!latched.isConnected || !latched.getClientRects().length)) release();
    const near = nearest(est);
    if (latched) {
      if (dist(est, rect(latched)) < 40) farAt = now;
      else if (now - farAt > 350) { release(); menu.hidden = true; }
    } else if (near) {
      if (near !== dwellOn) { dwellOn = near; dwellAt = now; }
      ring = Math.min(1, (now - dwellAt) / DWELL);
      if (ring === 1) { latched = near; farAt = now; }
    } else dwellOn = null;
  } else dwellOn = null;
  if (latched) {
    const r = rect(latched);
    box.hidden = false;
    box.style.cssText = `left:${r.x - 4}px;top:${r.y - 4}px;width:${r.w + 8}px;height:${r.h + 8}px`;
  }

  let s = '';
  if (away !== null && !shut) {
    const c = Math.cos(away), n = Math.sin(away), k = Math.min((w / 2 - 30) / Math.abs(c || 1e-6), (h / 2 - 30) / Math.abs(n || 1e-6));
    s = `<path transform="translate(${w / 2 + c * k} ${h / 2 + n * k}) rotate(${away * 180 / Math.PI})" d="M14 0-10-13-4 0-10 13Z" fill="#f0f" stroke="#fff" stroke-width="2.5" paint-order="stroke"/>`;
  } else if (!shut && now > hidden) {
    const at = `cx="${shown.x}" cy="${shown.y}" fill="none"`;
    s += `<circle ${at} r="${R}" stroke="#fff" stroke-width="8"/><circle ${at} r="${R}" stroke="#000" stroke-width="5.6"/><circle ${at} r="${R}" stroke="#f0f" stroke-width="3.5"/>`;
    s += `<circle id="eye" cx="${gaze.x}" cy="${gaze.y}" r="5" fill="#fff" stroke="#000" stroke-width="2"/>`;
    if (ring) { const q = R + 9, L = 2 * Math.PI * q; s += `<circle ${at} r="${q}" stroke="#fff" stroke-width="7"/><circle ${at} r="${q}" stroke="#8b5cf6" stroke-width="5" stroke-dasharray="${L * ring} ${L}" transform="rotate(-90 ${shown.x} ${shown.y})"/>`; }
  }
  over.innerHTML = s;
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
}
