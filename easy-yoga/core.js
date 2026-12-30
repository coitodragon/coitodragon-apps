/* Moving anatomical figure. Anatomy: BodyParts3D, (c) The Database Center for Life Science, CC BY 4.0 */
(function () {
'use strict';
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]], sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], mul = (a, k) => [a[0] * k, a[1] * k, a[2] * k],
  dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  len = (a) => Math.hypot(a[0], a[1], a[2]), norm = (a) => mul(a, 1 / (len(a) || 1)), mix = (a, b, t) => typeof a === 'number' ? a + (b - a) * t : a.map((x, i) => x + (b[i] - x) * t);
/* 3x3 matrices, row-major */
const I3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];
const mm = (a, b) => { const r = []; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) r.push(a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j]); return r; };
const mv = (m, v) => [m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[3] * v[0] + m[4] * v[1] + m[5] * v[2], m[6] * v[0] + m[7] * v[1] + m[8] * v[2]];
const RX = (a) => { const c = Math.cos(a), s = Math.sin(a); return [1, 0, 0, 0, c, -s, 0, s, c]; }, RY = (a) => { const c = Math.cos(a), s = Math.sin(a); return [c, 0, s, 0, 1, 0, -s, 0, c]; }, RZ = (a) => { const c = Math.cos(a), s = Math.sin(a); return [c, -s, 0, s, c, 0, 0, 0, 1]; };
const rotAx = (u, a) => { const c = Math.cos(a), s = Math.sin(a), t = 1 - c, [x, y, z] = u; return [t * x * x + c, t * x * y - s * z, t * x * z + s * y, t * x * y + s * z, t * y * y + c, t * y * z - s * x, t * x * z - s * y, t * y * z + s * x, t * z * z + c]; };
const eul = (e) => mm(RY(e[1] || 0), mm(RZ(e[2] || 0), RX(e[0] || 0)));
const frame = (d, f) => { const y = norm(d); let z = sub(f, mul(y, dot(f, y))); if (len(z) < 1e-4) z = Math.abs(y[1]) < .9 ? sub([0, 1, 0], mul(y, y[1])) : [0, 0, 1]; z = norm(z); const x = cross(y, z); return [x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]]; };
const T3 = (m) => [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];
const align = (d0, f0, d1, f1) => mm(frame(d1, f1), T3(frame(d0, f0)));
const B = window.BODY, J = B.joints, BI = {}; if (!B.bones.includes('uarm1R')) { B.nb0 = B.bones.length; for (const s of ['R', 'L']) { B.bones.push('uarm1' + s, 'uarm2' + s, 'farm1' + s, 'scap' + s); J['uarm1' + s] = J['uarm2' + s] = J['scap' + s] = J['uarm' + s]; J['farm1' + s] = J['farm' + s]; } }
B.bones.forEach((b, i) => { BI[b] = i; });
const HIP0 = [0, J.thighR[1], J.thighR[2]];

function ik(a, c, l1, l2, pole) {
  const d = sub(c, a), L = Math.min(Math.max(len(d), Math.abs(l1 - l2) + .01), l1 + l2 - .0015), n = norm(d), x = (l1 * l1 - l2 * l2 + L * L) / (2 * L), h = Math.sqrt(Math.max(0, l1 * l1 - x * x));
  const p = norm(sub(pole, mul(n, dot(pole, n))));
  return [add(a, add(mul(n, x), mul(p, h))), add(a, mul(n, L)), p];
}
/* ---- hands. All numbers are in the rest pose of the model ---- */
const FNG = ['t', 'i', 'm', 'r', 'l'], HD = B.hand, GR = {};
const segd = (a, b, C, ax) => { let m = 9; for (let i = 0; i <= 6; i++) { const p = sub(mix(a, b, i / 6), C); m = Math.min(m, len(sub(p, mul(ax, dot(p, ax))))); } return m; };
const chain = (s, f, Q) => { const p = [1, 2, 3].map((i) => J[f + i + s]).concat([HD[s].tip[f]]), o = [p[0]]; for (let i = 0; i < 3; i++) o.push(add(o[i], mv(Q[i], sub(p[i + 1], p[i])))); return o; };
const depth = (h, off) => { const d = h.dep; for (let i = 0; i < d.length - 1; i++) if (off <= d[i + 1][0]) return mix(d[i][1], d[i + 1][1], Math.max(0, (off - d[i][0]) / (d[i + 1][0] - d[i][0]))); return d[d.length - 1][1]; };
const flexed = (s, f, th) => { const h = HD[s], p1 = J[f + 1 + s], p2 = J[f + 2 + s], u = norm(sub(p2, p1)), ax = norm(cross(u, h.n)), Q = []; let t = 0; for (let i = 0; i < 3; i++) { t += th[i]; Q.push(rotAx(ax, t)); } return Q; };
/* fingers close round a handle of radius r until they touch it; the thumb closes from the other side */
function gripOf(s, r) {
  const key = s + r; if (GR[key]) return GR[key]; const h = HD[s], off = -.010, C = add(h.c, add(mul(h.d, off), mul(h.n, depth(h, off) + r - .0015))), F = {}, th = {};
  FNG.slice(1).forEach((f, k) => { const w = [h.fr[k + 1] + .0015, h.fr[k + 1] + .0005, h.fr[k + 1]], T = [-.5, -.4, -.3], hi = [1.55, 1.75, 1.2];
    for (let i = 0; i < 3; i++) { const lo = T[i]; for (; T[i] < hi[i]; T[i] += .02) { const c = chain(s, f, flexed(s, f, T.map((x, j) => j <= i ? x : 0))); if (segd(c[i], c[i + 1], C, h.a) <= r + w[i]) break; const q = sub(c[i + 1], h.c); if (i > 0 && T[i] > .3 && dot(q, h.d) < .0 && dot(q, h.n) < .030) break; } if (T[i] > lo) T[i] -= .02; }
    th[f] = T; F[f] = flexed(s, f, T); });
  const p = [1, 2, 3].map((i) => J['t' + i + s]), pulp = add(mul(h.a, .8), mul(h.n, .55)), u1 = norm(sub(p[1], p[0])), h1 = norm(cross(u1, pulp)), u2 = norm(cross(h1, u1)), ci = chain(s, 'i', F.i), cm = chain(s, 'm', F.m);
  const Q = (x) => { const a = mm(rotAx(h1, x[0]), rotAx(u2, x[1])), b = mm(mm(a, rotAx(u1, x[4])), rotAx(h1, x[2])); return [mm(a, rotAx(u1, x[4])), b, mm(b, rotAx(h1, x[3]))]; };
  const goal = add(C, add(mul(norm(add(mul(h.n, .95), mul(h.d, .12))), r + .029), mul(h.a, dot(sub(mix(ci[2], cm[2], .55), C), h.a)))), lim = [[-.6, .9], [-.9, .9], [-.2, 1.0], [-.2, 1.2], [-.7, .7]];
  const cost = (x) => { const c = chain(s, 't', Q(x)); let v = Math.pow(len(sub(c[3], goal)), 2) * 3e4; for (let i = 0; i < 3; i++) { const e = r + h.fr[0] - segd(c[i], c[i + 1], C, h.a); if (e > 0) v += e * e * 4e4; } for (const o of [ci, cm]) for (let i = 1; i < 3; i++) for (let j = 0; j <= 4; j++) { const q = mix(o[i], o[i + 1], j / 4); for (let k = 0; k <= 4; k++) { const e = .0195 - len(sub(mix(c[2], c[3], k / 4), q)); if (e > 0) v += e * e * 2e4; } } return v + x.reduce((a, y) => a + y * y * .12, 0); };
  let x = [0, 0, .2, .3, 0], best = cost(x); for (let st = .3; st > .008; st *= .6) for (let n = 0; n < 5; n++) for (let i = 0; i < 5; i++) for (const g of [-1, 1]) { const y = x.slice(); y[i] = Math.min(lim[i][1], Math.max(lim[i][0], y[i] + g * st)); const v = cost(y); if (v < best) { best = v; x = y; } }
  F.t = Q(x); return GR[key] = { C, F, th, x, best };
}
/* open hand lying on something flat */
function flatOf(s, bend) {
  const key = s + 'f' + (bend || 0); if (GR[key]) return GR[key]; const h = HD[s], hp = add(add(h.c, mul(h.d, -.058)), mul(h.n, .0255)), mp = add(add(h.c, mul(h.d, .002)), mul(h.n, .0172)), d = norm(sub(mp, hp)), n = norm(cross(h.a, d)), N = dot(n, h.n) > 0 ? n : mul(n, -1), F = {}, H = (p) => dot(sub(mp, p), N);
  FNG.slice(1).forEach((f, k) => { const T = [0, 0, 0], w = [h.fr[k + 1] + .001, h.fr[k + 1], h.fr[k + 1] - .001]; for (let i = 0; i < 3; i++) { let b = 9, bt = 0; for (let t = -1.2; t < .8; t += .02) { T[i] = t; const c = chain(s, f, flexed(s, f, T.map((x, j) => j <= i ? x : 0))), e = Math.abs(H(c[i + 1]) - w[i]); if (e < b) { b = e; bt = t; } } T[i] = bt; } F[f] = flexed(s, f, T.map((x) => x + (bend || 0))); });
  const p = [1, 2, 3].map((i) => J['t' + i + s]).concat([h.tip.t]), Q = []; let o = p[0]; const w = [.016, .012, h.fr[0] - .001]; for (let i = 0; i < 3; i++) { const v = sub(p[i + 1], p[i]), L = len(v), dz = Math.max(-L * .9, Math.min(L * .9, H(o) - w[i])); const g = norm(add(mul(d, .72), mul(h.a, -.70 + i * .12))), fl = Math.sqrt(L * L - dz * dz), t = add(mul(g, fl), mul(N, dz)); Q.push(align(v, h.n, t, h.n)); o = add(o, t); }
  F.t = Q; return GR[key] = { C: mix(hp, mp, .5), F, d, N };
}
/* a: arm options {grip:{r,ax}} {flat:{n,dir}} {fist} — returns local finger turns */
const loose = (s, k) => { const F = {}; FNG.slice(1).forEach((f, i) => { F[f] = flexed(s, f, k > .8 ? [1.35, 1.55, .9] : [.10 + .05 * i + k * .3, .12 + .05 * i + k * .3, .1]); }); if (k > .8) F.t = gripOf(s, .008).F.t; else F.t = [I3, I3, I3]; return { F }; };
const twistOf = (R0, Rh, ax) => { const m = mm(T3(R0), Rh); return 2 * Math.atan2(dot(ax, [m[7] - m[5], m[2] - m[6], m[3] - m[1]]), 1 + m[0] + m[4] + m[8]); };

for (const s of ['R', 'L']) J['uarm0' + s] = J['uarm' + s].slice();
/* pose -> bone transforms. x' = R (x - rest) + P */
function solve(p, ex) {
  const R = {}, P = {}, G = {};
  const child = (c, par, rot) => { P[c] = add(P[par], mv(R[par], sub(J[c], J[par]))); R[c] = rot ? mm(R[par], rot) : R[par]; };
  R.root = eul(p.pelvis || [0]); P.root = sub(p.hip, mv(R.root, sub(HIP0, J.root)));
  child('lum', 'root', eul(p.lum || [0])); child('chest', 'lum', eul(p.chest || [0])); child('neck', 'chest', eul(mul(p.head || [0, 0, 0], .5))); child('head', 'neck', eul(mul(p.head || [0, 0, 0], .5)));
  for (const s of ['R', 'L']) {
    const k = s === 'R' ? -1 : 1, f = p['foot' + s], th = 'thigh' + s, sh = 'shank' + s, ft = 'foot' + s, to = 'toe' + s;
    child(th, 'root');
    const FY = RY(k * (f.yaw || 0)), FR = f.R || mm(FY, RX(f.pitch || 0));
    const ank = f.ank || add(f.ball, mv(FR, sub(J[ft], J[to])));
    const l1 = len(sub(J[sh], J[th])), l2 = len(sub(J[ft], J[sh])), pole = f.pole || add(mv(FY, [0, 0, 1]), [k * .05, 0, 0]);
    const [kn, an, pd] = ik(P[th], ank, l1, l2, pole);
    G['f' + s] = len(sub(an, ank)); R[th] = align(sub(J[th], J[sh]), [0, 0, 1], sub(P[th], kn), pd); P[sh] = kn; R[sh] = align(sub(J[sh], J[ft]), [0, 0, 1], sub(kn, an), pd); P[ft] = an; R[ft] = FR;
    P[to] = add(an, mv(FR, sub(J[to], J[ft]))); R[to] = f.toeR || mm(FY, RX(f.toe !== undefined ? f.toe : Math.min(0, f.pitch || 0)));
  }
  /* both legs first: a hand can lie on the other leg */
  for (const s of ['R', 'L']) {
    const k = s === 'R' ? -1 : 1, a = p['arm' + s], cl = 'clav' + s, ua = 'uarm' + s, fa = 'farm' + s, ha = 'hand' + s, up = a.up || 0;
    const girdle = (u) => { child(cl, 'chest', mm(RZ(k * u), RY(-k * (a.fwd || 0)))); child(ua, cl); }; girdle(up);
    const sp = a.space === 'chest' ? (v) => add(P.chest, mv(R.chest, sub(v, J.chest))) : (v) => v, sd = a.space === 'chest' ? (v) => mv(R.chest, v) : (v) => v;
    /* the shoulder blade follows the arm: about a quarter of the lift comes from it */
    const follow = (el) => { const d = mv(T3(R.chest), norm(sub(el, P[ua]))), e = Math.acos(Math.max(-1, Math.min(1, -d[1]))), u = up < -.05 ? up : Math.max(up, Math.max(0, e - .75) * .23), t = Math.max(0, e - .5) * .37; girdle(u);
      /* the rest of its share the blade does alone, round the shoulder joint: its lower corner swings out, its top tips back */
      P['scap' + s] = P[ua]; R['scap' + s] = mm(R[cl], mm(RZ(k * Math.max(0, t - Math.max(0, u))), RX(-.22 * t))); };
    const m1 = len(sub(J[fa], J[ua])), m2 = len(sub(J[ha], J[fa])), pol = sd(a.pole || [k * .35, 0, -1]), W = HD[s], ax = norm(sub(J[fa], J[ha])), val = (v) => typeof v === 'function' ? v(P, R, k) : v;
    const gb = ex && (ex['grab' + s] || ex.grab); if (gb && !a.grip) a.grip = gb(k);
    /* arms too short: lift the hand straight up until it is in reach */
    const can = (w) => { const d = sub(w, P[ua]), h = Math.hypot(d[0], d[2]), L = m1 + m2 - .002; return d[1] < 0 && len(d) > L && h < L ? [w[0], P[ua][1] - Math.sqrt(L * L - h * h), w[2]] : w; };
    let H, Rh, tgt = a.hand && (typeof a.hand === 'function' ? a.hand(P, R, k) : sp(a.hand)), el, wr, pe, R0, hold = a.hold && (typeof a.hold === 'function' ? val(a.hold) : sp(a.hold));
    { const w0 = tgt || hold; if (w0) for (let i = 0; i < 3; i++) { follow(ik(P[ua], tgt || w0, m1, m2, pol)[0]); if (typeof a.hand === 'function') tgt = a.hand(P, R, k); } }
    if (a.grip) { H = gripOf(s, a.grip.r || .0145); const A = norm(typeof a.grip.ax === 'function' ? val(a.grip.ax) : sd(a.grip.ax)); let wv = tgt || hold;
      for (let i = 0; i < (hold ? 5 : 1); i++) { wv = can(wv); [el, wr, pe] = ik(P[ua], wv, m1, m2, pol); let f = sub(wr, el); if (a.grip.dir) f = add(norm(f), mul(sd(a.grip.dir), 1)); Rh = align(W.a, W.d, A, f); if (hold) wv = sub(hold, mv(Rh, sub(H.C, J[ha]))); } tgt = can(wv); }
    else if (a.flat) { const q = val(a.flat); H = flatOf(s, q.bend); Rh = align(H.N, H.d, mul(norm(q.n), -1), q.dir); tgt = sub(q.at, mv(Rh, sub(H.C, J[ha]))); hold = q.at; }
    else H = loose(s, a.fist || 0);
    [el, wr, pe] = ik(P[ua], tgt, m1, m2, pol); if (!R['scap' + s]) { P['scap' + s] = P[ua]; R['scap' + s] = R[cl]; } const bend = mul(pe, -1);
    R[ua] = align(sub(J[ua], J[fa]), [0, 0, 1], sub(P[ua], el), bend); P[fa] = el; R0 = align(sub(J[fa], J[ha]), [0, 0, 1], sub(el, wr), bend);
    { const d0 = norm(sub(J[fa], J[ua])), c = T3(R[cl]), d = mv(c, norm(sub(el, P[ua]))), h = norm(add(add(d0, d), [k * .32 * (1 - dot(d0, d)), 0, .10 * (1 - dot(d0, d))])), x = cross(d0, h), sn = len(x);
      P['dlt' + s] = P[ua]; R['dlt' + s] = sn < 1e-5 ? R[cl] : mm(R[cl], rotAx(mul(x, 1 / sn), Math.atan2(sn, dot(d0, h))));
      /* the upper arm turns little by little from the shoulder to the elbow, otherwise it gets wrung out like a rope */
      const y = cross(h, d), yn = len(y), q0 = yn < 1e-5 ? R['dlt' + s] : mm(mm(R[cl], rotAx(mul(y, 1 / yn), Math.atan2(yn, dot(h, d)))), mm(T3(R[cl]), R['dlt' + s])), ph = twistOf(q0, R[ua], d0);
      P['uarm1' + s] = P['uarm2' + s] = P[ua]; R['uarm1' + s] = mm(q0, rotAx(d0, ph * .35)); R['uarm2' + s] = mm(q0, rotAx(d0, ph * .72)); G['u' + s] = ph; }
    let tw = -k * (a.tw === undefined ? 1.25 : a.tw); if (Rh) { tw = twistOf(R0, Rh, ax); while (-k * tw < -1.3) tw -= k * 2 * Math.PI; while (-k * tw > 4.98) tw += k * 2 * Math.PI; } else { Rh = mm(R0, rotAx(ax, tw)); if (a.hrot) Rh = mm(Rh, eul(a.hrot)); }
    R[fa] = mm(R0, rotAx(ax, tw * .16)); P['farm1' + s] = el; R['farm1' + s] = mm(R0, rotAx(ax, tw * .52)); P['ftw' + s] = el; R['ftw' + s] = mm(R0, rotAx(ax, tw * .88)); P[ha] = wr; R[ha] = Rh;
    FNG.forEach((f) => { const c = chain(s, f, H.F[f]); for (let i = 0; i < 3; i++) { P[f + (i + 1) + s] = add(wr, mv(Rh, sub(c[i], J[ha]))); R[f + (i + 1) + s] = mm(Rh, H.F[f][i]); } });
    G[s] = { c: H.C ? add(wr, mv(Rh, sub(H.C, J[ha]))) : wr, ax: mv(Rh, W.a), n: mv(Rh, W.n), tw: -k * tw, miss: len(sub(wr, tgt)), dev: Math.acos(Math.max(-1, Math.min(1, dot(norm(mv(Rh, sub(W.c, J[ha]))), norm(sub(wr, el)))))) };
  }
  if (p.G) { const g = eul(p.G), o = p.at || [0, 0, 0]; for (const b in P) { P[b] = add(mv(g, P[b]), o); R[b] = mm(g, R[b]); } for (const s of ['R', 'L']) { G[s].c = add(mv(g, G[s].c), o); G[s].ax = mv(g, G[s].ax); } }
  return { R, P, G };
}

/* ---- weight and balance: share of body mass, from joint a towards joint b (Winter / de Leva tables, rounded) ---- */
/* women, de Leva 1996. The trunk goes from the middle of the hips to the middle of the shoulders: centre 37.82 % from the top */
const SEG = [['uarm', 'farm', .0255, .5754], ['farm', 'hand', .0138, .4559], ['hand', 'm2', .0056, .7474], ['thigh', 'shank', .1478, .3612], ['shank', 'foot', .0481, .4416], ['foot', 'toe', .0129, .4014]];
function com(S, kg, loads) { let m = 0, c = [0, 0, 0]; const put = (p, w) => { m += w; c = add(c, mul(p, w)); };
  for (const [a, b, w, t] of SEG) for (const q of ['R', 'L']) put(mix(S.P[a + q], S.P[b + q], t), w * kg);
  put(mix(mix(S.P.uarmR, S.P.uarmL, .5), mix(S.P.thighR, S.P.thighL, .5), .3782), .4257 * kg); put(add(S.P.head, mv(S.R.head, [0, .055, .012])), .0668 * kg); for (const [p, w] of loads || []) put(p, w); return mul(c, 1 / m); }
/* the parts of the soles that carry weight */
function soles(S, feet) { const o = []; for (const s of feet) { const k = s === 'R' ? -1 : 1, f = 'foot' + s, t = 'toe' + s, at = (b, v) => add(S.P[b], mv(S.R[b], sub(v, J[b]))), p = [at(f, [k * .050, .004, -.070]), at(f, [k * .092, .004, -.070]), at(f, [k * .036, .004, .075]), at(f, [k * .122, .004, .060]), at(t, [k * .055, .004, .140]), at(t, [k * .100, .004, .130])], y = Math.min(...p.map((v) => v[1])); o.push(...p.filter((v) => v[1] < y + .016)); } return o; }
function hull(p) { const q = p.map((v) => [v[0], v[2]]).sort((a, b) => a[0] - b[0] || a[1] - b[1]), cr = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]), half = (l) => { const h = []; for (const v of l) { while (h.length > 1 && cr(h[h.length - 2], h[h.length - 1], v) <= 0) h.pop(); h.push(v); } h.pop(); return h; }; return half(q).concat(half(q.reverse())); }
/* how far inside the support the weight falls (metres, minus = falling), and the way back */
function inside(c, pts) { const h = hull(pts); let d = 9, n = [0, 0]; for (let i = 0; i < h.length; i++) { const a = h[i], b = h[(i + 1) % h.length], e = [b[0] - a[0], b[1] - a[1]], l = Math.hypot(e[0], e[1]) || 1, v = [-e[1] / l, e[0] / l], t = (c[0] - a[0]) * v[0] + (c[2] - a[1]) * v[1]; if (t < d) { d = t; n = v; } } return [d, n]; }
/* ex.bal = [feet that carry at p, weights in the hands, extra support points]. Finds how far the hips must move so that nobody would fall, for the whole movement at once */
const NB = 40;
function shift(o, d) { const y = d[2] || 0; o.hip = [o.hip[0] + d[0], o.hip[1] - y, o.hip[2] + d[1]]; for (const s of ['R', 'L']) { const a = o['arm' + s]; if (a.hand && a.space !== 'chest') a.hand = [a.hand[0] + d[0], a.hand[1] - y, a.hand[2] + d[1]]; } return o; }
function balance(ex) {
  if (ex.bt) return ex.bt; const B0 = ex.bal, T = []; for (let i = 0; i <= NB; i++) T.push([0, 0, 0]);
  /* legs too short for this pose: come down until both feet reach */
  const low = () => { for (let i = 0; i <= NB; i++) for (let j = 0; j < 8; j++) { const S = solve(shift(ex.pose(i / NB, 0, []), T[i]), ex), m = Math.max(S.G.fR, S.G.fL); if (m < .001) break; T[i] = [T[i][0], T[i][1], T[i][2] + m * 1.05]; } };
  const need = (i, t) => { if (!B0[0]) return null; const p = i / NB, f = typeof B0[0] === 'string' ? B0[0] : B0[0](p), S = solve(shift(ex.pose(p, 0, []), t), ex), pts = soles(S, f); if (B0[2]) pts.push(...B0[2](S)); const [d, n] = inside(com(S, 80, B0[1] ? B0[1](S) : []), pts), g = .014 - d; return g > .0005 ? [n[0] * g * 1.12, n[1] * g * 1.12] : null; };
  const fix = () => { for (let i = 0; i <= NB; i++) for (let j = 0; j < 4; j++) { const n = need(i, T[i]); if (!n) break; T[i] = [T[i][0] + n[0], T[i][1] + n[1], T[i][2]]; } low(); };
  const smooth = (k) => { while (k--) { const c = T.map((v) => v.slice()); for (let i = 0; i <= NB; i++) for (const a of [0, 1, 2]) T[i][a] = (c[Math.max(0, i - 1)][a] + 2 * c[i][a] + c[Math.min(NB, i + 1)][a]) / 4; } };
  fix(); for (const k of [10, 6, 3]) { smooth(k); fix(); } smooth(2); low(); return ex.bt = T;
}
/* ---- muscles: each one gets shorter and thicker, or longer and flatter, from the angles of the joints it crosses ---- */
const FAT = { quads: .012, hams: .011, gmax: .014, gmed: .007, add: .007, calf: .0125, soleus: .010, shin: .005, biceps: .018, triceps: .017, fore: .009, delts: .010, pecs: .008, lats: .005, abs: .005, obl: .004, erec: .006, traps: .004, scap: .004, hipf: .003, tendon: .006 };
function joints(S, s) { const k = s === 'R' ? -1 : 1, loc = (b, v) => mv(T3(S.R[b]), v), dir = (a, b) => norm(sub(S.P[b + s], S.P[a + s])), an = (a, b) => Math.acos(Math.max(-1, Math.min(1, dot(a, b)))), th = dir('thigh', 'shank'), sh = dir('shank', 'foot'), ua = dir('uarm', 'farm'), t = loc('root', th), f = mm(T3(S.R['shank' + s]), S.R['foot' + s]), l = mm(T3(S.R.root), S.R.chest);
  const pc = len(sub(add(S.P['uarm' + s], mul(ua, .06)), add(S.P.chest, mv(S.R.chest, sub([k * .03, 1.33, .05], J.chest))))); return { pec: pc, hip: Math.atan2(t[2], -t[1]), out: Math.atan2(k * t[0], Math.hypot(t[1], t[2])), knee: an(th, sh), toe: Math.atan2(f[7], f[8]), arm: Math.acos(Math.max(-1, Math.min(1, -loc('chest', ua)[1]))), elbow: an(ua, dir('farm', 'hand')), back: Math.atan2(l[7], l[8]) }; }
const SHORT = { quads: (j) => 1 - j.knee / 1.9, hams: (j) => .55 + .28 * j.knee - .50 * j.hip, gmax: (j) => .95 - j.hip / 1.6, gmed: (j) => .55 + .9 * j.out, add: (j) => .60 - .8 * j.out, calf: (j) => .40 + 1.0 * j.toe + .12 * j.knee, soleus: (j) => .45 + 1.0 * j.toe, shin: (j) => .45 - 1.1 * j.toe, biceps: (j) => .15 + j.elbow / 2.3, triceps: (j) => 1 - j.elbow / 2.2, fore: () => .7, delts: (j) => .30 + j.arm / 2.6, pecs: (j) => (.21 - j.pec) / .075,
  lats: (j) => 1 - j.arm / 2.2, abs: (j) => .55 + 1.1 * j.back, obl: (j) => .60 + .5 * j.back, erec: (j) => .70 - .9 * j.back, traps: (j) => .5 + j.arm / 6, scap: () => .5, hipf: (j) => .4 + j.hip * .4, tendon: (j) => 1 - j.knee / 1.9 };
const COL = { str: [36, 104, 214], rest: [133, 146, 160], main: [214, 22, 44], help: [246, 150, 30], tendon: [205, 202, 190], apo: [172, 178, 182], skin: [186, 187, 187], head: [186, 187, 187], under: [92, 104, 118], bone: [214, 209, 194],
  boot: [38, 58, 80], mid: [255, 201, 40], sole: [30, 34, 38], sock: [196, 190, 174], lace: [255, 201, 40] };
const CORE = COL.under.map((v) => v / 255), BGT = [.945, .950, .935], BGB = [.800, .845, .825];
const VCOM = 'uniform mat4 VP;uniform mat4 LP;uniform float MX;out vec3 P;out vec3 N;out vec4 Q;void fin(vec3 w,vec3 n){w.x*=MX;n.x*=MX;P=w;N=n;Q=LP*vec4(w+n*.006,1.);gl_Position=VP*vec4(w,1.);}';
const FCOM = 'precision highp float;precision highp sampler2DShadow;in vec3 P;in vec3 N;in vec4 Q;uniform vec3 eye,L1,L2;uniform sampler2DShadow SM;uniform float SH;out vec4 O;' +
  'float shadow(float r){vec3 q=Q.xyz/Q.w*.5+.5;if(SH<.5||q.x<0.||q.y<0.||q.x>1.||q.y>1.||q.z>1.)return 1.;float s=0.;for(int i=-1;i<=1;i++)for(int j=-1;j<=1;j++)s+=texture(SM,vec3(q.xy+vec2(float(i),float(j))*r,q.z-.0012));return s/9.;}' +
  'vec3 lit(vec3 a,vec3 n,float ao,float gl,float wrap){a=pow(a,vec3(2.2));vec3 v=normalize(eye-P);float sh=shadow(.0011);float d=dot(n,L1);d=max((d+wrap)/(1.+wrap),0.)*mix(.22,1.,sh);float f=max(dot(n,L2),0.);' +
  'vec3 hemi=mix(vec3(.30,.30,.31),vec3(.62,.68,.76),n.y*.5+.5);float rim=pow(1.-max(dot(n,v),0.),3.5)*(.35+.65*max(n.y+.3,0.));vec3 h=normalize(L1+v);float nh=max(dot(n,h),0.);' +
  'float sp=(pow(nh,90.)*.75+pow(nh,18.)*.18)*gl*sh*step(0.,dot(n,L1));vec3 c=a*(hemi*ao*.92+vec3(1.,.965,.91)*d*1.95*mix(.62,1.,ao)+vec3(.55,.68,.85)*f*.34*ao)+sp*vec3(1.,.97,.93)*ao+rim*vec3(.55,.66,.78)*.42*ao;' +
  'c=c*(1.+c*.16)/(1.+c*.62);return pow(c*.86,vec3(1./2.2));}';
const HSH = 'float hh(float n){return fract(sin(n*12.9898)*43758.5453);}float hv(vec3 p){vec3 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);float n=i.x+i.y*57.+i.z*113.;return mix(mix(mix(hh(n),hh(n+1.),f.x),mix(hh(n+57.),hh(n+58.),f.x),f.y),mix(mix(hh(n+113.),hh(n+114.),f.x),mix(hh(n+170.),hh(n+171.),f.x),f.y),f.z);}';
/* skin lets some red light through at the edge of a shadow and shines softly */
const SKL = HSH + 'vec3 skinLit(vec3 a,vec3 n,float ao,float gl){a=pow(a,vec3(2.2));vec3 v=normalize(eye-P);float sh=shadow(.0013),d=dot(n,L1);vec3 w=vec3(.46,.24,.17),df=max((vec3(d)+w)/(1.+w),vec3(0.))*mix(vec3(.34,.22,.19),vec3(1.),sh);float f=max(dot(n,L2),0.),rim=pow(1.-max(dot(n,v),0.),4.)*(.3+.7*max(n.y+.3,0.));vec3 hemi=mix(vec3(.36,.30,.28),vec3(.60,.64,.70),n.y*.5+.5),h=normalize(L1+v);float nh=max(dot(n,h),0.),sp=(pow(nh,34.)*.16+pow(nh,9.)*.07)*gl*sh*step(0.,d);vec3 c=a*(hemi*ao*.92+vec3(1.,.955,.89)*df*1.9*mix(.7,1.,ao)+vec3(.6,.66,.78)*f*.30*ao)+sp*vec3(1.,.96,.92)*ao+rim*vec3(.50,.55,.62)*.26*ao;c=c*(1.+c*.16)/(1.+c*.62);return pow(c*.86,vec3(1./2.2));}';
/* single hairs on a ribbon: how much of this pixel they cover, and their light */
const HRS = HSH + 'uniform vec3 HC,BC,RC;uniform float rt;float cover(float u,float t,float sd,float st,float ty,out float id){float q=(u*.5+.5)*st;id=floor(q)+sd*61.;float r1=hh(id),r2=hh(id+7.3);float f=fract(q)-.5+(r1-.5)*.35*sin(t*6.+r2*9.);float px=fwidth(q),w=.40*(1.-.5*t*t)*(.65+.35*r2);float a=1.-smoothstep(w-px*.6,w+px*.6,abs(f));a=mix(a,.93*(1.-.35*t*t),smoothstep(.45,1.2,px));a*=smoothstep(-.01,.03+.09*r2*step(ty,.5),t+.012*step(.5,ty));float L=ty<.5?.62+.38*r1:.8+.2*r1;return a*(1.-smoothstep(L-.05,L,t));}' +
  'vec3 hairLit(vec3 c,vec3 t,vec3 n,float ao,float r){c=pow(c,vec3(2.2));vec3 v=normalize(eye-P),h=normalize(L1+v);float sh=shadow(.0016),tl=dot(t,L1),kk=sqrt(max(1.-tl*tl,0.)),d=max((dot(n,L1)+.45)/1.45,0.)*(.35+.65*kk);float s1=dot(normalize(t+n*(.10+.10*(r-.5))),h),s2=dot(normalize(t-n*(.12+.16*(r-.5))),h);float p1=pow(sqrt(max(1.-s1*s1,0.)),110.),p2=pow(sqrt(max(1.-s2*s2,0.)),22.);float k=mix(.25,1.,sh)*max(dot(n,L1)+.25,0.);vec3 hemi=mix(vec3(.30,.29,.29),vec3(.60,.64,.70),n.y*.5+.5);vec3 o=c*(hemi*ao+vec3(1.,.965,.91)*d*2.05*mix(.3,1.,sh)*mix(.5,1.,ao)+vec3(.55,.62,.75)*max(dot(n,L2),0.)*.3)+(vec3(.16)*p1+c*1.1*p2)*k*ao;o=o*(1.+o*.16)/(1.+o*.62);return pow(o*.86,vec3(1./2.2));}';
const STR = 'float strand(float v){float w=fwidth(v),f=1.-smoothstep(1.,3.,w);return .5+f*(.27*sin(v)+.16*sin(v*2.17+1.3)+.10*sin(v*.43));}';
/* ---- small meshes for the gear ---- */
function lathe(pr, seg, flat) { const o = []; for (let i = 0; i < pr.length - 1; i++) { const [r0, y0] = pr[i], [r1, y1] = pr[i + 1], l = Math.hypot(r1 - r0, y1 - y0) || 1, nr = (y0 - y1) / l, ny = (r1 - r0) / l; for (let j = 0; j < seg; j++) { const a = j / seg * 2 * Math.PI, b = (j + 1) / seg * 2 * Math.PI, m = (a + b) / 2, v = (r, y, t) => { const u = flat ? m : t; o.push(r * Math.sin(t), y, r * Math.cos(t), nr * Math.sin(u), ny, nr * Math.cos(u)); }; v(r0, y0, a); v(r1, y1, a); v(r0, y0, b); v(r0, y0, b); v(r1, y1, a); v(r1, y1, b); } } return o; }
function param(fn, nu, nv) { const o = [], e = 1e-3, pt = (u, v) => { const p = fn(u, v), a = sub(fn(u + e, v), fn(u - e, v)), b = sub(fn(u, v + e), fn(u, v - e)); let n = cross(b, a); if (len(n) < 1e-12) n = p; n = norm(n); if (dot(n, fn.c ? sub(p, fn.c(u)) : p) < 0) n = mul(n, -1); return [...p, ...n]; };
  for (let j = 0; j < nv; j++) for (let i = 0; i < nu; i++) { const a = pt(i / nu, j / nv), b = pt((i + 1) / nu, j / nv), c = pt(i / nu, (j + 1) / nv), d = pt((i + 1) / nu, (j + 1) / nv); o.push(...a, ...c, ...b, ...b, ...c, ...d); } return o; }
const sg = (x, e) => Math.sign(x) * Math.pow(Math.abs(x), e);
const sup = (e) => (u, v) => { const a = u * 2 * Math.PI, b = (Math.min(1, Math.max(0, v)) - .5) * Math.PI, c = sg(Math.cos(b), e); return [c * sg(Math.sin(a), e), sg(Math.sin(b), e), c * sg(Math.cos(a), e)]; };
function rbox() { const o = [], b = .93, n = 7; for (let x = 0; x < 3; x++) for (const g of [-1, 1]) { const f = (s, t) => { const q = [0, 0, 0]; q[x] = g; q[(x + 1) % 3] = s; q[(x + 2) % 3] = t; const c = q.map((k) => Math.max(-b, Math.min(b, k))), d = norm(sub(q, c)); return [...add(c, mul(d, 1 - b)), ...d]; }, gr = [-1, -.975, -.95, -b, b, .95, .975, 1]; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) o.push(...f(gr[i], gr[j]), ...f(gr[i + 1], gr[j]), ...f(gr[i], gr[j + 1]), ...f(gr[i], gr[j + 1]), ...f(gr[i + 1], gr[j]), ...f(gr[i + 1], gr[j + 1])); } return o; }
const torus = (r) => { const f = (u, v) => { const a = u * 2 * Math.PI, b = v * 2 * Math.PI; return [Math.cos(a) * (1 + r * Math.cos(b)), Math.sin(a) * (1 + r * Math.cos(b)), r * Math.sin(b)]; }; f.c = (u) => [Math.cos(u * 2 * Math.PI), Math.sin(u * 2 * Math.PI), 0]; return f; };
const MESH = { ball: () => param(sup(1), 26, 16), box: rbox, pad: () => param(sup(.32), 40, 24), cyl: () => lathe([[0, 1], [.92, 1], [1, .94], [1, -.94], [.92, -1], [0, -1]], 30), hex: () => lathe([[0, 1], [.86, 1], [1, .82], [1, -.82], [.86, -1], [0, -1]], 6, true),
  plate: () => lathe([[0, .5], [.30, .5], [.32, .35], [.78, .35], [.82, 1], [.97, 1], [1, .8], [1, -.8], [.97, -1], [.82, -1], [.78, -.35], [.32, -.35], [.30, -.5], [0, -.5]], 40), tor: () => param(torus(.17), 28, 12),
  han: () => { const pth = (u) => { const a = (Math.max(-.06, Math.min(1.06, u)) * 1.16 - .08) * Math.PI, e = .52, c = Math.cos(a), s = Math.sin(a); return [-.068 * sg(c, e) * (s < 0 ? 1 + .5 * s : 1), -.088 + (s < 0 ? .19 : .088) * sg(s, s < 0 ? 1 : e), 0]; }; const f = (u, v) => { const c = pth(u), t = norm(sub(pth(u + .004), pth(u - .004))), n = [-t[1], t[0], 0], b = v * 2 * Math.PI, r = .0165; return add(c, add(mul(n, r * Math.cos(b)), [0, 0, r * Math.sin(b)])); }; f.c = pth; return param(f, 44, 14); },
  kb: () => { const pr = [[0, 1]]; for (let i = 1; i <= 34; i++) { const a = i / 34 * 2.45; pr.push([Math.pow(Math.sin(a), .92), Math.cos(a) > 0 ? Math.cos(a) * 1 : Math.cos(a) * 1.18]); } pr.push([0, pr[34][1]]); return lathe(pr, 44); } };
const M4 = (a, b) => { const o = new Float32Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3]; return o; };
const look = (eye, at) => { const z = norm(sub(eye, at)), x = norm(cross([0, 1, 0], z)), y = cross(z, x); return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]; };
const SMS = 1536;

/* Bones reach the skin as dual quaternions: where two bones share the skin it turns round the joint instead of shrinking towards it.
   skinOf gives the same points in plain JS for touch.js */
const quat = (m) => { const t = m[0] + m[4] + m[8]; let q; if (t > 0) q = [m[7] - m[5], m[2] - m[6], m[3] - m[1], 1 + t]; else if (m[0] > m[4] && m[0] > m[8]) q = [1 + m[0] - m[4] - m[8], m[1] + m[3], m[2] + m[6], m[7] - m[5]]; else if (m[4] > m[8]) q = [m[1] + m[3], 1 + m[4] - m[0] - m[8], m[5] + m[7], m[2] - m[6]]; else q = [m[2] + m[6], m[5] + m[7], 1 + m[8] - m[0] - m[4], m[3] - m[1]]; const l = 1 / Math.hypot(q[0], q[1], q[2], q[3]); return [q[0] * l, q[1] * l, q[2] * l, q[3] * l]; };
const duals = (S) => { const M = new Float32Array(B.bones.length * 8); B.bones.forEach((b, i) => { const m = S.R[b], q = quat(m), t = sub(S.P[b], mv(m, J[b])), c = cross(t, q); M.set([q[0], q[1], q[2], q[3], (c[0] + t[0] * q[3]) / 2, (c[1] + t[1] * q[3]) / 2, (c[2] + t[2] * q[3]) / 2, -dot(t, q) / 2], i * 8); }); return M; };
const skinOf = (M, b, w, p, K) => { const h = [0, 0, 0, 0, 0, 0, 0, 0], a = b[0] * 8, go = (h, o) => { const q = [h[o], h[o + 1], h[o + 2]], d = [h[o + 4], h[o + 5], h[o + 6]], qw = h[o + 3], c = add(cross(q, p), mul(p, qw)); return add(add(p, mul(cross(q, c), 2)), mul(add(sub(mul(d, qw), mul(q, h[o + 7])), cross(q, d)), 2)); }; let s = [0, 0, 0];
  for (let k = 0; k < 3; k++) if (w[k]) { const o = b[k] * 8, g = M[a] * M[o] + M[a + 1] * M[o + 1] + M[a + 2] * M[o + 2] + M[a + 3] * M[o + 3] < 0 ? -w[k] : w[k]; for (let i = 0; i < 8; i++) h[i] += M[o + i] * g; if (K) s = add(s, mul(go(M, o), w[k])); } const l = 1 / Math.hypot(h[0], h[1], h[2], h[3]), r = go(h.map((x) => x * l), 0); return K ? mix(r, s, K) : r; };

/* The skin and the muscles are shared out again between the bones: along the upper arm and the forearm, so that a turn is spread and not wrung,
   between the collarbone and the shoulder blade, and over the hip. bin.K: how far a point moves in a straight line between its two ends
   (chest, back and armpit are stretched like a tent) and not round the joint. Works once at load. */
const rig = (bin) => { const span = (a, b, v) => Math.max(0, Math.min(1, (v - a) / (b - a))), sm = (a, b, v) => { const t = span(a, b, v); return t * t * (3 - 2 * t); }, K = bin.K = new Uint8Array(B.nv), GN = B.groups, root = BI.root, NB = B.bones.length, W = new Float64Array(NB);
  const SIDE = {}; for (const s of ['R', 'L']) { const b = (n) => BI[n + s], a = J['uarm' + s]; SIDE[s] = { CL: b('clav'), SC: b('scap'), D: b('dlt'), U: b('uarm'), U1: b('uarm1'), U2: b('uarm2'), F: b('farm'), F1: b('farm1'), T: b('ftw'), TH: b('thigh'), a, d: norm(sub(J['farm' + s], a)) }; }
  const TENT = { pecs: 1, lats: 1, serr: 1, traps: 1, rhomb: 1, neck: 1, scap: 1 }, HIPS = { quads: 1, hams: 1, gmax: 1, gmed: 1, add: 1, hipf: 1, tendon: 1, under: 1 };
  for (let i = 0; i < B.nv; i++) { const o = i * 20, g = GN[bin[o + 11] >> 1], p = [0, 1, 2].map((k) => B.lo[k] + (bin[o + k * 2] + bin[o + k * 2 + 1] * 256) / 65535 * (B.hi[k] - B.lo[k])), s = p[0] < 0 ? 'R' : 'L', x = Math.abs(p[0]), z = p[2]; 
    const move = (k, m) => { const v = Math.max(0, Math.min(65535, bin[o + k * 2] + bin[o + k * 2 + 1] * 256 + Math.round(m / (B.hi[k] - B.lo[k]) * 65535))); bin[o + k * 2] = v & 255; bin[o + k * 2 + 1] = v >> 8; };
    /* the lower edge of the head lies close to the neck, the lining of the neck a little deeper */
    if (g === 'head' && p[1] < 1.54) { const m = .11 * sm(1.535, 1.495, p[1] + .2 * Math.min(z, 0)) * sm(.05, .0, z); move(0, -p[0] * m); move(2, (-.035 - z) * m); }
    if (g === 'under' && p[1] > 1.40) { const m = .16 * sm(1.40, 1.44, p[1]) * sm(.02, .04, x); move(0, -p[0] * m); move(2, (-.035 - z) * m); }
    if (g === 'skin') K[i] = 255; if (g === 'skin' || g === 'head' || p[1] < .30) continue;
    const use = []; for (let k = 0; k < 3; k++) if (bin[o + 16 + k]) { const b = bin[o + 12 + k]; if (!W[b]) use.push(b); W[b] += bin[o + 16 + k] / 255; } const give = (b, w) => { if (w > 0 && !use.includes(b)) use.push(b); W[b] = w; };
    const { CL, SC, D, U, U1, U2, F, F1, T, TH, a, d } = SIDE[s];
    if (g === 'serr') { give(BI.chest, W[BI.chest] + W[D] + W[U] + W[CL] * .65); W[CL] *= .35; W[D] = W[U] = 0; } /* holds the ribs and the blade, not the arm */
    const up = W[D] + W[U]; /* the lining between the buttocks lies deeper, so that it stays hidden when the hips bend */
    if (g === 'under' && x < .08 && p[1] > .76 && p[1] < .97 && z < -.02) move(2, .014 * sm(.08, .05, x) * sm(.76, .80, p[1]) * sm(.97, .92, p[1]) * sm(-.02, -.05, z));
    if (g === 'delts') { /* from the blade and the collarbone (0) to where it holds the arm bone (1), measured along its strands */
      const t = 1 - span(.012, .155, len(sub(p, add(a, [p[0] < 0 ? -.043 : .043, -.128, -.012])))), all = up + W[CL]; for (const b of [CL, D, U1, U2, U]) give(b, 0); const m = 1.1 * t * (1 - t); give(CL, all * (1 - t) * (1 - m)); give(D, all * m); give(U2, all * t * (1 - m)); }
    else if (up > 0 && g === 'scap') { give(D, 0); give(U, 0); give(U1, up); }
    else if (up > 0) { const y = dot(sub(p, a), d), A = g === 'biceps' || g === 'triceps' ? ARM : TARM, q = span(A[0], A[1], y) + span(A[1], A[2], y) + span(A[2], A[3], y), n = Math.min(2, Math.floor(q)), N = [D, U1, U2, U]; give(D, 0); give(U, 0); give(N[n], up * (1 - q + n)); give(N[n + 1], up * (q - n)); }
    if (W[CL] > 0 && g !== 'serr' && g !== 'pecs') { const c = g === 'bone' ? sm(.09, .15, x) : g === 'scap' || g === 'biceps' || g === 'triceps' ? 1 : g === 'delts' ? sm(.02, -.01, z) : g === 'traps' ? sm(.05, .13, x) * sm(.02, -.02, z) : g === 'rhomb' ? sm(.04, .08, x) : sm(0, -.05, z) * sm(1.28, 1.34, p[1]); give(SC, W[CL] * c); W[CL] *= 1 - c; }
    const fa = W[F] + W[T]; if (fa > 0) { const q = W[T] / fa * 2, n = Math.min(1, Math.floor(q)), N = [F, F1, T]; give(F, 0); give(T, 0); give(N[n], fa * (1 - q + n)); give(N[n + 1], fa * (q - n)); }
    if (HIPS[g] && p[1] > .70 && p[1] < 1.08 && W[root] + W[BI.lum] + W[TH] > .98) { const n = [p[0] < 0 ? -.33 : .33, -.944, 0], h = dot(sub(p, J['thigh' + s]), n), t = g === 'hams' ? sm(-.03, .06, h) : sm(-HIP, HIP, h), c = g === 'under' ? 0 : 1, t0 = W[TH], t1 = mix(t0, t, c), r = 1 - t0; if (r > .01) { for (const b of use) if (b !== TH) W[b] *= (1 - t1) / r; } else give(root, 1 - t1); give(TH, t1); K[i] = 255 * (g === 'hams' || g === 'add' ? 1 : HK) * (1 - span(.09, .13, Math.abs(h)));
      /* parts that lie hidden while standing come out when the hip bends: do not leave them black */
      if (g !== 'under') bin[o + 15] = Math.max(bin[o + 15], 190); }
    if (g === 'delts') K[i] = 255; if (TENT[g]) K[i] = 255 * TENT[g]; else if (g === 'under' && p[1] > 1.08) K[i] = 255;
    /* knee, elbow and wrist keep their depth, so that kneecap, elbow and heel of the hand stay on the mat */
    if ((up > 0 && fa > 0) || (fa > 0 && W[BI['hand' + s]] > 0) || (W[TH] > 0 && W[BI['shank' + s]] > 0)) K[i] = 255;
    use.sort((a, b) => W[b] - W[a]); const t = use.slice(0, 3), sum = t.reduce((v, b) => v + W[b], 0); let left = 255; for (let k = 2; k >= 0; k--) { const w = k ? (k < t.length ? Math.round(W[t[k]] / sum * 255) : 0) : left; left -= w; bin[o + 12 + k] = k < t.length ? t[k] : t[0]; bin[o + 16 + k] = w; } for (const b of use) W[b] = 0; }
  return bin; };
const ARM = [.005, .06, .12, .20], TARM = [.03, .12, .18, .245], HIP = .085, HK = .4;

const place = (ex, p, w, props) => { const o = ex.pose(p, w, props); if (ex.dy) { const n = ex.dy.length - 1, x = Math.max(0, Math.min(1, p)) * n, i = Math.min(n - 1, Math.floor(x)), z = x - i, a = ex.dy[i], b = ex.dy[i + 1]; shift(o, [a[0] + (b[0] - a[0]) * z, a[1] + (b[1] - a[1]) * z, 0]); } if (!ex.bal) return o; const T = balance(ex), x = Math.max(0, Math.min(1, p)) * NB, i = Math.min(NB - 1, Math.floor(x)); shift(o, mix(T[i], T[i + 1], x - i)); if (ex.line && w > .01) shift(o, [0, ex.line[1] - ex.line[0](solve(o, ex))[2], 0]); return o; };

/* time -> moment of the movement. tempo = [down, hold, up, rest] seconds; tm = how far along at even steps of time, worked out from the weight of every body part (retime.js, written to bt.js) */
const smooth = (x) => x * x * x * (10 + x * (6 * x - 15)), along = (e, k, x) => { const t = e.tm && (e.tm[k] || e.tm[0]); if (!t) return smooth(x); const n = t.length - 1, a = Math.max(0, Math.min(1, x)) * n, i = Math.min(n - 1, Math.floor(a)), f = a - i, g = (j) => j < 0 ? -t[-j] : j > n ? 2 - t[2 * n - j] : t[j], p0 = g(i - 1), p1 = g(i), p2 = g(i + 1), p3 = g(i + 2); return p1 + .5 * f * (p2 - p0 + f * (2 * p0 - 5 * p1 + 4 * p2 - p3 + f * (3 * (p1 - p2) + p3 - p0))); };
const phaseAt = (e, t) => { const T = e.tempo, s = T[0] + T[1] + T[2] + T[3]; if (e.cycle) { const x = t / s; return e.tm ? along(e, 0, x) : x; } if (t < T[0]) return along(e, 0, t / T[0]); t -= T[0]; if (t < T[1]) return 1; t -= T[1]; return t < T[2] ? along(e, 1, 1 - t / T[2]) : 0; };
/* am = effort of every muscle over one repetition, 0..f at even steps of time, from the forces in the joints (muscles.js) */
const effort = (e, x) => { const o = {}; for (const k in e.am) { const s = e.am[k], n = s.length, a = ((x % 1) + 1) % 1 * n, i = Math.floor(a), v = (parseInt(s[i], 16) * (1 - a + i) + parseInt(s[(i + 1) % n], 16) * (a - i)) / 15; if (/[RL]$/.test(k)) o[k] = v; else o[k + 'R'] = o[k + 'L'] = v; } return o; };
/* the moment in time when a still picture of p is taken: on the way back up, where the muscles work hardest */
const whenIs = (e, p) => { if (e.cycle) return p; const T = e.tempo, s = T[0] + T[1] + T[2] + T[3]; let b = 0, d = 9; for (let i = 0; i <= 40; i++) { const t = T[0] + T[1] + i / 40 * T[2], q = Math.abs(phaseAt(e, t) - p); if (q < d) { d = q; b = t; } } return b / s; };
/* muscle, bone, middle of its belly from the joint (right side is mirrored), how much of it is free to move */
const SOFT = [['quads', 'thigh', [0, -.20, .05], 1], ['hams', 'thigh', [0, -.22, -.05], 1], ['calf', 'shank', [0, -.12, -.05], 1], ['soleus', 'shank', [0, -.18, -.04], .5], ['gmax', 'root', [.09, -.05, -.10], 1], ['pecs', 'chest', [.09, .14, .10], .7], ['abs', 'lum', [0, .06, .11], .6], ['biceps', 'uarm', [0, -.15, .03], .6], ['triceps', 'uarm', [0, -.14, -.03], .7], ['delts', 'uarm', [0, -.05, 0], .5], ['lats', 'chest', [.12, 0, -.08], .5]];
const belly = (S, b, v, s) => { const n = S.P[b + s] ? b + s : b; return add(S.P[n], mv(S.R[n], [s === 'R' ? -v[0] : v[0], v[1], v[2]])); };
const SLOT = ['ex', 'pts', 'fit', 'lit', 'lv', 'yaw', 'cur', 'drag', 'tilt', 'zoom', 't0', 'soft', 'cb', 'mx', 'wmix', 'wrong', 'held', 'tq', 'du', 'wt', 'hs'];
class Figure {
  constructor(canvas) {
    this.c = canvas; this.yaw = -40; this.drag = 0; this.cur = -40; this.tilt = 0; this.zoom = 1; this.ex = null; this.wrong = false; this.t0 = performance.now(); this.wmix = 0; this.mx = 1; this.q = 1; this.ft = [];
    const gl = this.gl = canvas.getContext('webgl2', { antialias: true, alpha: false, preserveDrawingBuffer: true, powerPreference: 'high-performance' }); if (!gl) return;
    const N = B.bones.length, NV = Math.ceil(B.groups.length / 2);
    const prog = (v, f) => { const p = gl.createProgram(); [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]].forEach(([t, s]) => { const o = gl.createShader(t); gl.shaderSource(o, '#version 300 es\n' + s); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(o)); gl.attachShader(p, o); }); gl.linkProgram(p); const u = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); for (let i = 0; i < n; i++) { const nm = gl.getActiveUniform(p, i).name.replace('[0]', ''); u[nm] = gl.getUniformLocation(p, nm); } return { p, u }; };
    this.mk = prog; const skin = 'layout(location=0)in vec3 p;layout(location=1)in float f;layout(location=2)in vec3 n;layout(location=3)in vec4 b;layout(location=4)in vec4 w;layout(location=5)in vec4 c;uniform vec4 M[' + N * 2 + '];uniform vec3 lo,sz;uniform float pulse,FL;layout(location=6)in float gi;layout(location=8)in vec4 hs;uniform vec3 CR;uniform vec4 BU[' + B.groups.length * 2 + '];' +
      'float bulge(){int g=int(gi+.5);float s=sin(clamp(w.w,0.,1.)*3.14159);return BU[g].w*s*sqrt(s+.0001);}layout(location=7)in float ks;vec3 tr(vec4 a,vec4 b){return 2.*(a.w*b.xyz-b.w*a.xyz+cross(a.xyz,b.xyz));}vec3 qr(vec4 q,vec3 v){return v+2.*cross(q.xyz,cross(q.xyz,v)+q.w*v);}void sk(out vec3 r,out vec3 m){vec3 q=lo+p*sz+n*bulge();float cr=gi-CR.x;q.y+=(abs(cr-.5)<.75?(cr<.5?CR.y:CR.z):0.)*w.w*w.w;int i=int(b.x+.5)*2,j=int(b.y+.5)*2,k=int(b.z+.5)*2;vec4 a=M[i],d=M[j],e=M[k];float y=dot(a,d)<0.?-w.y:w.y,z=dot(a,e)<0.?-w.z:w.z;vec4 h=a*w.x+d*y+e*z,g=M[i+1]*w.x+M[j+1]*y+M[k+1]*z;float l=1./length(h);h*=l;g*=l;r=qr(h,q)+tr(h,g);if(ks>0.)r=mix(r,(qr(a,q)+tr(a,M[i+1]))*w.x+(qr(d,q)+tr(d,M[j+1]))*w.y+(qr(e,q)+tr(e,M[k+1]))*w.z,ks);r+=BU[int(gi+.5)].xyz*sin(clamp(w.w,0.,1.)*3.14159);m=normalize(qr(h,n));if(FL>0.)r.y=max(r.y,FL);}';
    const pskin = 'layout(location=0)in vec3 p;layout(location=1)in vec3 n;uniform vec4 X,Y,Z;void sk(out vec3 r,out vec3 m){vec4 q=vec4(p,1.);r=vec3(dot(X,q),dot(Y,q),dot(Z,q));mat3 a=mat3(X.x,Y.x,Z.x,X.y,Y.y,Z.y,X.z,Y.z,Z.z);m=normalize(a*(n/vec3(dot(a[0],a[0]),dot(a[1],a[1]),dot(a[2],a[2]))));}';
    const dep = 'uniform mat4 LP;uniform float MX;', nof = 'precision mediump float;void main(){}';
    this.body = prog(skin + VCOM + 'out vec4 K;out vec3 F;out vec3 R0;flat out float HK;void main(){vec3 r,m;sk(r,m);R0=hs.xyz;HK=hs.w;K=c;F=vec3(f*.35,w.w,b.w/255.);fin(r,m);}',
      FCOM + STR + SKL + 'in vec4 K;in vec3 F;in vec3 R0;flat in float HK;uniform float pulse;uniform vec3 TC;void main(){vec3 n=normalize(N);float mus=step(.0002,F.x);bool cut=K.a<.1||mus*dot(n,normalize(eye-P))<-.12;float ph=F.x*820.+sin(F.y*11.+F.x*70.)*1.1;float fw=fwidth(ph);float fade=mus*(1.-smoothstep(1.5,3.1,fw));float h=sin(ph)+.45*sin(ph*2.3+F.y*5.)*(1.-smoothstep(.7,1.5,fw));' +
      'vec3 a=dFdx(P),b=dFdy(P),r1=cross(b,n),r2=cross(n,a);float det=dot(a,r1);n=normalize(abs(det)*n-sign(det)*(dFdx(h)*r1+dFdy(h)*r2)*.00052*fade);' +
      'float act=max(K.a-.5,0.)*2.;float ao=clamp(pow(F.z,.8)*1.08,0.,1.);vec3 col=K.rgb*(1.-.09*fade*(h*.5+.5))*mix(1.,.80+.20*ao,mus);col=mix(col,col*(.86+.22*pulse),act);vec3 o=lit(col,n,ao,mix(.16,.52,mus),mix(.15,.28,mus));if(cut)discard;o+=pow(K.rgb,vec3(2.2))*act*pulse*.07;if(HK>1.5){float x=abs(R0.x),y=R0.y,ff=smoothstep(-.03,.02,R0.z),nk=1.33-.03*ff-.02*ff*(1.-smoothstep(0.,.035,x))-.9*max(0.,x-.112),a1=nk-y,b1=.021-abs(x-.08-.012*(1.-ff)),h1=max(0.,.02-abs(a1-b1))/.02,cs=min(y-1.135,max(a1,b1)+h1*h1*.005);float w=fwidth(cs),k=smoothstep(-w,w,cs);if(k>0.){vec3 cc=mix(TC,K.rgb,act*.45);cc=mix(vec3(1.,.79,.16),cc,smoothstep(.0055,.0055+w,y-1.135));o=mix(o,lit(cc,normalize(N),max(ao,.72),.10,.30),k);}}else if(HK>.5){o=skinLit(K.rgb,normalize(N),max(ao,.6),.6);}O=vec4(o,1.);}');
    this.heads(prog, dep);
    this.bodyS = prog(skin + dep + 'out float A;void main(){vec3 r,m;sk(r,m);r.x*=MX;A=c.a;gl_Position=LP*vec4(r,1.);}', 'precision mediump float;in float A;void main(){if(A<.1)discard;}');
    this.prim = prog(pskin + VCOM + 'void main(){vec3 r,m;sk(r,m);fin(r,m);}', FCOM + 'uniform vec3 K;uniform float G;void main(){vec3 n=normalize(N);float ao=clamp(.45+P.y*6.,.45,1.);O=vec4(lit(K,n,ao,G,.1),1.);}');
    this.primS = prog(pskin + dep + 'void main(){vec3 r,m;sk(r,m);r.x*=MX;gl_Position=LP*vec4(r,1.);}', nof);
    this.bg = prog('out vec2 T;void main(){vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));T=p;gl_Position=vec4(p*2.-1.,.9999,1.);}', 'precision highp float;in vec2 T;out vec4 O;uniform vec3 a,b;void main(){float v=length((T-vec2(.5,.62))*vec2(.9,1.));O=vec4(mix(a,b,smoothstep(.05,.85,v)),1.);}');
    this.floor = prog('uniform vec3 at;' + VCOM + 'out vec2 T;void main(){vec2 p=vec2(float(gl_VertexID&1),float(gl_VertexID>>1))*2.-1.;T=p*2.4;vec3 w=vec3(at.x+p.x*2.4,0.,at.z+p.y*2.4);fin(w,vec3(0.,1.,0.));}',
      FCOM + 'in vec2 T;uniform float rad;float hs(vec2 p){return fract(sin(dot(p,vec2(41.3,289.1)))*43758.5);}float ns(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(hs(i),hs(i+vec2(1,0)),f.x),mix(hs(i+vec2(0,1)),hs(i+1.),f.x),f.y);}' +
      'void main(){float d=length(T);float s=0.;vec3 q=Q.xyz/Q.w*.5+.5;for(int i=-2;i<=2;i++)for(int j=-2;j<=2;j++)s+=SH<.5?1.:texture(SM,vec3(q.xy+vec2(float(i),float(j))*.0019,q.z-.001));s/=25.;float e=(ns(T*1.5+7.)+.5*ns(T*3.1))*7.;float w=fwidth(e);float ln=(1.-smoothstep(w*.6,w*1.7,abs(fract(e)-.5)))*.55;float f=1.-smoothstep(rad*.55,rad*1.5,d);' +
      'vec3 c=mix(vec3(1.),vec3(.09,.16,.24),step(.001,1.-s));float a=(1.-s)*.42;O=vec4(mix(vec3(1.),vec3(.09,.16,.24),a/max(a+ln*.55*s,.001)),(a+ln*.55*s)*f);}');
    const bin = rig(Uint8Array.from(atob(B.data), (c) => c.charCodeAt(0))), nv = B.nv, buf = (t, d) => { const b = gl.createBuffer(); gl.bindBuffer(t, b); gl.bufferData(t, d, gl.STATIC_DRAW); return b; };
    const at = (i, n, t, nm, st, o) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, t, nm, st, o); };
    this.va = gl.createVertexArray(); gl.bindVertexArray(this.va); buf(gl.ARRAY_BUFFER, bin.subarray(0, nv * 20)); at(0, 3, gl.UNSIGNED_SHORT, true, 20, 0); at(1, 1, gl.UNSIGNED_SHORT, true, 20, 6); at(2, 3, gl.BYTE, true, 20, 8); at(3, 4, gl.UNSIGNED_BYTE, false, 20, 12); at(4, 4, gl.UNSIGNED_BYTE, true, 20, 16); at(6, 1, gl.UNSIGNED_BYTE, false, 20, 11); buf(gl.ARRAY_BUFFER, bin.K); at(7, 1, gl.UNSIGNED_BYTE, true, 1, 0); this.bin = bin; this.lb = [0, 1, 2].map(() => gl.createBuffer()); this.vb0 = null; { const b0 = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b0); gl.bufferData(gl.ARRAY_BUFFER, bin.subarray(0, nv * 20), gl.STATIC_DRAW); this.vb0 = b0; }
    this.col = new Uint8Array(nv * 4); this.cb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, this.cb); gl.bufferData(gl.ARRAY_BUFFER, this.col, gl.DYNAMIC_DRAW); at(5, 4, gl.UNSIGNED_BYTE, true, 4, 0); buf(gl.ELEMENT_ARRAY_BUFFER, bin.subarray(nv * 20));
    this.grp = new Uint8Array(nv); for (let i = 0; i < nv; i++) this.grp[i] = bin[i * 20 + 11];
    const all = []; this.rg = {}; let n0 = 0; for (const k in MESH) { const d = MESH[k](); this.rg[k] = [n0, d.length / 6]; n0 += d.length / 6; for (const x of d) all.push(x); }
    this.vp = gl.createVertexArray(); gl.bindVertexArray(this.vp); buf(gl.ARRAY_BUFFER, new Float32Array(all)); at(0, 3, gl.FLOAT, false, 24, 0); at(1, 3, gl.FLOAT, false, 24, 12); this.v0 = gl.createVertexArray(); gl.bindVertexArray(null);
    this.st = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, this.st); gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, SMS, SMS); [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE], [gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE], [gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL]].forEach(([a, b]) => gl.texParameteri(gl.TEXTURE_2D, a, b));
    this.fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, this.fb); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.st, 0); gl.drawBuffers([gl.NONE]); this.sh = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE; gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.enable(gl.DEPTH_TEST);
    /* one finger turns (or flips the page when lock is on); two fingers turn, twist and zoom */
    const pt = new Map(); let pd = 0, pa = null; const again = () => { if (this.still) this.draw(); };
    canvas.addEventListener('pointerdown', (e) => { this.held = true; pt.set(e.pointerId, [e.clientX, e.clientY]); pd = 0; pa = null; try { canvas.setPointerCapture(e.pointerId); } catch (_) { } });
    canvas.addEventListener('pointermove', (e) => { const o = pt.get(e.pointerId); if (!o) return; const n = [e.clientX, e.clientY]; pt.set(e.pointerId, n); if (pt.size === 1) { if (this.lock) return; this.drag += (n[0] - o[0]) * .6; this.tilt = Math.max(-.22, Math.min(.75, this.tilt + (n[1] - o[1]) * .004)); } else { const [a, b] = [...pt.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); if (pd) this.zoom = Math.max(.8, Math.min(3.2, this.zoom * d / pd)); pd = d; const an = Math.atan2(b[1] - a[1], b[0] - a[0]) * 57.3; if (pa !== null) { const t = ((an - pa + 540) % 360) - 180; this.drag += (n[0] - o[0]) * .5 - t * 1.1; this.tilt = Math.max(-.22, Math.min(.75, this.tilt + (n[1] - o[1]) * .002)); } pa = an; } again(); });
    const up = (e) => { pt.delete(e.pointerId); pd = 0; pa = null; }; canvas.addEventListener('pointerup', up); canvas.addEventListener('pointercancel', up);
    canvas.addEventListener('wheel', (e) => { this.zoom = Math.max(1, Math.min(3.2, this.zoom * Math.exp(-e.deltaY * .001))); e.preventDefault(); again(); }, { passive: false }); canvas.addEventListener('dblclick', () => { this.zoom = this.zoom > 1.2 ? 1 : 2; again(); });
    canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); this.dead = true; });
  }
  /* programs for the head, for hair that sits on it and for hair that hangs */
  heads(prog, dep) {
    const rig = 'uniform vec4 X,Y,Z;vec3 pt(vec3 p){vec4 q=vec4(p,1.);return vec3(dot(X,q),dot(Y,q),dot(Z,q));}vec3 vc(vec3 v){return vec3(dot(X.xyz,v),dot(Y.xyz,v),dot(Z.xyz,v));}';
    const hv = 'layout(location=0)in vec3 p;layout(location=1)in vec3 n;layout(location=2)in vec4 a;layout(location=3)in vec4 b;' + rig;
    this.headP = prog(hv + VCOM + 'out vec4 A;out vec4 E;out vec3 R0;flat out float KD;void main(){A=a;E=b;R0=p;KD=b.w;fin(pt(p),vc(n));}', FCOM + SKL + 'in vec4 A;in vec4 E;in vec3 R0;flat in float KD;uniform vec3 SK,HC,BC,EC;uniform vec3 RC;uniform float bl,sc,rt;void main(){vec3 n=normalize(N);' +
      'if(KD>2.5){vec3 c=vec3(.085,.10,.165);if(KD>3.5){vec2 q=min(A.xy,1.-A.xy)*vec2(2.4,1.);c=q.x<.10||q.y<.10?vec3(.93,.66,.18):q.x<.16||q.y<.16?vec3(.10,.11,.17):vec3(.80,.62,.36);}else if(E.y<.5){float s=abs(fract(A.x*6.+.5)-.5)/6.;c*=mix(.62,1.,smoothstep(.0012,.0030,s+step(A.y,.001)));c*=.92+.12*sin(gl_FragCoord.x*0.+R0.y*2600.)*(1.-smoothstep(.8,2.,fwidth(R0.y*2600.)));}else c*=.55;{vec3 a0=pow(c,vec3(2.2));float d0=max((dot(n,L1)+.25)/1.25,0.)*mix(.25,1.,shadow(.0014));vec3 o0=a0*(mix(vec3(.34),vec3(.62,.66,.74),n.y*.5+.5)+vec3(1.,.965,.91)*d0*2.)+pow(1.-max(dot(n,normalize(eye-P)),0.),4.)*.02;o0=o0*(1.+o0*.16)/(1.+o0*.62);O=vec4(pow(o0*.86,vec3(1./2.2)),1.);}return;}' +
      'if(KD>1.5){float d=length(A.xy),w=fwidth(d)+.01,an=atan(A.y,A.x);vec3 sc0=vec3(.90,.875,.855);sc0=mix(sc0,vec3(.86,.62,.58),smoothstep(.62,1.,abs(A.x))*.6);vec3 ir=EC*.86*(.70+.50*smoothstep(.14,.34,d))*(.82+.36*hv(vec3(an*9.,d*14.,1.)));ir*=1.-.72*smoothstep(.31,.415,d);vec3 c=mix(ir,sc0,smoothstep(.41-w,.41+w,d));c=mix(vec3(.02),c,smoothstep(.165-w,.165+w,d));if(A.z<0.)c=sc0;float ao=1.-.66*smoothstep(-.05,.42,A.y)-.25*smoothstep(.30,.60,-A.y);vec3 o=lit(c,n,ao,.05,.3)*mix(.72,1.,ao);float g=1.-smoothstep(.035,.075,length(A.xy-vec2(-.15,.17)));O=vec4(mix(o,vec3(1.),g*.88),1.);return;}' +
      'vec3 c=SK;float ns=hv(R0*vec3(95.));c*=.965+.07*ns;c=mix(c,c*vec3(1.05,.80,.76),E.x*.62);c=mix(c,c*vec3(.86,.76,.76),E.y*.38);c=mix(c,c*vec3(1.02,.88,.85),E.z*.5);' +
      'float lp=smoothstep(-.0007,.0011,A.x);vec3 lc=mix(SK*vec3(.90,.56,.54),vec3(.70,.33,.33),.45);c=mix(c,lc*(.94+.12*hv(R0*vec3(900.,120.,300.))),lp*.88);' +
      'c=mix(c,mix(HC,RC,rt)*.75+c*.10,.30*smoothstep(-.0004,.0016,A.y));float h=smoothstep(-.0015,.0075,A.z+(ns-.5)*.004);c=mix(c,mix(HC*.62,RC*.85,rt*.8)+SK*.06,h*sc);float bd=smoothstep(-.0005,.0065,A.w+(ns-.5)*.003);c=mix(c,BC*.72+SK*.10,bd*bl);' +
      'float ao=1.-.30*E.y-.18*E.z;vec3 b=vec3(hv(R0*1500.),hv(R0*1500.+31.),hv(R0*1500.+77.))-.5;n=normalize(n+b*.07*(1.-smoothstep(.4,1.2,fwidth(R0.y*1500.))));vec3 o=skinLit(c,n,ao,mix(.85,1.5,lp)*(1.-.8*max(h*sc,bd*bl)));O=vec4(o,1.);}');
    this.headS = prog(hv + dep + 'void main(){vec3 r=pt(p);r.x*=MX;gl_Position=LP*vec4(r,1.);}', 'precision mediump float;void main(){}');
    const cf = 'in vec3 T;in float U;in float tt;flat in vec4 C;flat in float CO;', cv = 'out vec3 T;out float U;out float tt;flat out vec4 C;flat out float CO;';
    const st = 'layout(location=0)in vec3 p;layout(location=1)in vec3 tg;layout(location=2)in vec3 n;layout(location=3)in vec2 ut;layout(location=4)in vec4 c;' + rig + 'vec3 pos(out vec3 t,out vec3 o){t=normalize(vc(tg));o=normalize(vc(n));return pt(p);}', stE = 'U=ut.x;tt=ut.y;C=vec4(c.xyz,ut.y);CO=c.w;';
    const dy = 'layout(location=0)in vec3 g;layout(location=1)in vec3 w;layout(location=2)in vec3 of;layout(location=3)in vec2 ut;layout(location=4)in vec4 c;uniform highp sampler2D RT;uniform float NP,mode,wv,ln;uniform vec3 hc,HE;' + rig +
      'void row(float r,float t,out vec3 p,out vec3 d){float x=clamp(t,0.,1.)*(NP-1.);float i=min(floor(x),NP-2.),f=x-i;int y=int(r+.5),k=int(i);vec3 a=texelFetch(RT,ivec2(max(k-1,0),y),0).xyz,b=texelFetch(RT,ivec2(k,y),0).xyz,e=texelFetch(RT,ivec2(k+1,y),0).xyz,h=texelFetch(RT,ivec2(min(k+2,int(NP)-1),y),0).xyz;p=b+.5*f*(e-a+f*(2.*a-5.*b+4.*e-h+f*(3.*(b-e)+h-a)));d=.5*(e-a)+f*(2.*a-5.*b+4.*e-h)+1.5*f*f*(3.*(b-e)+h-a);}' +
      'vec3 pos(out vec3 t,out vec3 o){vec3 p=vec3(0.),d=vec3(0.),q,e;row(g.x,ut.y,q,e);p+=q*w.x;d+=e*w.x;if(w.y>0.){row(g.y,ut.y,q,e);p+=q*w.y;d+=e*w.y;}if(w.z>0.){row(g.z,ut.y,q,e);p+=q*w.z;d+=e*w.z;}t=normalize(d+vec3(0.,-1e-5,0.));vec3 hw=pt(hc);o=normalize(p-hw);o=normalize(o-t*dot(o,t)+vec3(1e-4));vec3 s=cross(t,o);float T0=ut.y,ph=of.z*6.283;' +
      'if(mode<.5){p+=vc(of)*(1.-.85*smoothstep(.05,.45,T0)*step(.2,ln));p+=(s*(c.x-.5)+o*(fract(c.x*7.)-.3))*.012*T0;}else{float k=mode>1.5?1.:mix(.75,1.25,smoothstep(0.,.3,T0))*(1.-.60*smoothstep(.45,1.,T0));p+=(s*of.x+o*of.y)*k;}' +
      'if(wv>.5&&mode<1.5){float a=(wv>1.5?.0085:.0050)*smoothstep(.04,.30,T0),fq=ln*(wv>1.5?100.:44.),z=T0*fq+g.x*1.9+(c.x-.5)*.9;p+=s*a*sin(z)+o*a*(wv>1.5?cos(z):.35*cos(z));t=normalize(t+(s*cos(z)-o*(wv>1.5?sin(z):0.))*a*fq/max(ln,.05)*.6);}' +
      'if(mode<.5){vec3 r=p-hw,l=vec3(dot(vec3(X.x,Y.x,Z.x),r),dot(vec3(X.y,Y.y,Z.y),r),dot(vec3(X.z,Y.z,Z.z),r));vec3 E=HE;if(l.y<-.03)E.x*=.86;float m=length(l/E),k=1.+.10*fract(c.x*3.7)*smoothstep(0.,.1,T0);if(m<k)p=hw+r*(k/max(m,.2));}return p;}';
    const dyE = 'U=ut.x;tt=c.w;C=vec4(c.x,c.y,mode<.5?.35+.65*fract(c.x*3.7):.45+.55*clamp(length(of.xy)/.008,0.,1.),ut.y);CO=0.;';
    const wide = 'if(CW>0.){vec3 sd=normalize(cross(t,mix(o,normalize(eye-r),.55)));r+=sd*ut.x*CW_*.5;}';
    const col = 'vec3 c=CO<.5?HC:CO<1.5?BC:CO<2.5?mix(HC*.62,RC*.92,rt)+vec3(.01):mix(vec3(.06,.045,.04),HC*.45,.35);float r=hh(id+3.1);c*=.74+.52*r;if(CO<.5)c=mix(RC*(.8+.4*r),c,mix(1.,smoothstep(.0,.16,C.w+.10*(r-.5)),rt));float ao=mix(.42,1.,C.z);if(CO<.5)ao*=mix(.72,1.,smoothstep(0.,.16,C.w));vec3 n=normalize(N);O=vec4(hairLit(c,normalize(T),n,ao,r),a);';
    const fs = FCOM + HRS + cf + 'void main(){float id;float a=cover(U,tt,C.x,C.y,CO,id);if(a<.04)discard;' + col + '}', fd = 'precision highp float;' + HSH + cf + 'float cover(float u,float t,float sd,float st){float q=(u*.5+.5)*st,id=floor(q)+sd*61.;return 1.-smoothstep(.30,.42,abs(fract(q)-.5))-step(.62+.38*hh(id),t);}void main(){if(cover(U,tt,C.x,C.y)<.5)discard;}';
    this.cardP = prog(st + VCOM + cv + 'void main(){vec3 t,o,r=pos(t,o);T=vec3(t.x*MX,t.yz);' + stE + 'fin(r,o);}', fs); this.cardS = prog(st + dep + cv + 'void main(){vec3 t,o,r=pos(t,o);T=t;' + stE + 'r.x*=MX;gl_Position=LP*vec4(r,1.);}', fd);
    const ex = 'uniform vec3 ey0;', wd = 'vec3 sd=normalize(cross(t,mix(o,normalize(ey0-r),.55)));r+=sd*ut.x*c.z*.5;';
    this.hangP = prog(dy + VCOM + cv + ex + 'void main(){vec3 t,o,r=pos(t,o);' + wd + 'T=vec3(t.x*MX,t.yz);' + dyE + 'fin(r,o);}', fs); this.hangS = prog(dy + dep + cv + ex + 'void main(){vec3 t,o,r=pos(t,o);' + wd + 'T=t;' + dyE + 'r.x*=MX;gl_Position=LP*vec4(r,1.);}', fd);
    const gl = this.gl, va = (l, st) => { const v = gl.createVertexArray(), b = gl.createBuffer(), i = gl.createBuffer(); gl.bindVertexArray(v); gl.bindBuffer(gl.ARRAY_BUFFER, b); let o = 0; l.forEach((n, k) => { gl.enableVertexAttribArray(k); gl.vertexAttribPointer(k, n, gl.FLOAT, false, st * 4, o * 4); o += n; }); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, i); gl.bindVertexArray(null); return { v, b, i, n: 0 }; };
    this.footP = prog('layout(location=0)in vec3 p;layout(location=1)in vec3 n;layout(location=2)in float w;uniform vec4 X,Y,Z,X2,Y2,Z2;uniform float sd;' + VCOM + 'out vec3 R0;void main(){vec4 q=vec4(p.x*sd,p.yz,1.);vec3 m=vec3(n.x*sd,n.yz),a=vec3(dot(X,q),dot(Y,q),dot(Z,q)),b=vec3(dot(X2,q),dot(Y2,q),dot(Z2,q)),c=vec3(dot(X.xyz,m),dot(Y.xyz,m),dot(Z.xyz,m)),d=vec3(dot(X2.xyz,m),dot(Y2.xyz,m),dot(Z2.xyz,m));R0=p;fin(mix(a,b,w),normalize(mix(c,d,w)));}', FCOM + SKL + 'in vec3 R0;uniform vec3 SK;void main(){vec3 n=normalize(N),c=SK;float ns=hv(R0*vec3(95.));c*=.965+.07*ns;c=mix(c,c*vec3(1.04,.84,.80),.35*smoothstep(.02,.0,R0.y)+.3*smoothstep(.12,.16,R0.z));O=vec4(skinLit(c,n,mix(.75,1.,smoothstep(.0,.03,R0.y)),.8),1.);}');
    this.footS = prog('layout(location=0)in vec3 p;layout(location=2)in float w;uniform vec4 X,Y,Z,X2,Y2,Z2;uniform float sd;' + dep + 'void main(){vec4 q=vec4(p.x*sd,p.yz,1.);vec3 r=mix(vec3(dot(X,q),dot(Y,q),dot(Z,q)),vec3(dot(X2,q),dot(Y2,q),dot(Z2,q)),w);r.x*=MX;gl_Position=LP*vec4(r,1.);}', 'precision mediump float;void main(){}');
    this.mH = va([3, 3, 4, 4], 14); this.mC = va([3, 3, 3, 2, 4], 15); this.mD = va([3, 3, 3, 2, 4], 15);
    this.rt = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, this.rt); gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, LOOK.NP, 64); for (const [a, b] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, a, b); gl.bindTexture(gl.TEXTURE_2D, null);
  }
  bare() { const gl = this.gl, f = LOOK.foot(), v = gl.createVertexArray(), b = gl.createBuffer(), i = gl.createBuffer(); gl.bindVertexArray(v); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, f.V, gl.STATIC_DRAW); [[0, 3, 0], [1, 3, 12], [2, 1, 24]].forEach(([k, n, o]) => { gl.enableVertexAttribArray(k); gl.vertexAttribPointer(k, n, gl.FLOAT, false, 28, o); }); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, i); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, f.ix, gl.STATIC_DRAW); gl.bindVertexArray(null); this.mF = { v, n: f.ix.length }; }
  load(m, d) { const gl = this.gl; gl.bindVertexArray(m.v); gl.bindBuffer(gl.ARRAY_BUFFER, m.b); gl.bufferData(gl.ARRAY_BUFFER, d.V, gl.DYNAMIC_DRAW); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, d.ix, gl.DYNAMIC_DRAW); gl.bindVertexArray(null); m.n = d.ix.length; }
  /* null = the plain figure without a face; otherwise a man or a woman, see look.js */
  dress(L) {
    const gl = this.gl; if (!gl) return; L = L ? LOOK.fill(L) : null; const key = L ? JSON.stringify(L) : ''; if (key === (this.lkey || '')) return; this.lkey = key; this.look = L; this.hs = null; this.fit = null;
    const f = L && L.who === 'f'; if (0) for (const s of ['R', 'L']) { const k = s === 'R' ? -1 : 1, x = J['uarm0' + s][0] - (f ? k * .014 : 0); for (const b of ['uarm', 'uarm1', 'uarm2', 'scap', 'dlt']) J[b + s] = [x, J['uarm0' + s][1] - (f ? .004 : 0), J['uarm0' + s][2]]; }
    const bk = L ? LOOK.bodyKey(L) : ''; if (bk !== (this.bkey || '')) { this.bkey = bk; gl.bindVertexArray(this.va);
      if (L) { const o = LOOK.build(this.bin, L); [[0, 3, o.P], [2, 3, o.N], [8, 4, o.H]].forEach(([i, n, d], q) => { gl.bindBuffer(gl.ARRAY_BUFFER, this.lb[q]); gl.bufferData(gl.ARRAY_BUFFER, d, gl.DYNAMIC_DRAW); gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, 0, 0); }); }
      else { gl.bindBuffer(gl.ARRAY_BUFFER, this.vb0); gl.vertexAttribPointer(0, 3, gl.UNSIGNED_SHORT, true, 20, 0); gl.vertexAttribPointer(2, 3, gl.BYTE, true, 20, 8); gl.disableVertexAttribArray(8); } gl.bindVertexArray(null); }
    if (L) { const hk = [LOOK.headKey(L), L.hair, L.part, L.len, L.wave, L.beard].join(); if (hk !== this.hkey) { this.hkey = hk; const h = this.hd = LOOK.make(L); this.load(this.mH, h.mesh); this.load(this.mC, h.G2); if (h.fol) this.load(this.mD, h.fol); } }
    COL.skin = L ? LOOK.SKIN[L.sc][1] : [186, 187, 187]; this.lit = -1; if (this.ex) this.paint(this.lv);
  }
  set(ex, wrong, left) {
    const same = this.ex === ex && !this.du; this.du = null; this.ex = ex; this.wrong = !!wrong; this.mx = left ? -1 : 1; if (same) return;
    this.held = false; this.yaw = ex.yaw; this.cur = ex.yaw; this.drag = 0; this.tilt = 0; this.zoom = 1; this.fit = null; this.t0 = performance.now(); this.pts = [];
    this.pts0 = []; if (!ex.cycle && ex.mo) for (const p of [-1, -.5]) { const S = this.pose(p, 0, []); for (const b in S.P) this.pts0.push(S.P[b]); this.pts0.push(add(S.P.head, mv(S.R.head, [0, .20, .02]))); }
    for (const p of ex.cycle ? [0, .125, .25, .375, .5, .625, .75, .875] : [0, .5, 1]) for (const w of [0, 1]) { const pr = [], S = this.pose(p, w, pr); for (const b in S.P) this.pts.push(S.P[b]); this.pts.push(add(S.P.head, mv(S.R.head, [0, .20, .02])), add(S.P.head, mv(S.R.head, [0, .17, -.15])), add(S.P.handR, mv(S.R.handR, [0, -.16, 0])), add(S.P.handL, mv(S.R.handL, [0, -.16, 0])));
      for (const a of pr) if (a[6] !== 'nofit') for (const i of [-1, 1]) for (const j of [-1, 1]) for (const k of [-1, 1]) this.pts.push(add(a[1], mv(a[2], [i * a[3][0], j * a[3][1], k * a[3][2]]))); }
    this.lit = -1; this.lv = null; this.soft = null; this.paint();
  }
  pose(p, w, props) { const o = place(this.ex, p, w, props), S = solve(o, this.ex); if (props) props.push(['ball', add(mix(S.P.neck, S.P.head, .3), mv(S.R.neck, [0, 0, .014])), S.R.neck, [.036, .075, .030], CORE, .05, 'nofit']); (this.ex.gear || []).forEach((g) => g(props, S, p)); return S; }
  bulge(S, pulse) { const o = new Float32Array(B.groups.length * 8), J2 = { R: joints(S, 'R'), L: joints(S, 'L') }, hit = (l, n, s) => l.some((q) => q === n || q === n + s); o.rise = [0, 0];
    B.groups.forEach((n, i) => ['R', 'L'].forEach((s, h) => { if (!FAT[n]) return; const act = (this.lv ? .08 + .92 * (this.lv[n + s] || 0) : (hit(this.ex.main, n, s) ? 1 : hit(this.ex.help, n, s) ? .6 : .1) * (.35 + .65 * pulse)), sh = Math.max(0, Math.min(1, SHORT[n](J2[s]))); if (n === 'calf') o.rise[h] = (sh - .4) * .026; const jg = this.soft && this.soft[n + s]; if (jg) o.set(jg.o, (i * 2 + h) * 4); o[(i * 2 + h) * 4 + 3] = FAT[n] * (sh > .4 ? (sh - .4) / .6 * (.25 + .75 * act) : (sh - .4) * .22 * (n === 'tendon' ? 0 : 1)) + FAT[n] * .15 * act; })); return o; }
  /* Soft tissue. Every big muscle is a weight on a spring: it lags behind when the bone speeds up and swings on when it stops. A working muscle is stiffer.
     Relaxed 8 swings a second, working 14: our own round numbers. The belly and the ribs also breathe (5 and 3 mm) */
  wobble(S) {
    const t = performance.now() / 1000, dt = t - (this.wt || 0); this.wt = t; if (!this.soft || dt > .25 || dt <= 0) { this.soft = {}; for (const [n, b, v] of SOFT) for (const s of ['R', 'L']) { const a = belly(S, b, v, s); this.soft[n + s] = { a, m: a, v: [0, 0, 0], o: [0, 0, 0] }; } return; }
    const k = Math.max(1, Math.ceil(dt / .006)), h = dt / k, br = Math.sin(t * 1.75);
    for (const [n, b, v, big] of SOFT) for (const s of ['R', 'L']) { const q = this.soft[n + s], a = belly(S, b, v, s), va = mul(sub(a, q.a), 1 / dt), act = this.lv ? this.lv[n + s] || 0 : .3, w = 6.283 * (8 + 6 * act), c = 2 * .3 * w; let m = q.m, u = q.v;
      for (let i = 1; i <= k; i++) { const at = mix(q.a, a, i / k), f = add(mul(sub(at, m), w * w), mul(sub(va, u), c)); u = add(u, mul(f, h)); m = add(m, mul(u, h)); }
      let o = sub(m, a); const l = len(o), top = .010 * big; if (l > top) { o = mul(o, top / l); } q.a = a; q.m = add(a, l > top * 3 ? mul(sub(m, a), top * 3 / l) : sub(m, a)); q.v = u; q.o = n === 'abs' ? add(o, mv(S.R.lum, [0, 0, .005 * br])) : n === 'pecs' ? add(o, mv(S.R.chest, [0, .002 * br, .003 * br])) : o; }
  }
  /* right and wrong at the same moment, next to each other: d = { p, yaw, amp, move, spots } */
  compare(d) {
    this.du = d; this.fit = null; this.yaw = this.cur = d.yaw; this.drag = 0; this.tilt = 0; this.zoom = 1; this.t0 = performance.now(); this.pts = []; this.lit = -1; this.lv = null; this.paint();
    for (const p of d.move ? [0, .25, .5, .75, 1] : [d.p]) for (const w of [0, d.amp]) { const S = this.pose(p, w, []); for (const b in S.P) if (!/farm1|uarm[12]/.test(b)) this.pts.push(S.P[b]); this.pts.push(add(S.P.head, mv(S.R.head, [0, .20, .02])), add(S.P.head, mv(S.R.head, [0, .17, -.15])), add(S.P.handR, mv(S.R.handR, [0, -.16, 0])), add(S.P.handL, mv(S.R.handL, [0, -.16, 0]))); const ya = d.yaw * Math.PI / 180; for (const f of ['footR', 'footL']) for (const i of [-.17, .17]) this.pts.push(add(S.P[f], [i * Math.cos(ya), 0, -i * Math.sin(ya)])); const g = []; (this.ex.gear || []).forEach((q) => q(g, S, p)); for (const a of g) if (a[0] === 'kb' || a[0] === 'ball') for (const i of [-1, 1]) this.pts.push(add(a[1], [i * .1, i * .1, i * .1])); }
    const c = this.c, a = d.yaw * Math.PI / 180, X = this.pts.map((v) => v[0] * Math.cos(a) - v[2] * Math.sin(a)), Y = this.pts.map((v) => v[1]), w = Math.max(...X) - Math.min(...X) + .19, h = Math.max(...Y) - Math.min(...Y) + .19; const W = c.clientWidth || 1, H = c.clientHeight || 1;
    d.rows = Math.min(W / w, H / 2 / h) > Math.min(W / 2 / w, H / h); if (this.still) this.draw(); return d.rows;
  }
  two(W, H, dpr) {
    const d = this.du, t = (performance.now() - this.t0) / 1000, e = (x) => { x = Math.max(0, Math.min(1, x)); return x * x * (3 - 2 * x); }, u = t % 3.6, w = d.amp * (this.still || d.move ? 1 : u < .5 ? 0 : u < 3 ? e((u - .5) / .55) : 1 - e((u - 3) / .4)), out = [], rate = this.rate;
    this.cur = this.yaw * this.mx + this.drag; this.top = d.rows ? .30 : .22;
    for (const k of [0, 1]) { const b = d.rows ? [0, k ? 0 : H - Math.floor(H / 2), W, Math.floor(H / 2)] : [k ? W - Math.floor(W / 2) : 0, 0, Math.floor(W / 2), H]; let p = d.p; if (d.move && !this.still) { this.rate = k ? 2.6 : 1; p = this.phase(); } const S = this.one(p, k ? w : 0, b, true), ref = k ? this.last0 : S; if (!k) this.last0 = S;
      for (const n of d.spots) { const q = this.see(SL.spot(S, n)), f = this.see(SL.spot(ref, n)), x = (v) => [(b[0] + v[0] * b[2]) / dpr, (H - b[1] - b[3] + v[1] * b[3]) / dpr]; out.push({ no: k, at: x(q), from: x(f), r: Math.max(17, .10 * b[3] / 2 / this.half / dpr) }); } }
    this.rate = rate; this.top = 0; if (d.marks) d.marks(out);
  }
  /* look at the head, or at the whole person again */
  near(on) { const S = this.pose(0, 0, []), c = S.P.head; if (on) { this.pts = []; for (const i of [-.15, .15]) for (const j of [-.36, .19]) for (const k of [-.12, .12]) this.pts.push([c[0] + i, c[1] + j, c[2] + k]); } else { const e = this.ex; this.ex = null; const y = this.yaw, d = this.drag; this.set(e); this.yaw = y; this.drag = d; } if (this.still) this.draw(); }
  view(y) { this.yaw = y; this.drag = 0; this.tilt = 0; this.zoom = 1; if (this.still) this.draw(); }
  paint(act, str) {
    const gl = this.gl; if (!gl) return; const of = [], hit = (l, n, s) => !this.du && l.some((q) => q === n || q === n + s);
    B.groups.forEach((n) => ['R', 'L'].forEach((s) => { const h = (this.ex.hide || []).includes(n) || (this.look && n === 'head'); of.push(h ? [0, 0, 0, 0] : hit(this.ex.main, n, s) ? [...COL.main, 255] : hit(this.ex.help, n, s) ? [...COL.help, 200] : [...(COL[n] || COL.rest), 127]); }));
    if (act) B.groups.forEach((n, g) => ['R', 'L'].forEach((q, h) => { if (!FAT[n] && n !== 'serr' && n !== 'rhomb' && n !== 'tendon') return; if (n === 'tendon') return; const l = act[n + q] || 0, b = COL[n] || COL.rest, c = l < .5 ? mix(b, COL.help, l * 2) : mix(COL.help, COL.main, l * 2 - 1); of[g * 2 + h] = [...c, 127 + 128 * l]; }));
    /* blue = stretched, step by step. A muscle that works and is stretched keeps both: violet */
    if (str) B.groups.forEach((n, g) => ['R', 'L'].forEach((q, h) => { const v = str[n + q] || 0; if (v < .04) return; const o = of[g * 2 + h], l = act && act[n + q] || 0, c = mix(o.slice(0, 3), COL.str, Math.min(1, v * 1.15) * (1 - .45 * l)); of[g * 2 + h] = [...c, Math.max(o[3], 127 + 70 * v)]; }));
    for (let i = 0; i < this.grp.length; i++) this.col.set(of[this.grp[i]], i * 4);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.cb); gl.bufferData(gl.ARRAY_BUFFER, this.col, gl.DYNAMIC_DRAW);
  }
  start() { cancelAnimationFrame(this.raf); const mq = matchMedia('(prefers-reduced-motion: reduce)'); this.still = mq.matches; this.paused = false; if (this.still) { this.draw(); return; } let last = 0; const f = (t) => { if (this.paused || this.dead) return; if (last && t - last < 400) { this.ft.push(t - last); if (this.ft.length >= 45) { const m = this.ft.sort((a, b) => a - b)[22]; this.ft = []; if (m > 27 && this.q > .5) this.q -= .15; } } last = t; this.draw(); this.raf = requestAnimationFrame(f); }; this.raf = requestAnimationFrame(f); this.draw(); }
  stop() { this.paused = true; cancelAnimationFrame(this.raf); }
  phase() { if (this.ex.hold) { const t = performance.now(), d = Math.min(.05, (t - (this.pt || t)) / 1000); this.pt = t; const g = this.goal === undefined ? 0 : this.goal; if (this.pp === undefined) this.pp = g; const v = g - this.pp; this.pp += Math.sign(v) * Math.min(Math.abs(v), d / 1.5 * (.25 + 2.2 * Math.sin(Math.PI * Math.min(.97, Math.max(.03, this.pp))))); return this.pp; } const T = this.ex.tempo, s = T[0] + T[1] + T[2] + T[3]; const t = ((performance.now() - this.t0) / 1000 * (this.rate || 1)) % s; this.tq = t / s; return phaseAt(this.ex, t); }
  draw(ph) {
    const gl = this.gl, c = this.c; if (!gl || !this.ex || this.dead) return; const fixed = ph !== undefined || this.still;
    const dpr = Math.min(window.devicePixelRatio || 1, 2.5) * this.q, W = Math.round(c.clientWidth * dpr), H = Math.round(c.clientHeight * dpr); if (!W || !H) return; if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    if (this.du) return this.two(W, H, dpr);
    if (this.ex.spin && !fixed && !this.held) { const t = performance.now(); this.drag += Math.min(60, t - (this.sp0 || t)) * .024; this.sp0 = t; }   /* turns by itself until a finger takes it */
    const p = ph !== undefined ? ph : this.still ? (this.ex.cycle ? .2 : 1) : this.phase(), tg = this.yaw * this.mx + this.drag; this.cur = fixed ? tg : this.cur + (tg - this.cur) * .16;
    const wt = this.wrong ? 1 : 0; this.wmix = fixed ? wt : this.wmix + (wt - this.wmix) * .12;
    if (this.ex.am) { const x = fixed ? whenIs(this.ex, p) : this.tq, n = Math.round(x * 60); if (this.lit !== n) { this.lit = n; this.lv = effort(this.ex, x); this.paint(this.lv); } }
    else if (this.ex.act) { const n = Math.round(p * 80); if (this.lit !== n) { this.lit = n; this.paint(this.ex.act(p)); } }
    if (this.ex.col) { const n = Math.round(p * 60) + Math.round(this.wmix * 30) * 1000; if (this.lit !== n) { this.lit = n; const c = this.ex.col(this.pose(p, this.wmix, []), p, this.wmix); this.lv = c.act; this.paint(c.act, c.str); } }
    if (this.ex.stage && this.tell) this.tell(this.ex.stage(p));
    const x = this.oth ? Math.round(this.dx * dpr) : 0; this.one(p, this.wmix, [x, 0, W, H], fixed);
    if (this.oth && x) { const side = x < 0 ? W : -W, me = this.grab(); this.put(this.oth); const q = this.still ? (this.ex.cycle ? .2 : 1) : this.phase(); if (this.ex.am && this.lit < 0) { this.lit = 1; this.lv = effort(this.ex, this.still ? whenIs(this.ex, q) : this.tq); this.paint(this.lv); } this.one(q, 0, [x + side, 0, W, H], fixed); this.oth = this.grab(); this.put(me); }
  }
  /* everything that belongs to one exercise on the screen: two of them can stand side by side while you swipe */
  grab() { const o = {}; for (const k of SLOT) o[k] = this[k]; return o; }
  put(o) { for (const k of SLOT) this[k] = o[k]; }
  /* the neighbour waits outside the screen; slide(dx) moves both; land() makes the neighbour the main one */
  peek(ex) { const me = this.grab(), g = this.gl; if (!this.cbs) { const b = g.createBuffer(); this.cbs = [me.cb, b]; } this.cb = this.cbs[me.cb === this.cbs[0] ? 1 : 0]; this.oth = null; this.ex = null; this.mx = 1; this.wmix = 0; this.set(ex); const o = this.grab(); this.put(me); this.oth = o; this.dx = 0; }
  slide(dx) { this.dx = dx; if (this.still) this.draw(); }
  land(yes) { if (yes && this.oth) { this.put(this.oth); this.lit = -1; } this.oth = null; this.dx = 0; if (this.still) this.draw(); }
  /* front and back of a body painted with the levels, as a flat picture on another canvas */
  snap(body, act, to, bg) {
    if (!this.gl || this.dead) return; const g = this.gl, me = this.grab(), c = this.c, w = to.width >> 1, h = to.height, x = to.getContext('2d'); if (c.width < w || c.height < h) { c.width = Math.max(c.width, w); c.height = Math.max(c.height, h); }
    this.cb = this.cb3 || (this.cb3 = g.createBuffer()); this.ex = null; this.mx = 1; this.set(body); this.lv = act; this.paint(act); this.plain = bg; this.tilt = -.10;
    for (const i of [0, 1]) { this.cur = i ? 180 : 0; this.fit = null; this.one(0, 0, [0, 0, w, h], true); x.drawImage(c, 0, c.height - h, w, h, i * w, 0, w, h); }
    this.plain = null; this.put(me);
  }
  one(p, w, [bx, by, W, H], fixed) {
    const gl = this.gl, props = [], S = this.pose(p, w, props), near0 = Math.sin(this.cur * Math.PI / 180) * this.mx, asp = W / H, a = this.cur * Math.PI / 180, q = .15 + this.tilt, cy = Math.cos(a), sy = Math.sin(a);
    /* frame the whole movement for the direction we look from */
    let x0 = 9, x1 = -9, y0 = 9, y1 = -9; const cq = Math.cos(q), sq = Math.sin(q); for (const v of p < -.12 && this.pts0 ? this.pts.concat(this.pts0) : this.pts) { const dist0 = 5.2, vx = v[0] * this.mx, Zz = vx * sy + v[2] * cy, k = dist0 / (dist0 - Zz * cq - (v[1] - .7) * sq), Y = (v[1] * cq - Zz * sq - .7) * k + .7, X = (vx * cy - v[2] * sy) * k; if (X < x0) x0 = X; if (X > x1) x1 = X; if (Y < y0) y0 = Y; if (Y > y1) y1 = Y; }
    const pad = .095, hh = Math.max((y1 - y0) / 2 / (1 - (this.top || 0) / 2) + pad, ((x1 - x0) / 2 + pad) / asp), want = [(x0 + x1) / 2, (y0 + y1) / 2 + hh * (this.top || 0) / 2, hh]; this.fit = !this.fit || fixed ? want : this.fit.map((v, i) => v + (want[i] - v) * .07);
    const R = [cy, 0, -sy], U = [-sy * sq, cq, -cy * sq], D = [sy * cq, sq, cy * cq], half = this.fit[2] / this.zoom, dist = 5.2, ctr = add(add(mul(R, this.fit[0]), mul(U, this.fit[1])), [0, 0, 0]), eye = add(ctr, mul(D, dist)), t = half / dist, near = 1.5, far = 11; this.half = half; this.see = (v) => { const q = sub([v[0] * this.mx, v[1], v[2]], ctr), z = (dist - dot(D, q)) * t; return [(dot(R, q) / z / asp + 1) / 2, (1 - dot(U, q) / z) / 2]; };
    const VP = M4([1 / (t * asp), 0, 0, 0, 0, 1 / t, 0, 0, 0, 0, -(far + near) / (far - near), -1, 0, 0, -2 * far * near / (far - near), 0], look(eye, ctr));
    const L1 = norm(add(add(mul(R, -.62), [0, 1.05, 0]), mul([sy, 0, cy], .70))), L2 = norm(add(mul(R, .9), add([0, .15, 0], mul([sy, 0, cy], -.15)))), lc = [ctr[0], .72, ctr[2]], s = 1.45;
    const LP = M4([1 / s, 0, 0, 0, 0, 1 / s, 0, 0, 0, 0, -2 / 7, 0, 0, 0, -1, 1], look(add(lc, mul(L1, 3.5)), lc));
    if (fixed) this.soft = null; else if (!this.quiet) this.wobble(S);
    const M = this.hm ? null : duals(S), W0 = this.look, h0 = W0 && this.hd, nr = W0 ? LOOK.hair(this, S, W0, h0, fixed, props) : 0; if (W0) props.push(...LOOK.tie(S, W0, h0));
    if (nr) { gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.rt); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, LOOK.NP, nr, gl.RGBA, gl.FLOAT, LOOK.RD); gl.activeTexture(gl.TEXTURE0); }
    const rgb = (c) => c.map((v) => v / 255), face = (P) => { const u = use(P), m = S.R.head, t = sub(S.P.head, mv(m, J.head)); gl.uniform4f(u.X, m[0], m[1], m[2], t[0]); gl.uniform4f(u.Y, m[3], m[4], m[5], t[1]); gl.uniform4f(u.Z, m[6], m[7], m[8], t[2]); const c3 = (n, v) => u[n] && gl.uniform3fv(u[n], v), c1 = (n, v) => u[n] && gl.uniform1f(u[n], v), hc = rgb(LOOK.HAIR[W0.hc][1]);
      c3('SK', rgb(LOOK.SKIN[W0.sc][1])); c3('HC', hc); c3('BC', rgb(LOOK.HAIR[W0.bc][1])); c3('EC', rgb(LOOK.EYES[W0.ec][1])); c3('RC', [.33, .25, .19]); c1('rt', W0.roots ? 1 : 0); c1('bl', [0, .38, .72, .86][W0.who === 'm' ? W0.beard : 0]); c1('sc', W0.hair === 'buzz' ? .62 : .9);
      c3('ey0', [eye[0] * this.mx, eye[1], eye[2]]); if (u.RT) { gl.uniform1i(u.RT, 1); c1('NP', LOOK.NP); c1('mode', /loose|short/.test(W0.hair) ? 0 : /tail|low/.test(W0.hair) ? 1 : 2); c1('wv', W0.wave); c1('ln', h0.R0[0] ? h0.R0[0].l : .3); c3('hc', h0.C); c3('HE', h0.HE); } return u; };
    const el = (m) => { gl.bindVertexArray(m.v); gl.drawElements(gl.TRIANGLES, m.n, gl.UNSIGNED_INT, 0); };
    const feet = (P) => { if (!W0 || this.hm) return; if (!this.mF) this.bare(); const u = use(P); if (u.SK) gl.uniform3fv(u.SK, rgb(LOOK.SKIN[W0.sc][1])); gl.bindVertexArray(this.mF.v); for (const s of ['R', 'L']) { [['foot', ''], ['toe', '2']].forEach(([b, q]) => { const m = S.R[b + s], t = sub(S.P[b + s], mv(m, J[b + s])); gl.uniform4f(u['X' + q], m[0], m[1], m[2], t[0]); gl.uniform4f(u['Y' + q], m[3], m[4], m[5], t[1]); gl.uniform4f(u['Z' + q], m[6], m[7], m[8], t[2]); }); gl.uniform1f(u.sd, s === 'R' ? 1 : -1); gl.drawElements(gl.TRIANGLES, this.mF.n, gl.UNSIGNED_INT, 0); } };
    const crown = (H, C, D, soft) => { if (!W0) return; face(H); el(this.mH); if (soft) gl.enable(gl.SAMPLE_ALPHA_TO_COVERAGE); face(C); el(this.mC); if (nr) { face(D); el(this.mD); } if (soft) gl.disable(gl.SAMPLE_ALPHA_TO_COVERAGE); };
    const pulse = this.ex.cycle || this.ex.am ? .7 : this.ex.top ? 1 - .75 * p : .25 + .75 * p, BU = this.bulge(S, pulse), use = (P) => { gl.useProgram(P.p); const u = P.u; if (u.MX) gl.uniform1f(u.MX, this.mx); if (u.LP) gl.uniformMatrix4fv(u.LP, false, LP); if (u.VP) gl.uniformMatrix4fv(u.VP, false, VP); if (u.eye) gl.uniform3fv(u.eye, eye); if (u.L1) gl.uniform3fv(u.L1, L1); if (u.L2) gl.uniform3fv(u.L2, L2); if (u.SH) gl.uniform1f(u.SH, this.sh ? 1 : 0); if (u.BT) this.bones(u, S); if (u.pulse) gl.uniform1f(u.pulse, pulse); if (u.M) { gl.uniform4fv(u.M, M); gl.uniform4fv(u.BU, BU); gl.uniform3f(u.CR, B.groups.indexOf('calf') * 2, BU.rise[0], BU.rise[1]); gl.uniform3fv(u.lo, W0 ? [0, 0, 0] : B.lo); gl.uniform3fv(u.sz, W0 ? [1, 1, 1] : sub(B.hi, B.lo)); gl.uniform1f(u.FL, W0 && this.ex.lie ? .013 : 0); gl.vertexAttrib4f(8, 0, 0, 0, 0); if (u.TC) gl.uniform3f(u.TC, .16, .27, .39); gl.uniform1f(u.pulse, pulse); } return u; };
    const gear = (u) => { gl.bindVertexArray(this.vp); for (const [k, C, m, z, col, g, , side] of props) { if (side && near0 * side > .72) continue; gl.uniform4f(u.X, m[0] * z[0], m[1] * z[1], m[2] * z[2], C[0]); gl.uniform4f(u.Y, m[3] * z[0], m[4] * z[1], m[5] * z[2], C[1]); gl.uniform4f(u.Z, m[6] * z[0], m[7] * z[1], m[8] * z[2], C[2]); if (u.K) { gl.uniform3fv(u.K, col); gl.uniform1f(u.G, g === undefined ? .12 : g); } const r = this.rg[k]; gl.drawArrays(gl.TRIANGLES, r[0], r[1]); } };
    const man = () => { if (this.hm) return this.human(); gl.bindVertexArray(this.va); gl.bindBuffer(gl.ARRAY_BUFFER, this.cb); gl.vertexAttribPointer(5, 4, gl.UNSIGNED_BYTE, true, 4, 0); gl.drawElements(gl.TRIANGLES, B.nt * 3, gl.UNSIGNED_SHORT, 0); };
    gl.disable(gl.BLEND); gl.depthMask(true);
    if (this.sh) { gl.bindTexture(gl.TEXTURE_2D, null); gl.bindFramebuffer(gl.FRAMEBUFFER, this.fb); gl.viewport(0, 0, SMS, SMS); gl.clear(gl.DEPTH_BUFFER_BIT); gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1.6, 3); use(this.bodyS); man(); feet(this.footS); crown(this.headS, this.cardS, this.hangS); gear(use(this.primS)); gl.disable(gl.POLYGON_OFFSET_FILL); gl.bindFramebuffer(gl.FRAMEBUFFER, null); }
    gl.viewport(bx, by, W, H); gl.enable(gl.SCISSOR_TEST); gl.scissor(bx, by, W, H); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.bindTexture(gl.TEXTURE_2D, this.st);
    gl.depthMask(false); gl.useProgram(this.bg.p); gl.uniform3fv(this.bg.u.a, this.plain || BGT); gl.uniform3fv(this.bg.u.b, this.plain || BGB); gl.bindVertexArray(this.v0); gl.drawArrays(gl.TRIANGLES, 0, 3);
    let u; if (!this.plain) { u = use(this.floor); gl.uniform1f(u.MX, 1); gl.uniform3f(u.at, ctr[0], 0, ctr[2]); gl.uniform1f(u.rad, Math.max(.95, (x1 - x0) * .62)); gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); gl.disable(gl.BLEND); } gl.depthMask(true);
    gear(use(this.prim)); use(this.body); man(); feet(this.footP); crown(this.headP, this.cardP, this.hangP, true); gl.bindVertexArray(null); gl.disable(gl.SCISSOR_TEST); return S;
  }
}
/* prepare the grips quietly after start, so no exercise opens with a hitch */
{ const todo = []; for (const r of [.0145, .0165, .0135, .014, .0125, .008, .022, .029, .042]) for (const s of ['R', 'L']) todo.push([s, r]); const go = () => { const q = todo.shift(); if (q) { gripOf(q[0], q[1]); setTimeout(go, 60); } }; setTimeout(go, 900); }
window.SL = { GLS: { VCOM, FCOM, SKL }, COL, phaseAt, effort, joints, SHORT, rig, duals, skinOf, Figure, dot, solve, com, soles, inside, place, mix, add, sub, mul, mv, mm, RX, RY, RZ, eul, frame, norm, cross, len, I3, T3 };
})();

;
/* The look of the figure: a woman or a man with a face, skin, hair and a beard, and the shape of the body.
   The body stays the same anatomy, so muscles, grips and movements do not change. The heads are in head.js. */
(function () {
'use strict';
const B = window.BODY, J = B.joints, { add, sub, mul, mv, cross, len, norm, dot, mix } = SL, cl = (v, a, b) => Math.max(a, Math.min(b, v)), sm = (a, b, v) => { const t = cl((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const curve = (T, y) => { let i = 0; while (i < T.length - 2 && y > T[i + 1][0]) i++; const t = sm(T[i][0], T[i + 1][0], y); return T[i][1] + (T[i + 1][1] - T[i][1]) * t; };
const HAIR = [['Black', [30, 26, 26]], ['Dark brown', [62, 42, 32]], ['Brown', [112, 84, 62]], ['Red brown', [138, 66, 34]], ['Copper', [182, 108, 54]], ['Blonde', [212, 174, 112]], ['Grey', [150, 150, 150]], ['Pink', [208, 98, 140]]];
const SKIN = [['Porcelain', [236, 208, 192]], ['Light', [230, 190, 166]], ['Medium', [210, 166, 136]], ['Tan', [174, 120, 86]], ['Dark', [106, 70, 50]]];
const EYES = [['Brown', [92, 58, 34]], ['Hazel', [118, 92, 54]], ['Green', [98, 122, 92]], ['Grey blue', [122, 146, 152]], ['Blue', [84, 122, 164]]];
const FACE = ['face', 'jaw', 'chin', 'nosew', 'nosel', 'lips', 'eyes', 'smile'];
const START = { who: 'f', fit: 0, hair: 'tail', part: 1, len: .5, wave: 0, hc: 1, roots: 0, sc: 1, ec: 0, beard: 0, bc: 1, cap: 0, top: 0, chest: .45, waist: .5, hips: .5, bum: .5, mus: .4 }; for (const k of FACE) START[k] = .5;
/* two ready looks: the numbers of a face, never a photo */
const READY = { f: { who: 'f', fit: 1, hair: 'low', len: .12, hc: 4, roots: 1, sc: 0, ec: 3, smile: .72, mus: .3 }, m: { who: 'm', fit: 1, hair: 'buzz', hc: 2, sc: 2, ec: 1, beard: 3, bc: 1, cap: 1, smile: .62, mus: .5, waist: .6 } };
const fill = (l) => { const o = Object.assign({}, START, l || {}); if (!l || !l.v) { if (o.hc === 3 && l && l.hc === 3) o.hc = 3; } o.v = 2; if (!/^(buzz|short|bun|tail|low|braid|loose)$/.test(o.hair)) o.hair = 'tail'; return o; };
const rng = (s) => () => { s = (s + 0x6D2B79F5) | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };

/* ---- a woman's skeleton (ANSUR II, 163 cm): thigh about 38 cm, shin 40 cm, so the knee sits 2 cm lower than on the man; the shoulders are narrower ---- */
const KD = -.021, tent = (y) => y > .466 ? cl((.888 - y) / .422, 0, 1) : cl((y - .10) / .366, 0, 1);
for (const s of ['R', 'L']) { const k = s === 'R' ? -1 : 1; J['shank' + s] = [J['shank' + s][0], J['shank' + s][1] + KD, J['shank' + s][2]]; for (const b of ['uarm', 'uarm1', 'uarm2', 'scap', 'dlt']) J[b + s] = [J['uarm0' + s][0] - k * .014, J['uarm0' + s][1] - .004, J['uarm0' + s][2]]; }
let FT = null; const foot = () => { if (FT) return FT; const Z = window.FOOT, un = (s, T) => new T(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer), q = un(Z.p, Uint16Array), w = un(Z.w, Uint8Array), ix = new Uint32Array(un(Z.i, Uint16Array)), n = w.length, V = new Float32Array(n * 7); for (let i = 0; i < n; i++) { V[i * 7] = q[i * 3] / 65535 * .30 - .16; V[i * 7 + 1] = q[i * 3 + 1] / 65535 * .30 - .01; V[i * 7 + 2] = q[i * 3 + 2] / 65535 * .30 - .12; V[i * 7 + 6] = w[i] / 255; }
  for (let i = 0; i < ix.length; i += 3) { const [a, b, c] = [ix[i] * 7, ix[i + 1] * 7, ix[i + 2] * 7], g = (o) => [V[o], V[o + 1], V[o + 2]], m = cross(sub(g(b), g(a)), sub(g(c), g(a))); for (const o of [a, b, c]) for (let k = 0; k < 3; k++) V[o + 3 + k] += m[k]; } let d = 0; for (let i = 0; i < n; i++) { const m = norm([V[i * 7 + 3], V[i * 7 + 4], V[i * 7 + 5]]); for (let k = 0; k < 3; k++) V[i * 7 + 3 + k] = m[k]; d += m[0] * (V[i * 7] + .07) + m[1] * (V[i * 7 + 1] - .05) + m[2] * (V[i * 7 + 2] - .02); } if (d < 0) for (let i = 0; i < n; i++) for (let k = 3; k < 6; k++) V[i * 7 + k] *= -1; return FT = { V, ix }; };
/* ---- body shape: where a point of the standing body goes. g = muscle, aw = how much it belongs to the arm ---- */
function shaper(L) {
  const man = L.who === 'm', m = L.mus - (man ? .5 : .4), w = L.waist - .5, h = L.hips - .5;
  const TX = man ? [[.86, 1], [.98, 1 + .10 * w], [1.08, 1 + .26 * w], [1.20, 1 + .12 * w + .03 * m], [1.34, 1 + .07 * m], [1.46, 1]] : [[.80, 1.03 + .16 * h], [.88, 1.09 + .24 * h], [.96, 1.03 + .16 * h], [1.08, .85 + .20 * w], [1.20, .89 + .08 * w], [1.34, .925 + .05 * m], [1.46, .88]];
  const TZ = man ? [[.86, 1], [.97, 1 + .16 * w], [1.08, 1 + .40 * w], [1.20, 1 + .14 * w + .05 * m], [1.34, 1 + .10 * m], [1.46, 1]] : [[.86, 1], [.97, .97], [1.08, .88 + .14 * w], [1.20, .92], [1.34, .93], [1.46, .90]];
  const LG = man ? [[.14, 1], [.20, 1], [.33, 1 + .16 * m], [.46, 1], [.62, 1 + .14 * m], [.78, 1 + .14 * m], [.90, 1 + .06 * m]] : [[.14, 1], [.20, .97], [.33, .92 + .16 * m], [.46, .90], [.62, .97 + .12 * m + .05 * h], [.78, 1.05 + .12 * m + .12 * h], [.90, 1.05 + .16 * h]];
  const AR = man ? [[.90, 1], [.99, 1 + .10 * m], [1.06, 1 + .2 * m], [1.12, 1], [1.24, 1 + .28 * m], [1.36, 1 + .2 * m], [1.42, 1]] : [[.90, .97], [.99, .85 + .1 * m], [1.06, .84 + .2 * m], [1.12, .88], [1.24, .82 + .26 * m], [1.36, .84 + .2 * m], [1.42, .9]];
  const br = !man && L.top ? .008 + .048 * L.chest : 0, rx = .056 + .014 * L.chest, bm = man ? 0 : .037 * L.bum, sh = man ? 0 : -.014, nk = man ? 0 : .15, dn = man ? 0 : .16;
  const axis = (a, b, y) => mix(a, b, cl((y - a[1]) / (b[1] - a[1]), 0, 1));
  return (p, g, aw) => {
    const s = p[0] < 0 ? -1 : 1, S = s < 0 ? 'R' : 'L', y = p[1]; let o = p.slice();
    if (g === 'boot' || g === 'mid' || g === 'sole' || g === 'lace' || g === 'skin' || g === 'head') return o;
    if (y > 1.47) { const k = 1 - nk * (1 - sm(1.52, 1.56, y) * .4); o[0] = p[0] * k; o[2] = -.03 + (p[2] + .03) * k; return o; }
    if (aw > 0) { const A = y > J['farm' + S][1] ? axis(J['farm' + S], J['uarm0' + S], y) : axis(J['hand' + S], J['farm' + S], y), k = curve(AR, y), q = [A[0] + (p[0] - A[0]) * k, y, A[2] + (p[2] - A[2]) * k]; q[0] += s * sh * sm(1.118, 1.393, y); if (y > 1.37) q[1] -= (y - 1.37) * dn; o = q; }
    if (aw < 1) { let q; const lg = 1 - sm(.79, .90, y), kx = curve(TX, y), kz = curve(TZ, y); q = [p[0] * kx, y, -.02 + (p[2] + .02) * kz]; if (y > 1.37) { const t = sm(.05, .16, Math.abs(p[0])); q[0] += s * sh * t * .6; q[1] -= (y - 1.37) * dn * t; }
      if (lg > 0) { const A = y > J['shank' + S][1] ? axis(J['shank' + S], J['thigh' + S], y) : axis(J['foot' + S], J['shank' + S], y), k = curve(LG, y), r = [A[0] + (p[0] - A[0]) * k, y, A[2] + (p[2] - A[2]) * k]; q = mix(q, r, lg); }
      const x = Math.abs(p[0]);
      if (br && y > 1.10 && y < 1.36) { const dx = (x - .070) / rx, dy = (y - 1.236) / (y > 1.236 ? .092 : .054), r = 1 - dx * dx - dy * dy; if (r > 0) { const b = Math.pow(r, .5 + .62 * Math.sqrt(1 - r)) * br * sm(-.005, .05, p[2]); q = add(q, [s * .16 * b, -.12 * b, b]); } }
      if (bm && y > .76 && y < 1.03) { const dx = (x - .076) / .076, dy = (y - .905) / (y > .905 ? .105 : .080), r = 1 - dx * dx - dy * dy; if (r > 0) { const b = Math.pow(r, .85) * bm * sm(-.01, -.06, p[2]); q = add(q, [s * .22 * b, .10 * b, -b]); } }
      o = aw > 0 ? mix(q, o, sm(0, 1, aw)) : q; }
    return o; };
}
const top = (p) => { const x = Math.abs(p[0]), y = p[1], f = sm(-.03, .02, p[2]), n = 1.330 - .030 * f - .02 * f * sm(.035, .0, x) - .9 * Math.max(0, x - .112), a = n - y, b = .021 - Math.abs(x - .080 - .012 * (1 - f)), k = .02, h = Math.max(0, k - Math.abs(a - b)) / k; return Math.min(y - 1.135, Math.max(a, b) + h * h * k * .25); };
const ARMB = /^(uarm|dlt|farm|ftw|hand|uarm1|uarm2|farm1)[RL]$/;
const bodyKey = (L) => [L.who, L.top, L.top ? L.chest : 0, L.waist, L.hips, L.bum, L.mus].join();
function build(bin, L) {
  const nv = B.nv, D = shaper(L), P = new Float32Array(nv * 3), N = new Float32Array(nv * 3), H = new Float32Array(nv * 4), arm = B.bones.map((b) => ARMB.test(b) ? 1 : 0), sz = sub(B.hi, B.lo), e = .0015, cloth = L.top && L.who === 'f';
  for (let i = 0; i < nv; i++) { const o = i * 20, g = B.groups[bin[o + 11] >> 1], p = [0, 1, 2].map((k) => B.lo[k] + (bin[o + k * 2] + bin[o + k * 2 + 1] * 256) / 65535 * sz[k]), n = norm([8, 9, 10].map((k) => (bin[o + k] << 24 >> 24) / 127));
    let aw = 0; for (let k = 0; k < 3; k++) if (arm[bin[o + 12 + k]]) aw += bin[o + 16 + k] / 255; if (g === 'fore' || g === 'biceps' || g === 'triceps' || (g === 'sock' && p[1] > .5)) aw = 1;
    let q = p, m = n, c = -1; if (/^(boot|mid|sole|lace)$/.test(g) || (g === 'sock' && p[1] < .5) || (p[1] < .085 && p[2] > -.02 && /^(shin|tendon|apo|bone)$/.test(g))) { P.set(J['foot' + (p[0] < 0 ? 'R' : 'L')], i * 3); N.set([0, 1, 0], i * 3); continue; }
    if (!/^(boot|mid|sole|lace|skin|head)$/.test(g)) { const u = norm(cross(n, Math.abs(n[1]) < .9 ? [0, 1, 0] : [1, 0, 0])), v = cross(n, u); q = D(p, g, aw); const a = sub(D(add(p, mul(u, e)), g, aw), q), b = sub(D(add(p, mul(v, e)), g, aw), q); m = norm(cross(a, b)); if (dot(m, n) < 0) m = mul(m, -1);
      if (cloth && aw < .5 && p[1] > 1.05 && p[1] < 1.47 && g !== 'neck') { c = top(p) - aw * .06; if (c > -.004) q = add(q, mul(m, .0025)); } }
    if (g !== 'skin' && aw < .5 && q[1] < .888) q = [q[0], q[1] + KD * tent(q[1]), q[2]]; P.set(q, i * 3); N.set(m, i * 3); H.set([p[0], p[1], p[2], g === 'skin' ? 1 : c > -1 ? 2 : 0], i * 4); }
  return { P, N, H };
}

/* ---- the head: coarse mesh + sliders, then rounded once (Catmull-Clark) ---- */
const raw = (s, T) => { const a = Uint8Array.from(atob(s), (c) => c.charCodeAt(0)); return new T(a.buffer); }; let HD = null;
function topo() {
  if (HD) return HD; const Z = window.HEAD, F = raw(Z.F, Uint16Array), nv = Z.nv, nf = F.length / 4, E = new Map(), ed = [], fe = new Uint32Array(nf * 4), val = new Uint16Array(nv);
  for (let f = 0; f < nf; f++) for (let k = 0; k < 4; k++) { const a = F[f * 4 + k], b = F[f * 4 + (k + 1) % 4], key = a < b ? a * 65536 + b : b * 65536 + a; let i = E.get(key); if (i === undefined) { i = ed.length; E.set(key, i); ed.push([a, b, f, -1]); val[a]++; val[b]++; } else ed[i][3] = f; fe[f * 4 + k] = i; }
  const rim = new Uint8Array(nv); for (const e of ed) if (e[3] < 0) rim[e[0]] = rim[e[1]] = 1; const ne = ed.length, ix = new Uint32Array(nf * 24); let w = 0;
  for (let f = 0; f < nf; f++) for (let k = 0; k < 4; k++) { const v = F[f * 4 + k], e = nv + fe[f * 4 + k], c = nv + ne + f, d = nv + fe[f * 4 + (k + 3) % 4]; ix[w++] = v; ix[w++] = e; ix[w++] = c; ix[w++] = v; ix[w++] = c; ix[w++] = d; }
  const S = {}; for (const n in Z.s) S[n] = Z.s[n].map(([, s, i, d]) => [s, raw(i, Uint16Array), raw(d, Int8Array)]);
  const G = {}; for (const g of ['f', 'm']) { const q = (s) => { const u = raw(s, Uint16Array), o = new Float32Array(u.length); for (let i = 0; i < u.length; i++) o[i] = u[i] / 65535 * .36 + [-.14, 1.40, -.14][i % 3]; return o; }; G[g] = { b: q(Z[g].b), x: q(Z[g].x), f: raw(Z[g].f, Int8Array), e: Z[g].e, ex: Z[g].ex, lid: Z[g].lid, k: Z[g].k }; }
  return HD = { F, nv, nf, ne, ed, fe, val, rim, ix, S, G, N: nv + ne + nf };
}
/* one rounding step for n numbers per point */
function round(A, n, soft) {
  const { F, nv, nf, ne, ed, fe, val, rim, N } = topo(), o = new Float32Array(N * n), f0 = nv + ne;
  for (let f = 0; f < nf; f++) for (let c = 0; c < n; c++) o[(f0 + f) * n + c] = (A[F[f * 4] * n + c] + A[F[f * 4 + 1] * n + c] + A[F[f * 4 + 2] * n + c] + A[F[f * 4 + 3] * n + c]) / 4;
  for (let e = 0; e < ne; e++) { const [a, b, f, g] = ed[e]; for (let c = 0; c < n; c++) { const m = (A[a * n + c] + A[b * n + c]) / 2; o[(nv + e) * n + c] = g < 0 || !soft ? m : (m + (o[(f0 + f) * n + c] + o[(f0 + g) * n + c]) / 2) / 2; } }
  if (!soft) { o.set(A.subarray(0, nv * n)); return o; }
  const Q = new Float32Array(nv * n), R = new Float32Array(nv * n), k = new Uint16Array(nv); for (let f = 0; f < nf; f++) for (let j = 0; j < 4; j++) { const v = F[f * 4 + j]; k[v]++; for (let c = 0; c < n; c++) Q[v * n + c] += o[(f0 + f) * n + c]; }
  for (let e = 0; e < ne; e++) { const [a, b] = ed[e]; for (let c = 0; c < n; c++) { const m = (A[a * n + c] + A[b * n + c]) / 2; R[a * n + c] += m; R[b * n + c] += m; } }
  for (let v = 0; v < nv; v++) { const q = val[v]; for (let c = 0; c < n; c++) o[v * n + c] = rim[v] || !q ? A[v * n + c] : (Q[v * n + c] / k[v] + 2 * R[v * n + c] / q + (q - 3) * A[v * n + c]) / q; } return o;
}
const headKey = (L) => [L.who, L.fit, L.cap].concat(FACE.map((k) => L[k])).join();
function head(L) {
  const T = topo(), G = T.G[L.who], A = Float32Array.from(L.fit ? G.x : G.b), ey = (L.fit ? G.ex : G.e).slice();
  for (const k of FACE) { const t = (L[k] - .5) * 2; if (!t) continue; const [s, i, d] = T.S[k][t > 0 ? 0 : 1], w = Math.abs(t) * s * .9; for (let j = 0; j < i.length; j++) for (let c = 0; c < 3; c++) A[i[j] * 3 + c] += d[j * 3 + c] * w; }
  /* the edge of the skin goes in under the muscles of the neck */
  for (let v = 0; v < T.nv; v++) { const y = A[v * 3 + 1], t = sm(1.505, 1.470, y - .25 * Math.max(0, -A[v * 3 + 2] - .02) * 0); if (t > 0) { const k = 1 - .30 * t; A[v * 3] *= k; A[v * 3 + 2] = -.035 + (A[v * 3 + 2] + .035) * k; } }
  const P = round(A, 3, true), f = new Float32Array(T.nv * 7); for (let i = 0; i < f.length; i++) f[i] = G.f[i] / 127 * (i % 7 < 4 ? .016 : 1); const M = round(f, 7, false), N = new Float32Array(P.length), ix = T.ix;
  for (let i = 0; i < ix.length; i += 3) { const a = ix[i] * 3, b = ix[i + 1] * 3, c = ix[i + 2] * 3, ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2], vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2], x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx; for (const q of [a, b, c]) { N[q] += x; N[q + 1] += y; N[q + 2] += z; } }
  for (let i = 0; i < N.length; i += 3) { const l = Math.hypot(N[i], N[i + 1], N[i + 2]) || 1; N[i] /= l; N[i + 1] /= l; N[i + 2] /= l; }
  /* how far the skull reaches in every direction, ears left out */
  const C = [0, 1.612, -.018], NU = 32, NV = 20, R = new Float32Array(NU * NV); for (let v = 0; v < T.N; v++) { if (M[v * 7 + 6] > .1) continue; const x = P[v * 3], y = P[v * 3 + 1] - C[1], z = P[v * 3 + 2] - C[2], l = Math.hypot(x, y, z); if (y < -.085) continue; const u = Math.round((Math.atan2(x, z) / 6.28319 + .5) * NU) % NU, w = Math.min(NV - 1, Math.round(Math.acos(y / l) / Math.PI * (NV - 1))); R[w * NU + u] = Math.max(R[w * NU + u], l); }
  for (let it = 0; it < 12; it++) for (let w = 0; w < NV; w++) for (let u = 0; u < NU; u++) if (!R[w * NU + u]) { let s = 0, n = 0; for (const [a, b] of [[0, 1], [0, -1], [1, 0], [-1, 0]]) { const q = R[cl(w + a, 0, NV - 1) * NU + (u + b + NU) % NU]; if (q) { s += q; n++; } } if (n) R[w * NU + u] = s / n; }
  { const Q = R.slice(); for (let w = 0; w < NV; w++) for (let u = 0; u < NU; u++) { let s = 0; for (const [a, b, k] of [[0, 0, 2], [0, 1, 1], [0, -1, 1], [1, 0, 1], [-1, 0, 1]]) s += k * Q[cl(w + a, 0, NV - 1) * NU + (u + b + NU) % NU]; R[w * NU + u] = s / 6; } }
  const rad = (d) => { const u = (Math.atan2(d[0], d[2]) / 6.28319 + .5) * NU, w = Math.acos(cl(d[1], -1, 1)) / Math.PI * (NV - 1), u0 = Math.floor(u), w0 = Math.min(NV - 2, Math.floor(w)), a = u - u0, b = w - w0, g = (i, j) => R[j * NU + (i + NU) % NU]; return (g(u0, w0) * (1 - a) + g(u0 + 1, w0) * a) * (1 - b) + (g(u0, w0 + 1) * (1 - a) + g(u0 + 1, w0 + 1) * a) * b; };
  return { P, N, M, ix, ey, C, rad, G, A, HE: [rad([1, 0, 0]) * 1.03, rad([0, 1, 0]) * 1.02, (rad([0, 0, 1]) + rad([0, 0, -1])) / 2 * 1.02] };
}
/* skin, eyes and cap in one buffer: place 3, normal 3, lips brows hair beard 4, red dark kind 3 + place inside the eye */
function mesh(h, L) {
  const n = h.P.length / 3, V = [], ix = Array.from(h.ix), S = 14, put = (p, m, a) => { V.push(...p, ...m, ...a); return V.length / S - 1; };
  for (let i = 0; i < n; i++) put([h.P[i * 3], h.P[i * 3 + 1], h.P[i * 3 + 2]], [h.N[i * 3], h.N[i * 3 + 1], h.N[i * 3 + 2]], [h.M[i * 7], h.M[i * 7 + 1], h.M[i * 7 + 2], h.M[i * 7 + 3], h.M[i * 7 + 4], h.M[i * 7 + 5], h.M[i * 7 + 6], 1]);
  const grid = (fn, nu, nv, a, two) => { const id = []; for (let j = 0; j <= nv; j++) for (let i = 0; i <= nu; i++) { const e = 1e-3, u = i / nu, v = j / nv, p = fn(u, v), m = norm(cross(sub(fn(u + e, v), fn(u - e, v)), sub(fn(u, v + e), fn(u, v - e)))); id.push(put(p, m, a(u, v, p))); } for (let j = 0; j < nv; j++) for (let i = 0; i < nu; i++) { const q = j * (nu + 1) + i; ix.push(id[q], id[q + 1], id[q + nu + 2], id[q], id[q + nu + 2], id[q + nu + 1]); } };
  for (const s of [-1, 1]) { const c = [s * h.ey[0], h.ey[1], h.ey[2]], r = h.ey[3] * 1.0; grid((u, v) => { const a = u * 6.28319, b = v * 1.75; return [c[0] + r * Math.sin(b) * Math.cos(a), c[1] - r * Math.sin(b) * Math.sin(a), c[2] + r * Math.cos(b)]; }, 20, 14, (u, v, p) => [(p[0] - c[0]) / r, (p[1] - c[1]) / r, (p[2] - c[2]) / r, 0, 0, 0, 0, 2]); }
  if (L.cap) { const C = h.C, rim = (a) => 1.632 + .019 * Math.cos(a), at = (a, v, up) => { const q = cl(v, 0, 1) * 1.5708, y0 = rim(a), tp = C[1] + h.rad([0, 1, 0]) + .010 + up, e = Math.sin(q), y = y0 + (tp - y0) * e, d = norm([Math.sin(a), (y0 - C[1]) / .1, Math.cos(a)]), rr = h.rad(d) * Math.hypot(d[0], d[2]) + .006 + up, k = Math.pow(Math.max(0, 1 - Math.pow(e, 2.9)), .5); return [C[0] + Math.sin(a) * rr * k, y, C[2] + Math.cos(a) * rr * k + .004 * e * (1 - e)]; };
    grid((u, v) => at(u * 6.28319, v, 0), 48, 16, (u, v, p) => [u, v, 0, 0, 0, 0, 0, 3]); grid((u, v) => at(-u * 6.28319, v * .10, -.003), 48, 2, () => [0, 0, 0, 0, 0, 1, 0, 3]);
    const vis = (up) => (u, v) => { const a = (u - .5) * 2.35, b = at(a, .02, 0), t = Math.pow(Math.max(0, Math.cos(a * 1.336)), .42), o = .072 * t; return [b[0] * (1 + .10 * v * t), b[1] - .010 * v - .010 * Math.pow(Math.abs(a) / 1.17, 2) * v * t + up - .004 * v * v, b[2] + o * v]; };
    grid((u, v) => vis(.0015)(1 - u, v), 30, 8, () => [0, 0, 0, 0, 0, 0, 0, 3]); grid(vis(-.0015), 30, 8, () => [0, 0, 0, 0, 0, 1, 0, 3]);
    grid((u, v) => add(at((u - .5) * .74, .20 + v * .24, .0014), [0, 0, 0]), 10, 5, (u, v) => [u, v, 0, 0, 0, 0, 0, 4]); }
  return { V: new Float32Array(V), ix: new Uint32Array(ix) };
}

/* ---- cards: narrow ribbons, each painted with a few single hairs. Those that sit on the head are bent once, here ----
   place 3, along 3, outwards 3, across, along 0-1, chance, hairs on the card, depth, colour */
const CF = 15;
function growOn(h, L) {
  const out = [], idx = [], R = rng(7), P = h.P, N = h.N, M = h.M, ix = h.ix, cap = L.cap ? (p) => p[1] > 1.632 + .019 * Math.cos(Math.atan2(p[0], p[2] - h.C[2])) + .002 : () => false;
  const card = (pts, nrm, wd, strands, dep, col) => { const n = pts.length, sd = R(), b = out.length / CF; for (let i = 0; i < n; i++) { const t = norm(sub(pts[Math.min(n - 1, i + 1)], pts[Math.max(0, i - 1)])), o = nrm[i], s = norm(cross(t, o)), u = i / (n - 1), w = wd * (typeof dep === 'function' ? 1 : 1) / 2; for (const k of [-1, 1]) out.push(...add(pts[i], mul(s, k * w)), ...t, ...o, k, u, sd, strands, dep, col); if (i) { const q = b + i * 2; idx.push(q - 2, q - 1, q, q - 1, q + 1, q); } } };
  /* places on the skin where field f is above 0, evenly by area */
  const scatter = (f, n, lim) => { const a = []; let sum = 0; for (let i = 0; i < ix.length; i += 3) { const x = ix[i], y = ix[i + 1], z = ix[i + 2]; if (Math.max(M[x * 7 + f], M[y * 7 + f], M[z * 7 + f]) <= lim) continue; const p = [x, y, z].map((v) => [P[v * 3], P[v * 3 + 1], P[v * 3 + 2]]), ar = len(cross(sub(p[1], p[0]), sub(p[2], p[0]))); sum += ar; a.push([sum, x, y, z]); } const o = []; for (let k = 0; k < n * 1.6 && o.length < n; k++) { const s = R() * sum; let lo = 0, hi = a.length - 1; while (lo < hi) { const m = (lo + hi) >> 1; if (a[m][0] < s) lo = m + 1; else hi = m; } let u = R(), v = R(); if (u + v > 1) { u = 1 - u; v = 1 - v; } const w = 1 - u - v, [, x, y, z] = a[lo], q = (A, st, c) => A[x * st + c] * w + A[y * st + c] * u + A[z * st + c] * v, g = q(M, 7, f); if (g < lim) continue; o.push({ p: [q(P, 3, 0), q(P, 3, 1), q(P, 3, 2)], n: norm([q(N, 3, 0), q(N, 3, 1), q(N, 3, 2)]), g }); } return o; };
  const flat = (d, n) => norm(sub(d, mul(n, dot(d, n)))), K = h.G.k.map((i) => [0, 1, 2].map((c) => P[i * 3 + c])), [nose, chin, , mr, , sub0] = K, mx = Math.abs(mr[0]), my = mr[1];
  const fur = (r, d0, d1, l, wd, st, seg, dep, col) => { const p = [], n = []; for (let i = 0; i <= seg; i++) { const t = i / seg; p.push(add(add(r.p, mul(r.n, -.0006)), add(mul(d0, l * t * (1 - t * .5)), mul(d1, l * t * t * .5)))); n.push(r.n); } card(p, n, wd, st, dep, col); };
  /* eyebrows */
  const man = L.who === 'm'; for (const r of scatter(1, man ? 760 : 560, .0001)) { const s = r.p[0] < 0 ? -1 : 1, x = Math.abs(r.p[0]), t = sm(.012, .045, x), d = flat([s * (.35 + t), .75 - 1.05 * t, 0], r.n); fur(r, norm(add(d, mul(r.n, .28))), flat([s, -.35, 0], r.n), (man ? .0085 : .0068) * (.8 + .4 * R()), .0009, 1, 4, .5, 2); }
  /* eyelashes along the edge of the lids */
  h.G.lid.forEach((l, q) => { const up = q % 2 === 0, s = q < 2 ? -1 : 1, E = l.map((e) => [0, 1, 2].map((c) => P[e[0] * 3 + c] + e[(L.fit ? 4 : 1) + c])), c = [s * h.ey[0], h.ey[1], h.ey[2]], n = up ? 84 : 24; for (let k = 0; k < n; k++) { const u = (.04 + .92 * (k + R()) / n) * (E.length - 1), i = Math.min(E.length - 2, Math.floor(u)), p = mix(E[i], E[i + 1], u - i), o = norm(sub(p, c)), sd = norm(add([o[0] * 1.1, up ? .10 : -.30, 1], [0, 0, 0])); fur({ p: add(p, mul(o, .0006)), n: [0, up ? 1 : -1, .3] }, sd, norm(add(mul(sd, .6), [0, up ? .8 : -.4, 0])), (up ? (man ? .0050 : .0072) : .0030) * (.75 + .5 * R()), .0007, 1, 3, .3, 3); } });
  /* beard and moustache: 1 stubble, 2 short, 3 full */
  if (man && L.beard) { const lv = L.beard, N0 = [0, 1500, 3200, 5200][lv], A = scatter(3, N0, .0001), B2 = scatter(3, N0 * 1.6, .0001).filter((r) => r.p[1] > my + .0035 && Math.abs(r.p[0]) < mx + .007); for (const r of A.concat(B2)) { const [x, y, z] = r.p, s = x < 0 ? -1 : 1, ax = Math.abs(x), ms = y > my + .0035 && ax < mx + .007, edge = sm(0, .006, r.g), low = sm(my + .004, chin[1] + .004, y), front = sm(-.01, .05, z);
      if (ms) { const d = flat([s * (.35 + 1.2 * sm(0, mx, ax)), -1, 0], r.n); fur(r, norm(add(d, mul(r.n, .45))), norm([s * .8, -.9, .1]), [0, .0025, .009, .0150][lv] * (.8 + .4 * R()), .0022, 3, 5, R(), 1); continue; }
      const l = lv === 1 ? .0028 : (lv === 2 ? .006 + .008 * low * front : .0075 + .013 * low + .019 * low * front) * (.40 + .60 * edge) * (.75 + .5 * R()), d = norm(add(flat([s * .10 + (R() - .5) * .5, -1, .12 + (R() - .5) * .5], r.n), mul(r.n, .95 - .20 * low)));
      fur(r, d, norm([-x * 4 + (R() - .5) * .5, -1, .25 * front + (R() - .5) * .4]), l, lv === 1 ? .0012 : .0030, lv === 1 ? 2 : 4, lv === 3 ? 6 : 4, R(), 1); } }
  /* hair on the head */
  const st = L.hair, C = h.C, dirOf = (p) => norm(sub(p, C)), on = (d, up) => add(C, mul(d, h.rad(d) + up));
  if (st === 'buzz' || st === 'short') for (const r of scatter(2, 7000, 0)) { if (cap(r.p)) continue; const d = flat([0, -.35 - r.p[1] * 0, r.p[1] > 1.68 ? 1 : .2 - 1.2 * sm(-.02, -.07, r.p[2])], r.n), f = sm(0, .02, r.g); fur(r, norm(add(d, mul(r.n, .8))), d, (.0035 + (st === 'short' ? .010 : .0075) * f * sm(1.58, 1.67, r.p[1])) * (.8 + .4 * R()), .0022, 3, 3, R(), 0); }
  let T = { tail: [0, 1.668, -.112], bun: [0, 1.660, -.114], low: [0, 1.538, -.084], braid: [0, 1.548, -.088] }[st]; if (T) { const q = on(dirOf(T), st === 'bun' ? .002 : .003); T[0] = 0; T[1] = q[1]; T[2] = q[2]; }
  if (T) { const td = dirOf(T); for (const r of scatter(2, 4600, -.0005)) { if (cap(r.p)) continue; const a = dirOf(r.p), s = (a[0] + (R() - .5) * .02) < 0 ? -1 : 1, low = st === 'low' || st === 'braid', a2 = low && a[1] > .55 ? norm(sub(a, [s * .075 * sm(.42, .05, Math.abs(a[0])), 0, 0])) : a, W = low && a[1] > .1 ? norm([s * 1.0, .10 + .16 * R(), -.36]) : norm(add(add(a, td), [s * .1, .1, 0])), ry = R(), lift = .0008 + .0052 * ry, p = [], n = [], bl = low && a[1] > .1 ? 1 : .8;
      for (let i = 0; i <= 13; i++) { const t = i / 13, x = norm(mix(mix(a2, W, t * bl), mix(W, td, t), t)), hu = Math.sin(Math.PI * Math.min(1, t * 1.15)); p.push(on(x, -.001 + lift * Math.min(1, t * 6) + .0075 * hu * ry * (low ? 1.2 : .5) - .002 * t + L.wave * .0014 * Math.sin(t * 26 + r.p[2] * 90))); n.push(x); }
      card(p, n, .0056, 7, lift / .006, 0); } }
  return { V: new Float32Array(out), ix: new Uint32Array(idx), T, dirOf, on };
}
/* ---- hanging hair: a few chains of points that fall, swing and lie on the body; thousands of cards follow them on the graphics chip ---- */
const NN = 12, NP = 48, at = (S, b, v) => add(S.P[b], mv(S.R[b], sub(v, J[b])));
function roots(L, h) {
  const o = [], ln = L.len, st = L.hair, T = h.G2.T;
  if (st === 'tail' || st === 'low' || st === 'braid') { const n = st === 'braid' ? 1 : 9, d = st === 'tail' ? [0, .12, -1] : [0, -.85, -.55]; for (let i = 0; i < n; i++) { const a = i * 2.4, r = n > 1 ? .0085 * Math.sqrt(i / n) : 0, u = [r * Math.sin(a), r * Math.cos(a) * (st === 'tail' ? 1 : .5), 0]; o.push({ r: add(T, u), d: norm(add(d, mul(u, st === 'tail' ? 26 : 16))), l: (.09 + .46 * ln) * (1 + .05 * Math.sin(i * 3.7)) }); } }
  if (st === 'loose') for (let i = 0; i < 44; i++) { const g = i % 2 ? 1 : -1, row = Math.floor(i / 2) % 2, t = Math.floor(i / 4) / 10.5, bk = sm(.45, .95, t), y = row ? 1.25 : .30, z = .74 - 1.55 * t, d0 = norm([g * (row ? .13 : .72 - .45 * bk), y * (1 - .25 * t), z * (row ? 1 : .86)]), out = norm([g * (1 - .9 * bk), -.30, row ? -.10 - 1.0 * t * t : -.45 - .7 * t]), tn = norm(sub(out, mul(d0, dot(out, d0)))); o.push({ r: h.G2.on(d0, .003), d: tn, l: (row ? .275 : .205) + .42 * ln, wide: 1, dir: d0 }); }
  /* short: long on top and brushed back to the side, the rest is cropped */
  if (st === 'short') for (let i = 0; i < 30; i++) { const a = i % 6, b = Math.floor(i / 6), d0 = norm([(a - 2.5) * .24, 1, .80 - .36 * b]), out = norm([.55 + .1 * a, .35, -.95]), tn = norm(add(sub(out, mul(d0, dot(out, d0))), mul(d0, .22 * (b < 2 ? 1 : .4)))); o.push({ r: h.G2.on(d0, .001), d: tn, l: .062 - .006 * b + .03 * ln, wide: 1, dir: d0 }); }
  return o; }
function balls(S, L) { const c = L.who === 'f' && L.top ? .008 + .048 * L.chest : .0, m = L.who === 'm' ? .010 : 0, o = [['neck', [0, 1.50, -.033], .054], ['neck', [0, 1.455, -.038], .058], ['chest', [0, 1.40, -.045], .072], ['chest', [0, 1.30, -.02], .112], ['chest', [0, 1.19, -.005], .108], ['lum', [0, 1.08, -.005], .098], ['root', [0, .96, -.02], .112]];
  for (const s of [-1, 1]) { const S2 = s < 0 ? 'R' : 'L'; o.push(['clav' + S2, [s * .085, 1.395, -.035], .060], ['clav' + S2, [s * .045, 1.425, -.040], .050], ['dlt' + S2, [s * .150, 1.375, -.025], .056], ['chest', [s * .075, 1.32, -.035], .090], ['chest', [s * .078, 1.232, .048 + c * .75], .066], ['chest', [s * .065, 1.315, .034], .066], ['chest', [s * .060, 1.375, .000], .055], ['lum', [s * .060, 1.10, .035], .070], ['root', [s * .085, .91, -.045], .095]); }
  o.push(['chest', [0, 1.250, .040 + c * .4], .070]); return o.map(([b, v, r]) => [...at(S, b, v), r + m + .006]); }
const boxes = (props) => props.filter((q) => (q[0] === 'pad' || q[0] === 'box') && Math.min(q[3][0], q[3][2]) > .09).slice(0, 5);
/* Each point is pulled down, then set back to its distance from the one above. What that correction takes from a point is given to the one above it
   (dynamic follow-the-leader), and a touch with the body takes speed away, so the hair swings and settles and never whips up by itself. */
function relax(ch, S, L, R0, h0, dt, n, props) {
  const bl = balls(S, L), bx = boxes(props), fast = !n, k = n || 2, h = fast ? Math.min(.034, dt) / k : 0, HT = SL.T3(S.R.head), HR = S.R.head, hc = at(S, 'head', h0.C), HE = h0.HE.map((v) => v + .004), damp = Math.exp(-4.5 * h), g = 9.8 * h * h, far = Math.max(...HE) ** 2;
  ch.forEach((c, q) => { const z = R0[q], r = at(S, 'head', z.r), d = norm(mv(HR, z.d)), wide = z.wide, near = wide && z.l > .16, SG = (i) => !near ? z.l / (NN - 1) : i <= 6 ? .0215 : (z.l - .129) / (NN - 7);
    if (!c.p) { c.p = []; for (let i = 0; i < NN; i++) { const t = Math.min(1, i / 3); c.p.push(i ? add(c.p[i - 1], mul(norm(add(mul(d, 1 - t), [0, -t, 0])), SG(i))) : r); } c.v = c.p.map(() => [0, 0, 0]); }
    const P = c.p, V = c.v, r0 = P[0];
    for (let it = 1; it <= k; it++) { P[0] = fast ? mix(r0, r, it / k) : r; P[1] = add(P[0], mul(d, SG(1)));
      for (let i = 1; i < NN; i++) { const sg = SG(i), first = i === 1, p = P[i], v = V[i], a = P[i - 1], b = first ? a : P[i - 2], ox = p[0], oy = p[1], oz = p[2]; let x = ox, y = oy, w = oz;
        if (!first) { if (fast) { x += v[0]; y += v[1] - g; w += v[2]; } else y -= .010; const st = (wide ? (i < 5 ? .05 : .015) : i < 4 ? .16 : .03) * (fast ? .5 : .35); if (near && i > 1 && i < 6) { const e = [ox - hc[0], oy - hc[1], oz - hc[2]], m = Math.hypot(...e) || 1; x -= e[0] / m * .004 * (fast ? .5 : 1); y -= e[1] / m * .001; w -= e[2] / m * .004 * (fast ? .5 : 1); } x += (2 * a[0] - b[0] - x) * st; y += (2 * a[1] - b[1] - y) * st; w += (2 * a[2] - b[2] - w) * st; }
        const ex = x - a[0], ey = y - a[1], ez = w - a[2], l = Math.sqrt(ex * ex + ey * ey + ez * ez) || 1, nx = a[0] + ex * sg / l, ny = a[1] + ey * sg / l, nz = a[2] + ez * sg / l;
        if (fast && i > 2) { const u = V[i - 1]; u[0] += (x - nx) * .85; u[1] += (y - ny) * .85; u[2] += (w - nz) * .85; const m = Math.hypot(u[0], u[1], u[2]), lim = 4 * h; if (m > lim) { u[0] *= lim / m; u[1] *= lim / m; u[2] *= lim / m; } }
        x = nx; y = ny; w = nz; let hit = 1; const x1 = x, y1 = y, z1 = w;
        { const dx = x - hc[0], dy = y - hc[1], dz = w - hc[2]; if (dx * dx + dy * dy + dz * dz < far) { const u0 = HT[0] * dx + HT[1] * dy + HT[2] * dz, u1 = HT[3] * dx + HT[4] * dy + HT[5] * dz, u2 = HT[6] * dx + HT[7] * dy + HT[8] * dz, lo = u1 < -.03 ? .86 : 1, m = Math.hypot(u0 / (HE[0] * lo), u1 / HE[1], u2 / HE[2]); if (m < 1) { const e = 1 / (m || 1); x = hc[0] + dx * e; y = hc[1] + dy * e; w = hc[2] + dz * e; hit = .35; } } }
        for (let o = 0; o < bl.length; o++) { const B0 = bl[o], dx = x - B0[0], dy = y - B0[1], dz = w - B0[2], m = dx * dx + dy * dy + dz * dz, R = B0[3]; if (m < R * R) { const e = R / (Math.sqrt(m) || 1); x = B0[0] + dx * e; y = B0[1] + dy * e; w = B0[2] + dz * e; hit = .35; } }
        for (const [, C, m, wd] of bx) { const e = [x - C[0], y - C[1], w - C[2]], u = [0, 1, 2].map((j) => m[j] * e[0] + m[3 + j] * e[1] + m[6 + j] * e[2]), gp = u.map((v2, j) => wd[j] + .012 - Math.abs(v2)); if (gp[0] > 0 && gp[1] > 0 && gp[2] > 0) { const j = gp[0] < gp[1] ? (gp[0] < gp[2] ? 0 : 2) : gp[1] < gp[2] ? 1 : 2; u[j] += (u[j] < 0 ? -1 : 1) * gp[j]; const t = mv(m, u); x = C[0] + t[0]; y = C[1] + t[1]; w = C[2] + t[2]; hit = .35; } }
        if (y < .022) { y = .022; hit = .3; }
        P[i] = [x, y, w]; if (fast) { const s2 = damp * hit; V[i] = [(x1 - ox) * s2, (y1 - oy) * s2, (z1 - oz) * s2]; } } } });
}
/* cards that follow the chains: which rows (3) and how much of each (3), sideways place 3, across, from and to along the row, chance, hairs, width */
const GF = 15;
function follow(L, h, R0) {
  const o = [], ix = [], R = rng(11), st = L.hair, wv = L.wave; let n = 0; const add1 = (g, w, off, t0, t1, hairs, wd, sg) => { const sd = R(), b = o.length / GF; for (let i = 0; i <= sg; i++) for (const k of [-1, 1]) o.push(...g, ...w, ...off, k, t0 + (t1 - t0) * i / sg, sd, hairs, wd, (i / sg)); for (let i = 0; i < sg; i++) { const q = b + i * 2; ix.push(q, q + 1, q + 2, q + 1, q + 3, q + 2); } n++; };
  const disc = (r) => { const a = R() * 6.283, q = r * Math.sqrt(R()); return [q * Math.cos(a), q * Math.sin(a), R()]; };
  if (st === 'tail' || st === 'low') for (let i = 0; i < 900; i++) { const a = Math.floor(R() * 9), b = Math.floor(R() * 9), t = R(); add1([a, b, b], [t, 1 - t, 0], disc(st === 'low' ? .0095 : .0080), 0, 1 - .16 * R() * R(), 6, .0055, 16); }
  if (st === 'braid') for (let k = 0; k < 3; k++) for (let i = 0; i < 420; i++) { const t = R() * .86; add1([k, k, k], [1, 0, 0], disc(.0068), t, Math.min(1, t + .16 + .1 * R()), 5, .0040, 7); }
  if (st === 'bun') for (let i = 0; i < 900; i++) { const t = R() * .9; add1([0, 0, 0], [1, 0, 0], disc(.0098), t, Math.min(1, t + .10 + .12 * R()), 5, .0045, 8); }
  if (st === 'loose' || st === 'short') { const sh = st === 'short', N = sh ? 1500 : 2700, dirs = R0.map((r) => r.dir); for (let i = 0; i < N; i++) { /* a place on the scalp and the three nearest chains on its side of the parting */
      const g = R() < .5 ? -1 : 1; let d; if (sh) d = norm([(R() - .5) * 1.5, 1, .92 - 1.75 * R()]); else { const y = .02 + 1.25 * R(); d = norm([g * (.02 + 1.0 * Math.sqrt(Math.max(0, 1 - y * y * .55)) * R()), y, .82 - 1.72 * R()]); if (d[1] < .10 && d[2] > .1) { i--; continue; } if (d[2] > .52 && d[1] < .62) { i--; continue; } }
      const s = dirs.map((q, j) => [sh || d[2] < -.35 || (q[0] < 0) === (g < 0) ? len(sub(q, d)) : 9, j]).sort((a, b) => a[0] - b[0]).slice(0, 3), w = s.map(([e]) => 1 / (.03 + e * e)), u = w[0] + w[1] + w[2], W = w.map((v) => v / u), r = add(add(mul(R0[s[0][1]].r, W[0]), mul(R0[s[1][1]].r, W[1])), mul(R0[s[2][1]].r, W[2])), up = R(); add1(s.map((q) => q[1]), W, [...sub(h.G2.on(d, -.001 + .008 * up), r)], 0, 1 - .20 * R() * R(), 7, sh ? .0052 : .0066, sh ? 10 : 18); } }
  return { V: new Float32Array(o), ix: new Uint32Array(ix), n };
}
const RD = new Float32Array(64 * NP * 4);
/* rows for the graphics chip: every chain as NP points */
function rows(ch, S, L, h) {
  const st = L.hair, sp = (P, u) => { const x = cl(u, 0, 1) * (P.length - 1), i = Math.min(P.length - 2, Math.floor(x)), f = x - i, a = P[Math.max(0, i - 1)], b = P[i], c = P[i + 1], d = P[Math.min(P.length - 1, i + 2)]; return [0, 1, 2].map((k) => b[k] + .5 * f * (c[k] - a[k] + f * (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k] + f * (3 * (b[k] - c[k]) + d[k] - a[k])))); }, put = (r, i, p) => { const o = (r * NP + i) * 4; RD[o] = p[0]; RD[o + 1] = p[1]; RD[o + 2] = p[2]; };
  if (st === 'bun') { const c = add(h.G2.T, [0, .004, -.016]); for (let i = 0; i < NP; i++) { const u = i / (NP - 1), a = u * 6.2832 * 2.3, r = .0235 - .017 * u, y = -.004 + .020 * u; put(0, i, at(S, 'head', add(c, [r * Math.cos(a), r * Math.sin(a) * .88 + y * .35, -y * .8]))); } return 1; }
  if (st === 'braid') { const P = ch[0].p, M = R0len(ch) * 46; for (let i = 0; i < NP; i++) { const u = i / (NP - 1), c = sp(P, u), t = norm(sub(sp(P, Math.min(1, u + .03)), sp(P, Math.max(0, u - .03)))), n = norm(cross(t, Math.abs(t[1]) > .95 ? mv(S.R.head, [0, 0, 1]) : [0, 1, 0])), b = cross(t, n), g = (1 - .35 * u) * sm(-.05, .06, u) * (u > .88 ? sm(1.02, .88, u) : 1); for (let k = 0; k < 3; k++) { const f = u * M + k * 2.0944; put(k, i, add(c, add(mul(n, .0125 * g * Math.sin(f)), mul(b, .0070 * g * Math.sin(2 * f))))); } } return 3; }
  ch.forEach((c, r) => { const P = c.p, n = P.length, A = [0]; for (let i = 1; i < n; i++) A.push(A[i - 1] + Math.hypot(P[i][0] - P[i - 1][0], P[i][1] - P[i - 1][1], P[i][2] - P[i - 1][2])); let j = 0; for (let i = 0; i < NP; i++) { const a = A[n - 1] * i / (NP - 1); while (j < n - 2 && A[j + 1] < a) j++; put(r, i, sp(P, (j + (a - A[j]) / (A[j + 1] - A[j] || 1)) / (n - 1))); } }); return ch.length;
}
const R0len = (ch) => { let l = 0; const P = ch[0].p; for (let i = 1; i < P.length; i++) l += len(sub(P[i], P[i - 1])); return l; };
function hair(fig, S, L, h, fixed, props) {
  if (L.hair === 'buzz') return null; const t = performance.now(), R0 = h.R0; let st = fig.hs; const dt = st ? (t - st.t) / 1000 : 9;
  if (fixed || !st || st.L !== L || dt > .3) { st = fig.hs = { L, ch: R0.map(() => ({})), t }; if (R0.length) relax(st.ch, S, L, R0, h, 0, 40, props); } else if (dt > 0) { relax(st.ch, S, L, R0, h, dt, 0, props); st.t = t; }
  return rows(st.ch, S, L, h);
}
/* everything that belongs to one look */
function make(L) { const h = head(L); h.mesh = mesh(h, L); h.G2 = growOn(h, L); h.R0 = roots(L, h); h.fol = L.hair === 'buzz' ? null : follow(L, h, h.R0); return h; }
const tie = (S, L, h) => { if (L.hair !== 'tail' && L.hair !== 'low') return []; const d = L.hair === 'tail' ? [0, .12, -1] : [0, -.85, -.55], f = SL.frame([0, 1, 0], norm(mv(S.R.head, d))); return [['tor', at(S, 'head', add(h.G2.T, mul(d, .006))), f, [.0125, .0125, .016], [.10, .10, .11], .15, 'nofit']]; };
window.LOOK = { foot, HAIR, SKIN, EYES, FACE, START, READY, fill, build, bodyKey, headKey, make, hair, tie, NP, CF, GF, RD };
})();

;
/* Poses. Every pose is written as joint angles in degrees: e = the easier version, f = the full one, x = the common mistake.
   Angles come from the research table; src says how each one is known: m = measured in this pose, s = measured in a similar pose, c = custom, how it is taught */
(function () {
'use strict';
const { mix, add, sub, mul, mv, mm, RX, RY, RZ, eul, len, norm, cross, I3 } = window.SL, J = window.BODY.joints, D = Math.PI / 180;
const UP = [0, 1, 0], sd = (k) => k < 0 ? 'R' : 'L';
const T1 = len(sub(J.thighR, J.shankR)), T2 = len(sub(J.shankR, J.footR)), A1 = len(sub(J.uarmR, J.farmR)), A2 = len(sub(J.farmR, J.handR)), HIP0 = [0, J.thighR[1], J.thighR[2]];
/* a leg from its joints. h = [forward, out, turned out], k = knee, a = foot towards the shin (+) or pointed (-), relative to the pelvis */
function leg(k, q, R0, H) {
  const s = sd(k), Q = mm(R0, mm(RY(0), mm(RX(-q.h[0] * D), mm(RZ(k * q.h[1] * D), RY(k * q.h[2] * D))))), th = mv(Q, norm(sub(J['shank' + s], J['thigh' + s]))), z = mv(Q, [0, 0, 1]), C = add(H, mul(th, T1));
  const Q2 = mm(Q, RX(q.k * D)), sh = mv(Q2, norm(sub(J['foot' + s], J['shank' + s]))), A = add(C, mul(sh, T2)), FR = mm(Q2, mm(RX(-(q.a || 0) * D), RZ(k * (q.r || 0) * D)));
  return { ank: A, pole: q.k < 3 ? z : norm(sub(C, mul(add(H, A), .5))), R: FR, toeR: mm(FR, RX(-(q.t || 0) * D)) };
}
const plant = (k, q) => { const FY = mm(RY(k * (q.yaw || 0) * D), RX((q.pitch || 0) * D)); return { ank: q.at, pole: q.pole ? norm(q.pole) : norm([Math.sin(k * (q.yaw || 0) * D), .05, Math.cos((q.yaw || 0) * D)]), R: FY, toeR: mm(RY(k * (q.yaw || 0) * D), RX((q.toe === undefined ? Math.min(0, q.pitch || 0) : q.toe) * D)) }; };
/* an arm: flat = the palm lies on something, dir = straight out from the shoulder, on = the palm lies on a leg, el = forearm on the floor */
const roundV = (k, v) => [k * v[0], v[1], v[2]];
/* where a lying palm is: place, which way the back of the hand looks, which way the fingers point */
function palm(k, q) { const L = (A1 + A2) * (q.l || .995);
  if (q.flat && q.c) return (P, R) => ({ at: add(P.chest, mv(R.chest, sub(roundV(k, q.flat), J.chest))), n: mv(R.chest, norm(roundV(k, q.n || UP))), dir: mv(R.chest, norm(roundV(k, q.d || [0, 0, 1]))) });
  if (q.flat) { const o = { at: roundV(k, q.flat), n: norm(roundV(k, q.n || UP)), dir: norm(roundV(k, q.d || [0, 0, 1])) }; return () => o; }
  if (q.on) return (P, R) => { const s = q.x ? sd(-k) : sd(k), a = P[q.on + s], b = P[(q.on === 'thigh' ? 'shank' : 'foot') + s], d = norm(sub(b, a)), f = mv(R[q.on + s], [k * (q.s || 0), 0, q.b ? -1 : 1]), n = norm(sub(f, mul(d, f[0] * d[0] + f[1] * d[1] + f[2] * d[2]))), dv = norm(add(d, mul(cross(n, d), k * (q.a || 0)))); return { at: add(mix(a, b, q.t), mul(n, q.o || .066)), n, dir: q.v ? mul(dv, -1) : dv }; };
  return (P, R) => { const u = norm(roundV(k, q.dir)), g = q.w ? u : mv(R.chest, u); return { at: add(add(P['uarm' + sd(k)], mul(g, L + .07)), [0, -.012, 0]), n: UP, dir: g }; }; }
function arm(k, q, S0) {
  const o = { up: q.up || 0, fwd: q.fwd || 0, pole: q.pole ? roundV(k, q.pole) : [k * .4, 0, -1] }; if (q.tw !== undefined) o.tw = q.tw;
  if (q.mix) { const [a, b, t] = q.mix, x = palm(k, a), y = palm(k, b), u = arm(k, a), v = arm(k, b); o.up = lerp(u.up, v.up, t); o.fwd = lerp(u.fwd, v.fwd, t); o.pole = lerp(u.pole, v.pole, t); if (u.space) o.space = u.space; o.flat = (P, R) => { const m = x(P, R), n = y(P, R); return { at: add(mix(m.at, n.at, t), [0, .05 * Math.sin(Math.PI * t), 0]), n: norm(mix(m.n, n.n, t)), dir: norm(mix(m.dir, n.dir, t)) }; }; return o; }
  if (q.flat || q.on || q.palm) { if (q.c) { o.space = 'chest'; o.pole = q.pole ? roundV(k, q.pole) : [k, -.4, -.3]; } o.flat = palm(k, q); return o; }
  if (q.dir) { const L = (A1 + A2) * (q.l || .995); o.hand = (P, R) => { const u = norm(roundV(k, q.dir)), g = q.w ? u : mv(R.chest, u); return add(P['uarm' + sd(k)], mul(g, L)); }; return o; }
  if (q.el) { const at = [k * q.el[0], .026, q.el[1] + A2 + .07]; o.flat = () => ({ at, n: UP, dir: [0, 0, 1] }); o.pole = [k * .15, -1, -.35]; return o; }
  o.hand = [k * .235, .885, .02]; o.space = 'chest'; return o;
}
/* numbers between two versions; the kind of support has to be the same in both */
const lerp = (a, b, t) => t <= 0 || a === b ? a : t >= 1 ? b : typeof a === 'number' && typeof b === 'number' ? a + (b - a) * t : Array.isArray(a) && Array.isArray(b) ? a.map((v, i) => lerp(v, b[i], t)) : a && b && typeof a === 'object' && typeof b === 'object' ? Object.fromEntries([...new Set([...Object.keys(a), ...Object.keys(b)])].map((k) => [k, a[k] === undefined ? (typeof b[k] === 'number' ? b[k] * t : b[k]) : b[k] === undefined ? (typeof a[k] === 'number' ? a[k] * (1 - t) : a[k]) : lerp(a[k], b[k], t)])) : t < .5 ? a : b;
const v3 = (a) => (a || [0, 0, 0]).map((v) => v * D);
const kindOf = (a) => a.flat ? 'f' + (a.c || '') : a.on ? 'o' + a.on : a.palm ? 'p' : 'd';
/* a whole pose between two versions */
function between(a, b, t) { const q = lerp(a, b, t); if (t > 0 && t < 1) for (const s of ['R', 'L']) { const x = a['a' + s] || a.a, y = b['a' + s] || b.a; if (x && y && kindOf(x) !== kindOf(y)) q['a' + s] = { mix: [x, y, t] }; } return q; }
function make(q, out, y) {
  const o = { hip: add(q.hip, [0, y || 0, 0]), pelvis: v3(q.pel), lum: v3(q.lum), chest: v3(q.chest), head: v3(q.head) }, R0 = eul(o.pelvis);
  for (const k of [-1, 1]) { const s = sd(k), l = q['l' + s] || q.l, a = q['a' + s] || q.a || {}, H = add(o.hip, mv(R0, sub(J['thigh' + s], HIP0))); o['foot' + s] = l.at ? plant(k, l) : leg(k, l, R0, H); o['arm' + s] = arm(k, a); }
  (q.gear || []).forEach((g) => g(out, o)); return o;
}
const MAT = [.52, .55, .74], mat = (z, l, w) => (out) => out.push(['box', [0, .006, z || 0], I3, [w || .36, .006, l || .95], MAT, .06, 'nofit']), matX = (out) => out.push(['box', [0, .006, 0], I3, [1.0, .006, .36], MAT, .06, 'nofit']);
const BLK = [.80, .70, .56], block = (x, z, h, r) => (out) => out.push(['box', [x, .012 + h / 2, z], r ? RY(r) : I3, [.055, h / 2, .11], BLK, .06]), pillow = (x, y, z, a, b, c) => (out) => out.push(['pad', [x, y, z], I3, [a, b, c], [.86, .83, .90], .05]);
const wall = (z) => (out) => out.push(['box', [0, .85, z], I3, [.70, .85, .02], [.86, .87, .84], .05, 'nofit']), wallX = (x) => (out) => out.push(['box', [x, .85, 0], I3, [.02, .85, .55], [.86, .87, .84], .05, 'nofit']);
const foot = (x, z, yaw, o) => Object.assign({ at: [x, .086, z], yaw: yaw || 0 }, o), both = (x, z, yaw, o) => ({ lR: foot(-x, z, yaw, o), lL: foot(x, z, yaw, o) });
const PRAY = { c: 1, flat: [.0035, 1.285, .185], n: [1, 0, 0], d: [-.12, 1, .25], pole: [1, -.35, -.25] };
window.YK = { make, lerp: between, leg, plant, arm, mat, matX, block, pillow, wall, wallX, foot, both, PRAY, D, J, T1, T2, A1, A2, sd, HIP0 };
})();

;
/* The first 25 poses. w = muscles that work (share of their strongest pull, from studies), feel = what you should notice */
(function () {
'use strict';
const { PRAY, foot, both, mat, matX, block, pillow, wall } = YK, P = {}, M = mat(), DOWN = { dir: [.10, -1, .06], l: .995 };
const L2 = (l) => ({ lR: l, lL: l }), A2 = (a) => ({ aR: a, aL: a }), knees = { on: 'thigh', t: .70, s: .15, o: .064 };
P.mountain = { name: 'Mountain', kind: 'stand', src: 'm', yaw: -28, does: 'Stand tall', feel: 'Weight even on both feet', stop: 'Dizzy? Open your eyes and hold a wall.', steps: ['Feet under your hips.', 'Grow tall through the top of your head.', 'Palms together. Breathe.'], easy: 'Feet wider apart', full: 'Feet together', w: { quads: .10, gmax: .08, abs: .08 },
  e: { ...both(.11, -.045, 6), hip: [0, .90, -.045], a: PRAY, fit: { v: ['hip.1'], t: { kL: 2 } } }, f: { ...both(.055, -.045, 2), hip: [0, .90, -.045], a: PRAY, fit: { v: ['hip.1'], t: { kL: 1 } } } };
P.fold = { name: 'Standing forward fold', kind: 'stand', src: 'm', yaw: -76, does: 'Fold at the hips', feel: 'Back of both thighs', stop: 'Pain under the sitting bone? Bend your knees.', steps: ['Feet under your hips.', 'Bend your knees a little and tip your hips forward.', 'Let your head hang.'], easy: 'Knees bent, hands on the shins', full: 'Legs almost straight', wrong: ['Back rounds', 'Knees locked'], no: ['glaucoma', 'bones', 'pressure'], s: { hams: 0.5 }, w: { erec: .55, calf: .15, hams: .15 },
  e: { ...both(.09, -.05, 4), hip: [0, .84, -.09], pel: [78, 0, 0], lum: [20, 0, 0], chest: [16, 0, 0], head: [12, 0, 0], a: { on: 'shank', t: .16, s: .35, o: .060, pole: [1, .3, -.3] }, fit: { v: ['hip.1', 'hip.2', 'pel.0'], t: { hL: 72, kL: 28, cz: .015 } } },
  f: { ...both(.09, -.05, 4), hip: [0, .88, -.12], pel: [90, 0, 0], lum: [29, 0, 0], chest: [28, 0, 0], head: [14, 0, 0], a: { on: 'shank', t: .54, s: .35, o: .056, pole: [1, .3, -.3] }, fit: { v: ['hip.1', 'hip.2', 'pel.0'], t: { hL: 83, kL: 5, aL: -5.7 } } } };
P.cobra = { name: 'Cobra', kind: 'back', src: 'm', yaw: -78, lie: 1, does: 'Lift your chest', feel: 'Front of the belly, gently', stop: 'Pinch in the lower back? Come down lower.', steps: ['Lie on your front, hands under your shoulders.', 'Press the tops of your feet down.', 'Lift your chest. Elbows stay bent.'], easy: 'Low: just the chest', full: 'Higher, hips stay down', wrong: ['Shoulders at the ears', 'Hips lift off'], s: { abs: 0.5 }, w: { erec: .40, lats: .37, gmax: .15, triceps: .20 },
  e: { ...L2({ h: [-7, 4, 0], k: 2, a: -62 }), hip: [0, .13, -.32], pel: [83, 0, 0], lum: [-13, 0, 0], chest: [-12, 0, 0], head: [-14, 0, 0], a: { flat: [.21, .025, .12], pole: [.45, .25, -1] }, gnd: 1 },
  f: { ...L2({ h: [-15, 4, 0], k: 2, a: -62 }), hip: [0, .13, -.32], pel: [75, 0, 0], lum: [-25, 0, 0], chest: [-14, 0, 0], head: [-22, 0, 0], a: { flat: [.21, .025, .14], pole: [.45, .15, -1] }, gnd: 1 } };
P.sphinx = { name: 'Sphinx', kind: 'back', src: 's', yaw: -78, lie: 1, does: 'Rest on your forearms', feel: 'A soft bend in the lower back', stop: 'Pinch in the lower back? Move your elbows forward.', steps: ['Lie on your front.', 'Elbows under your shoulders, forearms on the mat.', 'Let your belly get heavy.'], easy: 'Elbows further forward', full: 'Elbows under the shoulders', w: { erec: .15, lats: .12 },
  e: { ...L2({ h: [-8, 4, 0], k: 2, a: -62 }), hip: [0, .13, -.34], pel: [82, 0, 0], lum: [-9, 0, 0], chest: [-12, 0, 0], head: [-10, 0, 0], a: { el: [.17, .02] }, fit: { v: ['chest.0', 'hip.1', 'aa.el.1'], t: { hl: .012, ey: .058, ez: .07 } } },
  f: { ...L2({ h: [-12, 4, 0], k: 2, a: -62 }), hip: [0, .13, -.34], pel: [78, 0, 0], lum: [-11, 0, 0], chest: [-16, 0, 0], head: [-14, 0, 0], a: { el: [.17, -.02] }, fit: { v: ['chest.0', 'hip.1', 'aa.el.1'], t: { hl: .012, ey: .058, ez: 0 } } } };
P.easy = { name: 'Easy seat', kind: 'sit', src: 'm', yaw: -32, does: 'Sit and breathe', feel: 'Weight on both sitting bones', stop: 'Knees hurt? Sit higher or stretch your legs.', steps: ['Cross your shins loosely.', 'Sit tall, hands on your knees.', 'Slow breath in, slow breath out.'], easy: 'Sit on a pillow', full: 'On the mat', w: { erec: .10, abs: .08 },
  e: { lR: { h: [88, 34, 56], k: 108, a: -14, r: 8 }, lL: { h: [88, 34, 56], k: 122, a: -14, r: 8 }, hip: [0, .22, -.12], pel: [2, 0, 0], lum: [1, 0, 0], chest: [4, 0, 0], a: knees, under: [0, -.15, .20, .15], gnd: .085, fit: { v: ['lR.h.0', 'lR.h.1', 'lR.h.2', 'lR.k', 'lL.h.0', 'lL.h.1', 'lL.h.2', 'lL.k'], t: { ayR: .092, ayL: .098, axR: .10, axL: -.12, kyR: .19, kyL: .19 } } },
  f: { lR: { h: [88, 34, 58], k: 112, a: -14, r: 8 }, lL: { h: [88, 34, 58], k: 126, a: -14, r: 8 }, hip: [0, .12, -.12], pel: [-5, 0, 0], lum: [3, 0, 0], chest: [8, 0, 0], head: [-3, 0, 0], a: knees, gnd: 1, fit: { v: ['lR.h.0', 'lR.h.1', 'lR.h.2', 'lR.k', 'lL.h.0', 'lL.h.1', 'lL.h.2', 'lL.k'], t: { ayR: .092, ayL: .098, axR: .10, axL: -.12, kyR: .15, kyL: .15 } } } };
P.squat = { name: 'Squat', kind: 'strong', src: 'm', yaw: -62, does: 'Sit back and down', feel: 'Front of the thighs', stop: 'Knee pain? Go less deep.', steps: ['Feet a bit wider than your hips.', 'Sit down between your knees.', 'Knees point where your toes point.'], easy: 'Half way', full: 'Deep, heels down', wrong: ['Knees fall in', 'Heels lift'], w: { quads: .55, gmax: .13, gmed: .20, erec: .20 },
  e: { ...both(.14, -.05, 16), hip: [0, .62, -.20], pel: [30, 0, 0], lum: [4, 0, 0], chest: [2, 0, 0], head: [-18, 0, 0], a: { dir: [.05, .10, 1], w: 1 }, fit: { v: ['hip.1', 'hip.2', 'pel.0'], t: { hL: 69.5, kL: 82.6, aL: 25.8, cz: .02 } } },
  f: { ...both(.15, -.05, 20), hip: [0, .38, -.22], pel: [36, 0, 0], lum: [12, 0, 0], chest: [6, 0, 0], head: [-26, 0, 0], a: { dir: [.05, .10, 1], w: 1 }, fit: { v: ['hip.1', 'hip.2', 'pel.0'], t: { hL: 102.6, kL: 126.9, aL: 38.7, cz: .03 } } },
  x: { ...both(.14, -.05, 16, { pole: [-.42, .05, 1] }), hip: [0, .60, -.17], pel: [34, 0, 0], lum: [16, 0, 0], chest: [12, 0, 0], head: [-18, 0, 0], a: { dir: [.05, .10, 1], w: 1 } } };
P.dog = { name: 'Downward dog', kind: 'stand', src: 's', yaw: -80, does: 'Push the floor away, hips up', feel: 'Back of the legs and shoulders', stop: 'Wrists hurt? Use your forearms or a chair.', steps: ['Start on hands and knees.', 'Lift your hips up and back.', 'Bend your knees until your back is long.'], easy: 'Knees bent, heels up', full: 'Long legs, heels sinking', wrong: ['Back rounds', 'Weight on the hands'], no: ['glaucoma', 'pressure', 'wrist'], s: { hams: 0.45 }, w: { lats: .35, delts: .35, triceps: .25, abs: .23, quads: .18 },
  e: { ...both(.10, -.60, 2, { at: [0, .125, -.60], pitch: 24, toe: 0 }), lR: foot(-.10, -.60, 2, { at: [-.10, .125, -.60], pitch: 24, toe: 0 }), lL: foot(.10, -.60, 2, { at: [.10, .125, -.60], pitch: 24, toe: 0 }), hip: [0, .76, -.36], pel: [128, 0, 0], lum: [-2, 0, 0], chest: [-2, 0, 0], head: [6, 0, 0], a: { flat: [.19, .025, .56], d: [.05, 0, 1], up: .35, pole: [1, -.2, -.6] }, fit: { v: ['hip.1', 'hip.2', 'pel.0'], t: { kL: 38, miss: 0, sL: 160 } } },
  f: { lR: foot(-.10, -.66, 2, { pitch: 0, toe: 0 }), lL: foot(.10, -.66, 2, { pitch: 0, toe: 0 }), hip: [0, .86, -.34], pel: [130, 0, 0], lum: [2, 0, 0], chest: [0, 0, 0], head: [8, 0, 0], a: { flat: [.19, .025, .56], d: [.05, 0, 1], up: .35, pole: [1, -.2, -.6] }, fit: { v: ['hip.1', 'hip.2', 'pel.0'], t: { kL: 3, miss: 0, sL: 165, aL: 26 } } },
  x: { lR: foot(-.10, -.66, 2, { pitch: 0, toe: 0 }), lL: foot(.10, -.66, 2, { pitch: 0, toe: 0 }), hip: [0, .84, -.30], pel: [96, 0, 0], lum: [30, 0, 0], chest: [28, 0, 0], head: [-20, 0, 0], a: { flat: [.19, .025, .50], d: [.05, 0, 1], up: .2, pole: [1, -.2, -.6] } } };
P.lunge = { name: 'Low lunge', kind: 'stretch', src: 's', side: 'R', yaw: -78, does: 'Let your hips sink forward', feel: 'Front of the back hip', stop: 'Kneecap hurts? Put a folded towel under it.', steps: ['One foot in front, back knee on the mat.', 'Tuck your hips under a little.', 'Sink forward. Chest stays up.'], easy: 'Hands on your thigh', full: 'Hips lower, arms up', s: { hipfR: 0.7 }, w: { gmaxL: .38, quadsL: .35 },
  e: { lL: foot(.09, .26, 2), lR: { h: [-8, 0, 0], k: 80, a: -55 }, hip: [0, .40, -.06], pel: [20, 0, 0], lum: [-6, 0, 0], chest: [-3, 0, 0], head: [-4, 0, 0], aL: { on: 'thigh', t: .80, s: .2, o: .064 }, aR: { x: 1, on: 'thigh', t: .80, s: -.35, o: .066, a: .5 }, fit: { v: ['hip.1', 'hip.2', 'pel.0', 'lR.k'], t: { hL: 104, kL: 96, kyR: .046, ayR: .088, hR: -8 } } },
  f: { lL: foot(.09, .30, 2), lR: { h: [-16, 0, 0], k: 80, a: -55 }, hip: [0, .34, .02], pel: [44, 0, 0], lum: [14, 0, 0], chest: [10, 0, 0], head: [-22, 0, 0], a: { flat: [.23, .185, .34], d: [0, 0, 1], pole: [1, 0, -.6] }, gear: [block(.23, .34, .16), block(-.23, .34, .16)], fit: { v: ['hip.1', 'hip.2', 'pel.0', 'lum.0', 'chest.0', 'lR.k'], t: { hL: 128, kL: 114, kyR: .046, ayR: .088, hR: -16, miss: 0 } } } };
P.chair = { name: 'Chair', kind: 'strong', src: 's', yaw: -66, does: 'Sit back into a chair', feel: 'Front of the thighs', stop: 'Knee pain? Sit higher.', steps: ['Feet together or a little apart.', 'Sit back as if there is a chair.', 'Reach your arms up.'], easy: 'A little bend', full: 'Deeper', wrong: ['Weight on the toes', 'Back arches'], w: { quads: .45, hams: .10, gmax: .15, erec: .30, delts: .25 },
  e: { ...both(.07, -.05, 2), hip: [0, .78, -.14], pel: [24, 0, 0], head: [-6, 0, 0], a: { dir: [.10, .75, .66] }, fit: { v: ['hip.1', 'hip.2', 'pel.0'], t: { hL: 44, kL: 50, aL: 18, cz: .02 } } },
  f: { ...both(.07, -.05, 2), hip: [0, .62, -.22], pel: [32, 0, 0], lum: [-3, 0, 0], chest: [-3, 0, 0], head: [-8, 0, 0], a: { dir: [.10, .97, .20], up: .3 }, fit: { v: ['hip.1', 'hip.2', 'pel.0'], t: { hL: 69.5, kL: 82.6, aL: 25.8, cz: .02 } } } };
P.warrior2 = { name: 'Warrior II', kind: 'strong', src: 's', side: 'L', yaw: 14, does: 'Bend the front knee', feel: 'Front of the front thigh', stop: 'Knee pain? Take a shorter step.', steps: ['Step your feet wide apart.', 'Turn the front foot out and bend that knee.', 'Arms long to both sides. Look over your hand.'], easy: 'Shorter step, less bend', full: 'Longer step', wrong: ['Knee falls in', 'Body leans forward'], w: { quadsL: .45, quadsR: .20, gmaxL: .10, gmedL: .13, gmedR: .10, delts: .25 },
  e: { lL: { at: [.40, .086, -.03], yaw: 88, pole: [1, .1, .10] }, lR: { at: [-.46, .086, -.03], yaw: -14, pole: [-.2, 0, 1] }, hip: [0, .78, -.03], pel: [2, 8, 0], head: [0, 70, 0], a: { dir: [1, .02, .02], w: 1 }, fit: { v: ['hip.0', 'hip.1', 'lL.at.0'], t: { kL: 44, kR: 2, aL: 4 } } },
  f: { lL: { at: [.52, .086, -.03], yaw: 88, pole: [1, .1, .10] }, lR: { at: [-.56, .086, -.03], yaw: -14, pole: [-.2, 0, 1] }, hip: [.05, .66, -.03], pel: [2, 12, 0], head: [0, 70, 0], a: { dir: [1, .02, .02], w: 1 }, fit: { v: ['hip.0', 'hip.1', 'lL.at.0'], t: { kL: 68, kR: 2, aL: 4 } } },
  x: { lL: { at: [.52, .086, -.03], yaw: 88, pole: [.9, .1, .80] }, lR: { at: [-.56, .086, -.03], yaw: -14, pole: [-.2, 0, 1] }, hip: [.05, .67, -.05], pel: [10, 12, -10], lum: [4, 0, -5], chest: [4, 0, -5], head: [0, 60, 0], a: { dir: [1, .02, .02], w: 1 } } };
P.crescent = { name: 'High lunge', kind: 'strong', src: 's', side: 'L', yaw: -74, does: 'Bend the front knee, reach up', feel: 'Front thigh, and the front of the back hip', stop: 'Wobbly? Put your back knee down.', steps: ['Long step back, stay on the ball of that foot.', 'Bend the front knee.', 'Reach up. Ribs stay soft.'], easy: 'Short step, less bend', full: 'Long step', wrong: ['Lower back arches', 'Front knee falls in'], s: { hipfR: 0.5 }, w: { quadsL: .45, gmaxL: .30, quadsR: .25, delts: .25, calfR: .25 },
  e: { lL: foot(.09, .22, 2), lR: { at: [-.09, .165, -.52], pitch: 46, toe: 0, yaw: 2, pole: [0, 0, 1] }, hip: [0, .78, -.10], pel: [12, 0, 0], lum: [-13, 0, 0], a: { dir: [.10, 1, .12], up: .3 }, fit: { v: ['hip.1', 'hip.2', 'pel.0'], t: { kL: 45, kR: 14, hR: -12 } } },
  f: { lL: foot(.09, .36, 2), lR: { at: [-.09, .165, -.62], pitch: 46, toe: 0, yaw: 2, pole: [0, 0, 1] }, hip: [0, .66, .00], pel: [22, 0, 0], lum: [-20, 0, 0], chest: [-9, 0, 0], a: { dir: [.10, 1, .06], up: .3 }, fit: { v: ['hip.1', 'hip.2', 'pel.0'], t: { kL: 74, kR: 16, hR: -20 } } } };
P.triangle = { name: 'Triangle', kind: 'stretch', src: 's', side: 'L', yaw: 12, does: 'Tip sideways from the hip', feel: 'Inside and back of the front thigh', stop: 'Behind the knee? Bend it a little.', steps: ['Feet wide, front foot turned out.', 'Reach over the front leg, then lower your hand.', 'Other arm up. Chest open.'], easy: 'Hand above the knee', full: 'Hand lower, by the shin', wrong: ['Chest falls forward', 'Front knee locked'], s: { hamsL: 0.45, addL: 0.5 }, w: { quadsL: .18, oblR: .25, gmedR: .15, delts: .20 },
  e: { lL: { at: [.42, .086, -.03], yaw: 88, pole: [1, 0, .15] }, lR: { at: [-.42, .086, -.03], yaw: -12, pole: [-.2, 0, 1] }, hip: [-.06, .84, -.05], pel: [6, 14, -34], lum: [0, 0, -5], chest: [0, 0, -4], head: [0, 20, 0], aL: { on: 'thigh', t: .82, s: -.2, o: .062 }, aR: { dir: [-.08, 1, 0], w: 1 }, fit: { v: ['hip.0', 'hip.1'], t: { kL: 4, kR: 2 } } },
  f: { lL: { at: [.48, .086, -.03], yaw: 88, pole: [1, 0, .15] }, lR: { at: [-.48, .086, -.03], yaw: -12, pole: [-.2, 0, 1] }, hip: [-.12, .80, -.05], pel: [6, 14, -56], lum: [0, 0, -7], chest: [0, 0, -6], head: [0, 20, 8], aL: { on: 'shank', t: .42, s: -.2, o: .056 }, aR: { dir: [-.05, 1, 0], w: 1 }, fit: { v: ['hip.0', 'hip.1'], t: { kL: 1, kR: 1 } } } };
P.garland = { name: 'Garland squat', kind: 'stretch', src: 's', yaw: -40, does: 'Sink between your knees', feel: 'Inside of the thighs', stop: 'Heels lift or knees hurt? Sit on a block.', steps: ['Feet wide, toes out.', 'Sink down between your knees.', 'Palms together, chest up.'], easy: 'Sit on blocks', full: 'No support, heels down', s: { add: 0.6 }, w: { quads: .15, erec: .15 },
  e: { ...both(.20, .06, 34), hip: [0, .36, -.14], pel: [14, 0, 0], lum: [6, 0, 0], chest: [4, 0, 0], a: PRAY, under: [0, -.15, .16, .11, 1], fit: { v: ['hip.1', 'hip.2', 'pel.0'], t: { hL: 96, kL: 112, aL: 28, tr: 22 } } },
  f: { ...both(.20, .02, 34), hip: [0, .28, -.14], pel: [24, 0, 0], lum: [14, 0, 0], chest: [6, 0, 0], head: [-16, 0, 0], a: PRAY, fit: { v: ['hip.1', 'hip.2', 'pel.0'], t: { hL: 103, kL: 127, aL: 38.7, cz: .03 } } } };
P.plank = { name: 'Plank', kind: 'strong', src: 's', yaw: -78, does: 'One line from head to heels', feel: 'Belly, all around', stop: 'Lower back hurts? Knees down.', steps: ['Hands under your shoulders.', 'Knees down first. Then step back.', 'Squeeze belly and buttocks. Breathe.'], easy: 'On your knees: half your weight', full: 'On your toes: two thirds of your weight', wrong: ['Hips sag', 'Head drops'], no: ['wrist'], w: { abs: .39, obl: .45, triceps: .35, delts: .30, quads: .20, serr: .4 },
  e: { ...L2({ h: [2, 3, 0], k: 62, a: -40 }), hip: [0, .34, -.24], pel: [70, 0, 0], a: { flat: [.18, .025, .30], d: [0, 0, 1], fwd: .12, pole: [1, 0, -.7] }, fit: { v: ['hip.1', 'hip.2', 'pel.0'], t: { miss: 0, eL: 11, sz: .27, kyL: .046 } } },
  f: { ...L2({ h: [2, 3, 0], k: 1, a: 8, t: 62 }), hip: [0, .40, -.24], pel: [74, 0, 0], a: { flat: [.18, .025, .30], d: [0, 0, 1], fwd: .12, pole: [1, 0, -.7] }, fit: { v: ['hip.1', 'hip.2', 'pel.0'], t: { miss: 0, eL: 11, sz: .27, ty: .036 } } },
  x: { ...L2({ h: [-16, 3, 0], k: 1, a: 8, t: 62 }), hip: [0, .28, -.24], pel: [72, 0, 0], lum: [-24, 0, 0], chest: [4, 0, 0], head: [36, 0, 0], a: { flat: [.18, .025, .30], d: [0, 0, 1], fwd: .2, up: .2, pole: [1, 0, -.7] }, fit: { v: ['hip.1', 'hip.2', 'pel.0'], t: { miss: 0, eL: 11, sz: .26, ty: .036 } } } };
P.bridge = { name: 'Bridge', kind: 'strong', src: 's', yaw: -72, lie: 1, does: 'Push your hips up', feel: 'Buttocks', stop: 'Cramp behind the thigh? Bring your heels closer.', steps: ['Lie down, knees bent, heels close.', 'Push the hips up. Squeeze your buttocks.', 'Lower slowly.'], easy: 'Half way up', full: 'Shoulders, hips, knees in one line', wrong: ['Ribs flare, back arches'], w: { gmax: .27, gmed: .28, hams: .30, erec: .25 },
  e: { ...both(.10, .36, 3, { pole: [.1, 1, .1] }), hip: [0, .22, -.04], pel: [-106, 0, 0], lum: [3, 0, 0], chest: [6, 0, 0], head: [4, 0, 0], a: { flat: [.27, .025, -.02], d: [.05, 0, 1], pole: [1, .1, -.2] }, fit: { v: ['hip.1', 'hip.2', 'pel.0'], t: { hL: 30, sy: .098, sz: -.43 } } },
  f: { ...both(.10, .36, 3, { pole: [.1, 1, .1] }), hip: [0, .36, -.02], pel: [-125, 0, 0], lum: [4, 0, 0], chest: [12, 0, 0], head: [18, 0, 0], a: { flat: [.27, .025, -.02], d: [.05, 0, 1], pole: [1, .1, -.2] }, fit: { v: ['hip.1', 'hip.2', 'pel.0'], t: { hL: 2, sy: .098, sz: -.43 } } } };
P.birddog = { name: 'Bird dog', kind: 'strong', src: 's', side: 'L', yaw: -74, does: 'Reach long, stay still', feel: 'Buttock of the long leg', stop: 'Back sags? Keep the toes on the mat.', steps: ['Hands under shoulders, knees under hips.', 'Reach one leg back and the other arm forward.', 'Keep your back quiet.'], easy: 'Toes stay on the mat', full: 'Arm and leg in one line', no: ['wrist'], wrong: ['Back sags, leg too high'], w: { gmaxL: .56, gmedL: .42, erec: .30, deltsR: .30, abs: .15 },
  e: { lR: { h: [86, 0, 0], k: 86, a: -50 }, lL: { h: [34, 0, 0], k: 6, a: 6, t: 50 }, hip: [0, .49, -.10], pel: [86, 0, 0], head: [-6, 0, 0], aL: { flat: [.17, .025, .40], d: [0, 0, 1], fwd: .12, pole: [1, 0, -.7] }, aR: { flat: [.17, .025, .40], d: [0, 0, 1], fwd: .12, pole: [1, 0, -.7] }, fit: { v: ['hip.1', 'hip.2', 'pel.0', 'lL.h.0', 'lR.k', 'lR.h.0'], t: { miss: 0, eL: 13, sz: .37, tyL: .036, kyR: .046, ayR: .088, tvR: 0 } } },
  f: { lR: { h: [86, 0, 0], k: 86, a: -50 }, lL: { h: [-2, 0, 0], k: 3, a: 0 }, hip: [0, .49, -.10], pel: [86, 0, 0], head: [-6, 0, 0], aL: { flat: [.17, .025, .40], d: [0, 0, 1], fwd: .12, pole: [1, 0, -.7] }, aR: { dir: [.02, .02, 1], w: 1, up: .4, palm: 1, pole: [1, 0, -.7] }, fit: { v: ['hip.1', 'hip.2', 'pel.0', 'lR.k', 'lR.h.0'], t: { missL: 0, eL: 13, sz: .37, kyR: .046, ayR: .088, tvR: 0 } } } };
P.deadbug = { name: 'Dead bug', kind: 'strong', src: 's', side: 'L', yaw: -66, lie: 1, does: 'Lower slowly, back stays down', feel: 'Belly', stop: 'Lower back lifts? Lower the leg less.', steps: ['Lie down. Arms up, knees over your hips.', 'Lower one heel and the other arm.', 'Your lower back stays on the mat.'], easy: 'Heel taps, knee bent', full: 'Leg long', wrong: ['Lower back lifts'], w: { abs: .32, obl: .36, hipfL: .35, quadsL: .2 },
  e: { lR: { h: [82, 2, 0], k: 90, a: 0 }, lL: { h: [48, 2, 0], k: 92, a: 6 }, hip: [0, .115, .06], pel: [-97, 0, 0], lum: [12, 0, 0], chest: [-3, 0, 0], head: [-3, 0, 0], aR: { dir: [.08, .45, 1] }, aL: { dir: [.05, .05, 1] }, gnd: 1 },
  f: { lR: { h: [82, 2, 0], k: 90, a: 0 }, lL: { h: [2, 2, 0], k: 8, a: -10 }, hip: [0, .115, .06], pel: [-97, 0, 0], lum: [12, 0, 0], chest: [-3, 0, 0], head: [-3, 0, 0], aR: { dir: [.10, .97, .26], up: .35 }, aL: { dir: [.05, .05, 1] }, gnd: 1 } };
P.seated = { name: 'Seated forward fold', kind: 'stretch', src: 's', yaw: -74, does: 'Tip your hips forward', feel: 'Back of both thighs', stop: 'Pain under the sitting bone or tingling? Bend your knees more.', steps: ['Sit with your legs long.', 'Bend your knees a little. Tip your hips forward.', 'Rest your hands where they reach.'], easy: 'On a pillow, knees bent', full: 'Legs straight, on the mat', wrong: ['Back rounds to reach the toes'], no: ['bones'], s: { hams: 0.6 }, w: { abs: .08 },
  e: { ...L2({ h: [88, 4, 0], k: 26, a: 0 }), hip: [0, .20, -.42], pel: [6, 0, 0], lum: [10, 0, 0], chest: [10, 0, 0], head: [2, 0, 0], a: { on: 'shank', t: .20, s: .5, o: .058 }, under: [0, -.45, .20, .15], gnd: .07, fit: { v: ['l.h.0'], t: { hy: .062 } } },
  f: { ...L2({ h: [74, 4, 0], k: 2, a: 0 }), hip: [0, .12, -.42], pel: [-15, 0, 0], lum: [31, 0, 0], chest: [34, 0, 0], head: [16, 0, 0], a: { on: 'shank', t: .40, s: .5, o: .058 }, gnd: 1, fit: { v: ['l.h.0'], t: { hy: .062 } } } };
P.child = { name: "Child's pose", kind: 'rest', src: 's', yaw: -76, does: 'Rest', feel: 'A long, soft back', stop: 'Knees hurt? Put a pillow under your hips.', steps: ['Kneel, big toes together.', 'Sit back and fold forward.', 'Forehead down. Breathe into your back.'], easy: 'Knees wide, chest on a pillow', full: 'Knees closer', no: ['bones'], s: { erec: 0.5 }, w: {},
  e: { ...L2({ h: [118, 22, 4], k: 142, a: -58 }), hip: [0, .24, -.40], pel: [48, 0, 0], lum: [28, 0, 0], chest: [20, 0, 0], head: [-4, 0, 0], a: { flat: [.24, .025, .46], d: [0, 0, 1], up: .3, pole: [1, .2, -.4] }, gear: [pillow(0, .085, .10, .15, .075, .30)], fit: { v: ['hip.1', 'l.h.0', 'l.k'], t: { kyL: .072, ayL: .070, hq: .245 } } },
  f: { ...L2({ h: [126, 7, 0], k: 148, a: -58 }), hip: [0, .22, -.40], pel: [52, 0, 0], lum: [36, 0, 0], chest: [18, 0, 0], head: [10, 0, 0], a: { flat: [.18, .025, .46], d: [0, 0, 1], up: .3, pole: [1, .2, -.4] }, fit: { v: ['hip.1', 'l.h.0', 'l.k'], t: { kyL: .072, ayL: .070, hq: .225 } } } };
P.hamstring = { name: 'Lying hamstring stretch', kind: 'stretch', src: 's', side: 'L', yaw: -70, lie: 1, does: 'Bring the long leg to you', feel: 'Back of the raised thigh', stop: 'Tingling behind the knee? Bend it.', steps: ['Lie down. Strap or towel round one foot.', 'Straighten the leg, then bring it closer.', 'The hips stay heavy.'], easy: 'Other knee bent', full: 'Both legs long', wrong: ['Hips lift, knee bends'], s: { hamsL: 0.7 }, w: { biceps: .10 },
  e: { lR: { h: [44, 2, 0], k: 92, a: 6 }, lL: { h: [72, 2, 0], k: 6, a: 0 }, hip: [0, .115, .06], pel: [-95, 0, 0], lum: [8, 0, 0], head: [-3, 0, 0], a: { c: 1, flat: [.045, 1.20, .30], n: [1, 0, 0], d: [-.1, -.6, .9], pole: [1, -.6, -.2] }, strap: 'L', gnd: 1 },
  f: { lR: { h: [-1, 2, 0], k: 2, a: -20 }, lL: { h: [92, 2, 0], k: 2, a: 4 }, hip: [0, .115, .06], pel: [-95, 0, 0], lum: [8, 0, 0], head: [-3, 0, 0], a: { c: 1, flat: [.045, 1.16, .34], n: [1, 0, 0], d: [-.1, -.6, .9], pole: [1, -.6, -.2] }, strap: 'L', gnd: 1 } };
P.figure4 = { name: 'Figure four', kind: 'stretch', src: 's', side: 'L', yaw: -48, lie: 1, does: 'Cross one ankle over the other thigh', feel: 'Outside of the hip and buttock', stop: 'Knee twists? Let that foot come lower.', steps: ['Lie down, knees bent.', 'Put one ankle above the other knee.', 'Draw both legs closer.'], easy: 'Foot stays on the mat', full: 'Hug the leg in', s: { gmaxL: 0.7, gmedL: 0.6 }, w: { hipfR: .10 },
  e: { lR: { h: [46, 0, 0], k: 96, a: 4 }, lL: { h: [70, 24, 52], k: 92, a: 10 }, hip: [0, .115, .06], pel: [-96, 0, 0], lum: [8, 0, 0], head: [-3, 0, 0], a: { on: 'thigh', t: .30, s: .5, o: .068 }, gnd: 1, fit: { v: ['lL.h.0', 'lL.h.1', 'lL.h.2', 'lL.k'], t: { crL: 1 } } },
  f: { lR: { h: [92, 0, 0], k: 84, a: 4 }, lL: { h: [98, 24, 54], k: 92, a: 10 }, hip: [0, .115, .06], pel: [-96, 0, 0], lum: [10, 0, 0], chest: [4, 0, 0], head: [2, 0, 0], a: { on: 'thigh', t: .40, s: .5, o: .068 }, gnd: 1, fit: { v: ['lL.h.0', 'lL.h.1', 'lL.h.2', 'lL.k'], t: { crL: 1 } } } };
P.calf = { name: 'Calf stretch', kind: 'stretch', src: 's', side: 'R', yaw: -84, does: 'Press the back heel down', feel: 'Calf of the back leg', stop: 'Pain at the heel? Shorter step.', steps: ['Hands on a wall, one foot back.', 'Back knee straight, heel heavy.', 'Move your hips to the wall.'], easy: 'Short step', full: 'Longer step', wrong: ['Heel lifts'], s: { calfR: 0.7 }, w: { quadsL: .15 },
  e: { lR: foot(-.09, -.40, 0), lL: foot(.09, .02, 0), hip: [0, .86, -.12], pel: [10, 0, 0], lum: [-3, 0, 0], head: [-6, 0, 0], a: { flat: [.19, 1.30, .40], n: [0, 0, -1], d: [0, 1, 0], pole: [.6, -1, -.1] }, gear: [wall(.426)], fit: { v: ['hip.1', 'hip.2', 'pel.0'], t: { kR: 1, aR: 15, miss: 0 } } },
  f: { lR: foot(-.09, -.54, 0), lL: foot(.09, .02, 0), hip: [0, .82, -.12], pel: [16, 0, 0], lum: [-4, 0, 0], head: [-10, 0, 0], a: { flat: [.19, 1.30, .40], n: [0, 0, -1], d: [0, 1, 0], pole: [.6, -1, -.1] }, gear: [wall(.426)], fit: { v: ['hip.1', 'hip.2', 'pel.0'], t: { kR: 1, aR: 26, miss: 0 } } } };
P.tree = { name: 'Tree', kind: 'stand', src: 'c', side: 'L', yaw: -14, does: 'Stand on one leg', feel: 'Side of the standing hip', stop: 'Wobbly? Touch a wall. It takes a lot of load off.', steps: ['Stand near a wall.', 'Put one foot on the other leg, not on the knee.', 'Press foot and leg together.'], easy: 'Toes on the floor', full: 'Foot on the thigh', wrong: ['Foot on the knee', 'Hip drops'], w: { quadsL: .28, gmedL: .30, gmaxR: .29, soleusL: .25 },
  e: { lL: foot(.045, -.045, 3), lR: { h: [28, 24, 44], k: 52, a: -30, t: 48 }, hip: [.035, .895, -.045], a: PRAY, fit: { v: ['hip.1', 'lR.h.0', 'lR.h.1', 'lR.h.2', 'lR.k'], t: { kL: 2, axR: -.025, ayR: .165, azR: .015, tyR: .034 } } },
  f: { lL: foot(.045, -.045, 3), lR: { h: [52, 40, 52], k: 122, a: -28 }, hip: [.035, .895, -.045], a: PRAY, fit: { v: ['hip.1', 'lR.h.0', 'lR.h.1', 'lR.h.2', 'lR.k'], t: { kL: 2, axR: -.045, ayR: .70, azR: .00 } } } };
P.catcow = { name: 'Cat and cow', kind: 'back', src: 'c', yaw: -76, cycle: 1, does: 'Move with your breath', feel: 'Your whole spine moving', stop: 'Sharp pain? Make it smaller.', steps: ['On hands and knees.', 'Breathe in: belly sinks, look up.', 'Breathe out: round your back.'], easy: 'Slow', full: 'Slow', no: ['wrist'], w: { erec: .18, abs: .15 },
  e: { ...L2({ h: [96, 0, 0], k: 90, a: -50 }), hip: [0, .49, -.10], pel: [100, 0, 0], lum: [-24, 0, 0], chest: [-18, 0, 0], head: [-34, 0, 0], a: { flat: [.17, .025, .38], d: [0, 0, 1], fwd: .02, pole: [1, 0, -.7] }, fit: { v: ['hip.1', 'hip.2', 'pel.0', 'l.h.0', 'l.k'], t: { miss: 0, eL: 13, sz: .35, kyL: .046, ayL: .088, tv: 0 } } },
  f: { ...L2({ h: [76, 0, 0], k: 90, a: -50 }), hip: [0, .49, -.10], pel: [58, 0, 0], lum: [25, 0, 0], chest: [22, 0, 0], head: [38, 0, 0], a: { flat: [.17, .025, .38], d: [0, 0, 1], fwd: .30, pole: [1, 0, -.7] }, fit: { v: ['hip.1', 'hip.2', 'pel.0', 'l.h.0', 'l.k'], t: { miss: 0, eL: 13, sz: .35, kyL: .046, ayL: .088, tv: 0 } } } };
P.twist = { name: 'Lying twist', kind: 'rest', src: 'c', side: 'L', yaw: 68, lie: 1, does: 'Let both knees fall to one side', feel: 'Side of the ribs and the hip', stop: 'Shoulder lifts? Put a pillow under your knees.', steps: ['Lie down, knees over your hips.', 'Let them fall to one side.', 'Turn your ribs, not your lower back.'], easy: 'Knees on high pillows', full: 'Knees lower, on pillows', no: ['bones'], s: { oblL: 0.55, oblR: 0.45 }, w: {},
  e: { lR: { h: [84, -2, 0], k: 92, a: -10 }, lL: { h: [86, 4, 0], k: 92, a: -10 }, hip: [0, .13, .06], pel: [-92, 0, -50], lum: [6, 8, 0], chest: [0, 26, 0], a: { dir: [1, -.02, -.10], w: 1, palm: 1 }, knees: 1, gnd: 1 },
  f: { lR: { h: [88, -5, 0], k: 92, a: -10 }, lL: { h: [90, 6, 0], k: 92, a: -10 }, hip: [0, .15, .06], pel: [-92, 0, -68], lum: [6, 9, 0], chest: [0, 32, 0], head: [0, 18, 0], a: { dir: [1, -.02, -.10], w: 1, palm: 1 }, knees: 1, gnd: 1 } };
for (const k in P) { const p = P[k]; p.k = k; p.main = []; p.help = []; p.hold = !p.cycle; p.tempo = p.cycle ? [4.2, .5, 4.2, .5] : [1, 1, 1, 1]; p.muscles = p.feel; }
window.POSES = P;
})();

;
/* What works and what is stretched. Work: shares measured in studies, given in set.js. Stretch: from the angles of the joints.
   Thigh back: muscle length formula of Kellis 2021. Calf: start and end of tension measured on women (PMC5974414). The rest: our own simple rules, marked as such.
   Blue = way from the start of tension to the limit, to the third power: tension rises slowly at first and fast near the end */
(function () {
'use strict';
const { mv, sub, norm, T3, len } = window.SL, cl = (v) => Math.max(0, Math.min(1, v)), R = 180 / Math.PI;
function angles(S) { const o = {}, dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], an = (a, b) => Math.acos(Math.max(-1, Math.min(1, dot(a, b)))) * R;
  for (const s of ['R', 'L']) { const k = s === 'R' ? -1 : 1, t = norm(sub(S.P['shank' + s], S.P['thigh' + s])), h = norm(sub(S.P['foot' + s], S.P['shank' + s])), q = mv(T3(S.R.root), t), f = mv(S.R['foot' + s], [0, 0, 1]), z = mv(T3(S.R.root), mv(S.R['thigh' + s], [0, 0, 1])), u = norm(sub(S.P['farm' + s], S.P['uarm' + s])), v = norm(sub(S.P['hand' + s], S.P['farm' + s])), c = mv(T3(S.R.chest), u);
    o['h' + s] = Math.atan2(q[2], -q[1]) * R; o['b' + s] = Math.atan2(k * q[0], Math.hypot(q[1], q[2])) * R; o['r' + s] = Math.atan2(k * z[0], Math.hypot(z[1], z[2])) * R; o['k' + s] = an(t, h); o['a' + s] = an(h, f) * -1 + 90; o['a' + s] = 90 - an([-h[0], -h[1], -h[2]], f); o['e' + s] = an(u, v); o['s' + s] = an(c, [0, -1, 0]); o['c' + s] = Math.atan2(-k * c[0], c[2]) * R; }
  return o; }
const eu = (m) => [Math.atan2(m[7], m[4]) * R, Math.atan2(m[2], m[8]) * R, Math.atan2(-m[1], m[4]) * R];
function stretch(S, tag) { const a = angles(S), o = {}, mm = window.SL.mm, l = eu(mm(T3(S.R.root), S.R.lum)), c = eu(mm(T3(S.R.lum), S.R.chest)), n = eu(mm(T3(S.R.chest), S.R.head));
  for (const s of ['R', 'L']) { const h = a['h' + s], b = a['b' + s], k = a['k' + s], f = a['a' + s], up = a['s' + s], k3 = (v) => Math.pow(cl(v), 3);
    o['hams' + s] = k3((.00206 * h - .00187 * k) / .2266); o['calf' + s] = k3((f + 22) / 50) * cl(1.25 - k / 55); o['soleus' + s] = k3((f + 8) / 44) * cl((k - 20) / 60);
    o['hipf' + s] = k3((8 - h) / 24) ; o['quads' + s] = k3((k - 30) / 105 * cl(1.05 - h / 45)); o['add' + s] = k3(b / 50) * cl(.55 + (90 - k) / 180 + h / 220);
    o['gmax' + s] = Math.max(k3((h - 70) / 66) * .8, h > 60 && a['r' + s] > 18 && b > 2 ? .55 * cl((h - 40) / 50) : 0); o['gmed' + s] = Math.max(o['gmax' + s] * .7, k3((-b) / 18));
    o['lats' + s] = up > 150 ? .30 * cl((up - 140) / 35) : 0; o['pecs' + s] = up > 70 ? .5 * cl((a['c' + s] - 78) / 30) * cl(1 - Math.abs(up - 95) / 70) : 0; }
  const fl = l[0] + c[0], tw = Math.abs(l[1]) + Math.abs(c[1]); for (const s of ['R', 'L']) { const k = s === 'R' ? -1 : 1; o['erec' + s] = Math.pow(cl((fl - 8) / 66), 1.6); o['abs' + s] = Math.pow(cl((-fl - 12) / 34), 1.4); o['obl' + s] = Math.max(.75 * cl((tw - 12) / 32), .8 * cl((k * (l[2] + c[2]) * -1 - 6) / 24)); o['neck' + s] = 0; }
  return o; }
const sides = (w) => { const o = {}; for (const k in w) { const v = Math.min(1, w[k] / .55); if (/[RL]$/.test(k)) o[k] = v; else o[k + 'R'] = o[k + 'L'] = v; } return o; };
window.TINT = { angles, stretch, sides };
})();

;
(() => {
  // node_modules/meshoptimizer/meshopt_decoder_reference.js
  var MeshoptDecoder = {};
  MeshoptDecoder.supported = true;
  MeshoptDecoder.ready = Promise.resolve();
  function assert(cond) {
    if (!cond) {
      throw new Error("Assertion failed");
    }
  }
  function dezig(v) {
    return v >>> 1 ^ -(v & 1);
  }
  MeshoptDecoder.decodeVertexBuffer = (target, elementCount, byteStride, source, filter) => {
    assert(source[0] === 160 || source[0] === 161);
    const version = source[0] & 15;
    const maxBlockElements = Math.min(8192 / byteStride & ~15, 256);
    const deltas = new Uint8Array(maxBlockElements * byteStride);
    const tailSize = version === 0 ? byteStride : byteStride + byteStride / 4;
    const tailDataOffs = source.length - tailSize;
    const tempData = source.slice(tailDataOffs, tailDataOffs + byteStride);
    const channels = version === 0 ? null : source.slice(tailDataOffs + byteStride, tailDataOffs + tailSize);
    let srcOffs = 1;
    const headerModes = [
      [0, 2, 4, 8],
      // v0
      [0, 1, 2, 4],
      // v1, when control is 0
      [1, 2, 4, 8]
      // v1, when control is 1
    ];
    for (let dstElemBase = 0; dstElemBase < elementCount; dstElemBase += maxBlockElements) {
      const attrBlockElementCount = Math.min(elementCount - dstElemBase, maxBlockElements);
      const groupCount = (attrBlockElementCount + 15 & ~15) >>> 4;
      const headerByteCount = (groupCount + 3 & ~3) >>> 2;
      const controlBitsOffs = srcOffs;
      srcOffs += version === 0 ? 0 : byteStride / 4;
      deltas.fill(0);
      for (let byte = 0; byte < byteStride; byte++) {
        const deltaBase = byte * attrBlockElementCount;
        const controlMode = version === 0 ? 0 : source[controlBitsOffs + (byte >>> 2)] >>> ((byte & 3) << 1) & 3;
        if (controlMode === 2) {
          continue;
        } else if (controlMode === 3) {
          deltas.set(source.subarray(srcOffs, srcOffs + attrBlockElementCount), deltaBase);
          srcOffs += attrBlockElementCount;
          continue;
        }
        const headerBitsOffs = srcOffs;
        srcOffs += headerByteCount;
        for (let group = 0; group < groupCount; group++) {
          const mode = source[headerBitsOffs + (group >>> 2)] >>> ((group & 3) << 1) & 3;
          const modeBits = headerModes[version === 0 ? 0 : controlMode + 1][mode];
          const deltaOffs = deltaBase + (group << 4);
          if (modeBits === 0) {
          } else if (modeBits === 1) {
            const srcBase = srcOffs;
            srcOffs += 2;
            for (let m = 0; m < 16; m++) {
              const shift = m & 7;
              let delta = source[srcBase + (m >>> 3)] >>> shift & 1;
              if (delta === 1) delta = source[srcOffs++];
              deltas[deltaOffs + m] = delta;
            }
          } else if (modeBits === 2) {
            const srcBase = srcOffs;
            srcOffs += 4;
            for (let m = 0; m < 16; m++) {
              const shift = 6 - ((m & 3) << 1);
              let delta = source[srcBase + (m >>> 2)] >>> shift & 3;
              if (delta === 3) delta = source[srcOffs++];
              deltas[deltaOffs + m] = delta;
            }
          } else if (modeBits === 4) {
            const srcBase = srcOffs;
            srcOffs += 8;
            for (let m = 0; m < 16; m++) {
              const shift = 4 - ((m & 1) << 2);
              let delta = source[srcBase + (m >>> 1)] >>> shift & 15;
              if (delta === 15) delta = source[srcOffs++];
              deltas[deltaOffs + m] = delta;
            }
          } else {
            deltas.set(source.subarray(srcOffs, srcOffs + 16), deltaOffs);
            srcOffs += 16;
          }
        }
      }
      for (let elem = 0; elem < attrBlockElementCount; elem++) {
        const dstElem = dstElemBase + elem;
        for (let byteGroup = 0; byteGroup < byteStride; byteGroup += 4) {
          let channelMode = version === 0 ? 0 : channels[byteGroup >>> 2] & 3;
          assert(channelMode !== 3);
          if (channelMode === 0) {
            for (let byte = byteGroup; byte < byteGroup + 4; byte++) {
              const delta = dezig(deltas[byte * attrBlockElementCount + elem]);
              const temp = tempData[byte] + delta & 255;
              const dstOffs = dstElem * byteStride + byte;
              target[dstOffs] = tempData[byte] = temp;
            }
          } else if (channelMode === 1) {
            for (let byte = byteGroup; byte < byteGroup + 4; byte += 2) {
              const delta = dezig(deltas[byte * attrBlockElementCount + elem] + (deltas[(byte + 1) * attrBlockElementCount + elem] << 8));
              let temp = tempData[byte] + (tempData[byte + 1] << 8);
              temp = temp + delta & 65535;
              const dstOffs = dstElem * byteStride + byte;
              target[dstOffs] = tempData[byte] = temp & 255;
              target[dstOffs + 1] = tempData[byte + 1] = temp >>> 8;
            }
          } else if (channelMode === 2) {
            const byte = byteGroup;
            const delta = deltas[byte * attrBlockElementCount + elem] + (deltas[(byte + 1) * attrBlockElementCount + elem] << 8) + (deltas[(byte + 2) * attrBlockElementCount + elem] << 16) + (deltas[(byte + 3) * attrBlockElementCount + elem] << 24);
            let temp = tempData[byte] + (tempData[byte + 1] << 8) + (tempData[byte + 2] << 16) + (tempData[byte + 3] << 24);
            const rot = channels[byteGroup >>> 2] >>> 4;
            temp = temp ^ (delta >>> rot | delta << 32 - rot);
            const dstOffs = dstElem * byteStride + byte;
            target[dstOffs] = tempData[byte] = temp & 255;
            target[dstOffs + 1] = tempData[byte + 1] = temp >>> 8 & 255;
            target[dstOffs + 2] = tempData[byte + 2] = temp >>> 16 & 255;
            target[dstOffs + 3] = tempData[byte + 3] = temp >>> 24;
          }
        }
      }
    }
    const tailSizePadded = Math.max(tailSize, version === 0 ? 32 : 24);
    assert(srcOffs == source.length - tailSizePadded);
    if (filter === "OCTAHEDRAL") {
      assert(byteStride === 4 || byteStride === 8);
      const dst = new (byteStride === 4 ? Int8Array : Int16Array)(target.buffer, target.byteOffset, elementCount * 4);
      const maxInt = byteStride === 4 ? 127 : 32767;
      for (let i = 0; i < elementCount * 4; i += 4) {
        let x = dst[i + 0], y = dst[i + 1], one = dst[i + 2];
        x /= one;
        y /= one;
        const z = 1 - Math.abs(x) - Math.abs(y);
        const t = Math.max(-z, 0);
        x -= x >= 0 ? t : -t;
        y -= y >= 0 ? t : -t;
        const h = maxInt / Math.sqrt(x * x + y * y + z * z);
        dst[i + 0] = Math.round(x * h);
        dst[i + 1] = Math.round(y * h);
        dst[i + 2] = Math.round(z * h);
      }
    } else if (filter === "QUATERNION") {
      assert(byteStride === 8);
      const dst = new Int16Array(target.buffer, target.byteOffset, elementCount * 4);
      for (let i = 0; i < elementCount * 4; i += 4) {
        const inputW = dst[i + 3];
        const maxComponent = inputW & 3;
        const s = Math.SQRT1_2 / (inputW | 3);
        let x = dst[i + 0] * s;
        let y = dst[i + 1] * s;
        let z = dst[i + 2] * s;
        let w = Math.sqrt(Math.max(0, 1 - x * x - y * y - z * z));
        dst[i + (maxComponent + 1) % 4] = Math.round(x * 32767);
        dst[i + (maxComponent + 2) % 4] = Math.round(y * 32767);
        dst[i + (maxComponent + 3) % 4] = Math.round(z * 32767);
        dst[i + (maxComponent + 0) % 4] = Math.round(w * 32767);
      }
    } else if (filter === "EXPONENTIAL") {
      assert((byteStride & 3) === 0);
      const expBits = new Uint32Array(1);
      const expFloat = new Float32Array(expBits.buffer);
      const src = new Int32Array(target.buffer, target.byteOffset, elementCount * (byteStride / 4));
      const dst = new Float32Array(target.buffer, target.byteOffset, elementCount * (byteStride / 4));
      for (let i = 0; i < elementCount * (byteStride / 4); i++) {
        const v = src[i];
        const exp = v >> 24, mantissa = v << 8 >> 8;
        expBits[0] = exp + 127 << 23;
        dst[i] = expFloat[0] * mantissa;
      }
    } else if (filter === "COLOR") {
      assert(byteStride === 4 || byteStride === 8);
      const maxInt = (1 << byteStride * 2) - 1;
      const data = new (byteStride === 4 ? Uint8Array : Uint16Array)(target.buffer, target.byteOffset, elementCount * 4);
      const dataSigned = new (byteStride === 4 ? Int8Array : Int16Array)(target.buffer, target.byteOffset, elementCount * 4);
      for (let i = 0; i < elementCount * 4; i += 4) {
        const y = data[i + 0];
        const co = dataSigned[i + 1];
        const cg = dataSigned[i + 2];
        const alphaInput = data[i + 3];
        const alphaBit = 31 - Math.clz32(alphaInput);
        const as = (1 << alphaBit + 1) - 1;
        const r = y + co - cg;
        const g = y + cg;
        const b = y - co - cg;
        let a = alphaInput & as >> 1;
        a = a << 1 | a & 1;
        const ss = maxInt / as;
        data[i + 0] = Math.round(r * ss);
        data[i + 1] = Math.round(g * ss);
        data[i + 2] = Math.round(b * ss);
        data[i + 3] = Math.round(a * ss);
      }
    }
  };
  function readfifo(fifo, n) {
    return fifo[fifo.offset - 1 - n & fifo.length - 1];
  }
  function pushfifo(fifo, n) {
    const offset = fifo.offset;
    fifo[offset] = n;
    fifo.offset = offset + 1 & fifo.length - 1;
  }
  MeshoptDecoder.decodeIndexBuffer = (target, count, byteStride, source) => {
    assert(source[0] === 225);
    assert(count % 3 === 0);
    assert(byteStride === 2 || byteStride === 4);
    let dst;
    if (byteStride === 2) dst = new Uint16Array(target.buffer);
    else dst = new Uint32Array(target.buffer);
    const triCount = count / 3;
    let codeOffs = 1;
    let dataOffs = codeOffs + triCount;
    let codeauxOffs = source.length - 16;
    function readLEB128() {
      let n = 0;
      for (let i = 0; ; i += 7) {
        const b = source[dataOffs++];
        n |= (b & 127) << i;
        if (b < 128) return n;
      }
    }
    let next = 0, last = 0;
    const edgefifo = new Uint32Array(32);
    const vertexfifo = new Uint32Array(16);
    edgefifo.offset = 0;
    vertexfifo.offset = 0;
    function decodeIndex(v) {
      return last += dezig(v);
    }
    let dstOffs = 0;
    for (let i = 0; i < triCount; i++) {
      const code = source[codeOffs++];
      const b0 = code >>> 4, b1 = code & 15;
      if (b0 < 15) {
        const a = readfifo(edgefifo, (b0 << 1) + 0), b = readfifo(edgefifo, (b0 << 1) + 1);
        let c = -1;
        if (b1 === 0) {
          c = next++;
          pushfifo(vertexfifo, c);
        } else if (b1 < 13) {
          c = readfifo(vertexfifo, b1);
        } else if (b1 === 13) {
          c = --last;
          pushfifo(vertexfifo, c);
        } else if (b1 === 14) {
          c = ++last;
          pushfifo(vertexfifo, c);
        } else if (b1 === 15) {
          const v = readLEB128();
          c = decodeIndex(v);
          pushfifo(vertexfifo, c);
        }
        pushfifo(edgefifo, b);
        pushfifo(edgefifo, c);
        pushfifo(edgefifo, c);
        pushfifo(edgefifo, a);
        dst[dstOffs++] = a;
        dst[dstOffs++] = b;
        dst[dstOffs++] = c;
      } else {
        let a = -1, b = -1, c = -1;
        if (b1 < 14) {
          const e = source[codeauxOffs + b1];
          const z = e >>> 4, w = e & 15;
          a = next++;
          if (z === 0) b = next++;
          else b = readfifo(vertexfifo, z - 1);
          if (w === 0) c = next++;
          else c = readfifo(vertexfifo, w - 1);
          pushfifo(vertexfifo, a);
          if (z === 0) pushfifo(vertexfifo, b);
          if (w === 0) pushfifo(vertexfifo, c);
        } else {
          const e = source[dataOffs++];
          if (e === 0) next = 0;
          const z = e >>> 4, w = e & 15;
          if (b1 === 14) a = next++;
          else a = decodeIndex(readLEB128());
          if (z === 0) b = next++;
          else if (z === 15) b = decodeIndex(readLEB128());
          else b = readfifo(vertexfifo, z - 1);
          if (w === 0) c = next++;
          else if (w === 15) c = decodeIndex(readLEB128());
          else c = readfifo(vertexfifo, w - 1);
          pushfifo(vertexfifo, a);
          if (z === 0 || z === 15) pushfifo(vertexfifo, b);
          if (w === 0 || w === 15) pushfifo(vertexfifo, c);
        }
        pushfifo(edgefifo, a);
        pushfifo(edgefifo, b);
        pushfifo(edgefifo, b);
        pushfifo(edgefifo, c);
        pushfifo(edgefifo, c);
        pushfifo(edgefifo, a);
        dst[dstOffs++] = a;
        dst[dstOffs++] = b;
        dst[dstOffs++] = c;
      }
    }
  };
  MeshoptDecoder.decodeIndexSequence = (target, count, byteStride, source) => {
    assert(source[0] === 209);
    assert(byteStride === 2 || byteStride === 4);
    let dst;
    if (byteStride === 2) dst = new Uint16Array(target.buffer);
    else dst = new Uint32Array(target.buffer);
    let dataOffs = 1;
    function readLEB128() {
      let n = 0;
      for (let i = 0; ; i += 7) {
        const b = source[dataOffs++];
        n |= (b & 127) << i;
        if (b < 128) return n;
      }
    }
    const last = new Uint32Array(2);
    for (let i = 0; i < count; i++) {
      const v = readLEB128();
      const b = v & 1;
      const delta = dezig(v >>> 1);
      dst[i] = last[b] += delta;
    }
  };
  MeshoptDecoder.decodeGltfBuffer = (target, count, size, source, mode, filter) => {
    const table = {
      ATTRIBUTES: MeshoptDecoder.decodeVertexBuffer,
      TRIANGLES: MeshoptDecoder.decodeIndexBuffer,
      INDICES: MeshoptDecoder.decodeIndexSequence
    };
    assert(table[mode] !== void 0);
    table[mode](target, count, size, source, filter);
  };
  MeshoptDecoder.decodeGltfBufferAsync = (count, size, source, mode, filter) => {
    const target = new Uint8Array(count * size);
    MeshoptDecoder.decodeGltfBuffer(target, count, size, source, mode, filter);
    return Promise.resolve(target);
  };

  // tools/dec.js
  window.MeshoptDecoder = MeshoptDecoder;
})();

;
/* The body: human-muscle-rig (Robin Neubauer, CC BY 4.0, from BodyParts3D). 118 joints, every muscle its own colour. Our head and hair sit on it.
   Moves come ready solved (moves.js): start -> easier -> full, what stands on the mat stays there */
(function () {
'use strict';
const { add, sub, mul, mv, GLS } = window.SL, H = HUMAN, NJ = H.joints.length, SC = 1.083, UP = .012, ID = {}; H.joints.forEach((j, i) => ID[j[0]] = i);
const bytes = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
const NAMES = { root: 'pelvis', lum: 'spine_02', chest: 'spine_05', neck: 'neck_01', head: 'head' }; for (const s of ['R', 'L']) for (const [a, b] of [['uarm', 'upper_arm'], ['farm', 'forearm'], ['hand', 'hand'], ['thigh', 'thigh'], ['shank', 'shin'], ['foot', 'foot'], ['toe', 'toes']]) NAMES[a + s] = b + '_' + s.toLowerCase();
const BACK = .115, OWN = { root: 'pelvis', lum: 'spine_02', chest: 'spine_05', neck: 'neck_01', head: 'head', clavR: 'clavicle_r', clavL: 'clavicle_l', dltR: 'scapula_r', dltL: 'scapula_l' };
/* our short names -> the muscles of the body */
const MUS = { quads: /^(rectus_femoris|vastus_)/, hams: /^(biceps_femoris|semitend|semimem)/, gmax: /^gluteus_maximus/, gmed: /^(gluteus_medius|gluteus_minimus|tensor_fasciae)/, calf: /^gastrocnemius/, soleus: /^soleus/, abs: /^rectus_abdominis/, obl: /oblique_/, erec: /^(erector_spinae|deep_spinal|thoracolumbar_fascia)/, lats: /^latissimus/, triceps: /^triceps/, delts: /^deltoid/, serr: /^serratus_anterior/, hipf: /^(iliacus|psoas|rectus_femoris|sartorius)/, add: /^(adductor_(l|b|m)[a-z]*_|gracilis|pectineus)/, biceps: /^(biceps_brachii|brachialis)/, pecs: /^pectoralis_major/, deep: /^(piriformis|deep_hip)/ };
const cellsOf = {}; const list = (k) => cellsOf[k] || (cellsOf[k] = H.st.filter(([, id]) => { const s = /[RL]$/.test(k) ? k.slice(-1) : '', n = s ? k.slice(0, -1) : k; return (MUS[n] || /^$/).test(id) && (!s || id.endsWith('_' + s.toLowerCase())); }).map((x) => x[0]));
/* one moment of a move: local turns of all joints */
const frame = (R, a) => R.fq[a] || (R.fq[a] = Float32Array.from(a === 'x' ? R.x.q : R.f[a].q, (v) => v / 32767)), tr = (R, a) => a === 'x' ? R.x.t : R.f[a].t;
const blend = (a, b, t, o) => { for (let i = 0; i < NJ * 4; i += 4) { const g = a[i] * b[i] + a[i + 1] * b[i + 1] + a[i + 2] * b[i + 2] + a[i + 3] * b[i + 3], s = g < 0 ? -t : t, u = 1 - t; let l = 0; for (let k = 0; k < 4; k++) { const v = a[i + k] * u + b[i + k] * s; o[i + k] = v; l += v * v; } l = 1 / Math.sqrt(l); for (let k = 0; k < 4; k++) o[i + k] *= l; } return o; };
const Q1 = new Float32Array(NJ * 4), Q2 = new Float32Array(NJ * 4);
function moment(R, p, w) { const [n, m] = R.n, x = p < 0 ? (Math.max(-1, p) + 1) * n : n + Math.min(1, p) * m, i = Math.min(n + m - 1, Math.floor(x)), t = x - i; let q = blend(frame(R, i), frame(R, i + 1), t, Q1), a = tr(R, i), b = tr(R, i + 1), T = a.map((v, k) => v + (b[k] - v) * t); if (w > .001 && R.x) { q = blend(q, frame(R, 'x'), w, Q2); T = T.map((v, k) => v + (R.x.t[k] - v) * w); } return { q, T, i, t }; }
function turn(q, j, ax, deg) { const a = deg / 114.6, s = Math.sin(a), c = Math.cos(a), i = j * 4, [x, y, z, w] = [q[i], q[i + 1], q[i + 2], q[i + 3]], r = [ax[0] * s, ax[1] * s, ax[2] * s]; q[i] = w * r[0] + x * c + y * r[2] - z * r[1]; q[i + 1] = w * r[1] + y * c + z * r[0] - x * r[2]; q[i + 2] = w * r[2] + z * c + x * r[1] - y * r[0]; q[i + 3] = w * c - x * r[0] - y * r[1] - z * r[2]; }
/* places and turns of the joints, with the matrices that carry the skin */
function skeleton(m) { const Rm = [], Pm = [], M = new Float32Array(NJ * 12); H.joints.forEach(([, up, at], i) => { const [x, y, z, w] = m.q.subarray(i * 4, i * 4 + 4), L = [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)];
    if (up < 0) { Rm.push(L); Pm.push(add(at, m.T)); } else { Rm.push(SL.mm(Rm[up], L)); Pm.push(add(Pm[up], mv(Rm[up], sub(at, H.joints[up][2])))); }
    const r = Rm[i], t = sub(Pm[i], mv(r, at)), o = i * 12; for (let k = 0; k < 3; k++) { M[o + k * 4] = r[k * 3] * SC; M[o + k * 4 + 1] = r[k * 3 + 1] * SC; M[o + k * 4 + 2] = r[k * 3 + 2] * SC; M[o + k * 4 + 3] = t[k] * SC + (k === 1 ? UP : 0); } });
  const S = { P: {}, R: {}, M }; for (const k in NAMES) { const i = ID[NAMES[k]]; S.P[k] = add(mul(Pm[i], SC), [0, UP, 0]); S.R[k] = Rm[i]; }
  /* head and hair are written for our own figure: the same place of the body, carried by the new joint */
  for (const k in OWN) { const i = ID[OWN[k]], v = BODY.joints[k], q = [v[0] / SC, v[1] / SC - .074, (v[2] + BACK) / SC]; S.P[k] = add(mul(add(Pm[i], mv(Rm[i], sub(q, H.joints[i][2]))), SC), [0, UP, 0]); S.R[k] = Rm[i]; } return S; }
const REST = { muscles: [139, 151, 164], bones: [224, 217, 199], connective: [203, 206, 204] }, RED = [214, 26, 40], ORANGE = [247, 152, 34], BLUE = [30, 92, 214], PALE = [92, 150, 240], mixc = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
class Human extends SL.Figure {
  constructor(c) { super(c); const gl = this.gl; if (!gl) return; this.hm = { ready: false };
    const vs = 'layout(location=0)in vec3 p;layout(location=1)in float ce;layout(location=2)in vec3 n;layout(location=3)in vec4 b;layout(location=4)in vec4 w;layout(location=5)in float sh;uniform vec3 lo,sz;uniform highp sampler2D BT;uniform vec4 GB;void sk(out vec3 r,out vec3 m){vec3 q=lo+p*sz,nn=n;/* her chest: grows out of the top, hangs the way she is turned */if(ce>500.5&&q.z>.085&&GB.w>0.){float s=q.x<0.?-1.:1.,ax=abs(q.x);vec2 c=vec2(.071,1.094),e=vec2(ax<c.x?.066:.070,q.y>c.y?.092:.066),d=(vec2(ax,q.y)-c)/e;float k=1.-dot(d,d);if(k>0.){float f=pow(k,1.18)*smoothstep(.085,.115,q.z);vec2 g=-2.36*pow(k,.18)*d/e*GB.w;vec3 dir=normalize(vec3(s*.16,-.16,1.));nn=normalize(n-vec3(g.x*s,g.y,0.)*max(n.z,.25));q+=f*GB.w*(dir+.34*(GB.xyz-vec3(0.,-1.,0.)));}}vec4 X=vec4(0.),Y=vec4(0.),Z=vec4(0.);for(int k=0;k<4;k++){if(w[k]>0.){int j=int(b[k]+.5);X+=texelFetch(BT,ivec2(0,j),0)*w[k];Y+=texelFetch(BT,ivec2(1,j),0)*w[k];Z+=texelFetch(BT,ivec2(2,j),0)*w[k];}}vec4 h=vec4(q,1.);r=vec3(dot(X,h),dot(Y,h),dot(Z,h));m=normalize(vec3(dot(X.xyz,nn),dot(Y.xyz,nn),dot(Z.xyz,nn)));r.y=max(r.y,' + (UP + .0005) + ');}';
    this.body = this.mk(vs + GLS.VCOM + 'uniform highp sampler2D PT,AT;out vec4 K;flat out vec3 AX;out float A;out vec3 R0;flat out float BN;void main(){vec3 r,m;sk(r,m);int c=int(ce+.5);K=texelFetch(PT,ivec2(c,0),0);AX=texelFetch(AT,ivec2(c,0),0).xyz;BN=c>=501?4.:c==500?3.:c<128?1.:c>=384&&c<420?.6:0.;A=sh;R0=lo+p*sz;fin(r,m);}',
      GLS.FCOM + GLS.SKL + 'in vec4 K;in float A;in vec3 R0;flat in float BN;flat in vec3 AX;void main(){vec3 n=normalize(N);if(BN>3.5){vec3 c=K.rgb*(.94+.10*hv(R0*vec3(420.,900.,420.)));O=vec4(lit(c,n,1.,.10,.12),1.);return;}if(BN>2.){vec3 c=K.rgb;float ns=hv(R0*vec3(95.));c*=.965+.07*ns;O=vec4(skinLit(c,n,1.,.8),1.);return;}float al=dot(AX,AX);vec3 c=K.rgb;float ao=clamp(.34+.72*pow(A,.7),0.,1.);' +
      /* fibres: thin threads along the line in which the muscle pulls */
      'if(al>.5&&BN<.3){vec3 e=abs(AX.y)<.9?vec3(0.,1.,0.):vec3(1.,0.,0.),u=normalize(cross(AX,e)),v=cross(AX,u);vec3 q=vec3(dot(R0,u)*330.,dot(R0,v)*330.,dot(R0,AX)*11.);float fw=max(length(dFdx(q.xy)),length(dFdy(q.xy))),fd=1.-smoothstep(.7,2.2,fw);float h=hv(q)*.65+hv(q*vec3(2.1,2.1,1.7)+9.)*.35;' +
      'vec3 a=dFdx(P),b=dFdy(P),r1=cross(b,n),r2=cross(n,a);float det=dot(a,r1);n=normalize(abs(det)*n-sign(det)*(dFdx(h)*r1+dFdy(h)*r2)*.0019*fd);c*=1.-fd*(.34-.50*h);}c*=mix(.70,1.,smoothstep(.0,.75,A));vec3 o=lit(c,n,ao,mix(.42,.12,step(.3,BN)),.26);O=vec4(o,1.);}');
    this.bodyS = this.mk(vs + 'uniform mat4 LP;uniform float MX;void main(){vec3 r,m;sk(r,m);r.x*=MX;gl_Position=LP*vec4(r,1.);}', 'precision mediump float;void main(){}');
    const tex = (u, f, w, h) => { const t = gl.createTexture(); gl.activeTexture(gl.TEXTURE0 + u); gl.bindTexture(gl.TEXTURE_2D, t); gl.texStorage2D(gl.TEXTURE_2D, 1, f, w, h); for (const [a, b] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, a, b); gl.activeTexture(gl.TEXTURE0); return t; };
    this.tb = tex(2, gl.RGBA32F, 3, NJ); this.tp = tex(3, gl.RGBA8, 512, 1); this.ta = tex(4, gl.RGBA32F, 512, 1); { const o = new Float32Array(2048); for (const c in H.ax) o.set(H.ax[c], c * 4); gl.activeTexture(gl.TEXTURE4); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 512, 1, gl.RGBA, gl.FLOAT, o); gl.activeTexture(gl.TEXTURE0); }
    const D = MeshoptDecoder; this.loaded = D.ready.then(() => { const V = new Uint8Array(H.nv * 20), I = new Uint8Array(H.ni * 4); D.decodeVertexBuffer(V, H.nv, 20, bytes(H.v)); D.decodeIndexBuffer(I, H.ni, 4, bytes(H.i)); const va = gl.createVertexArray(), a = (i, n, t, nm, o) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, t, nm, 20, o); }, buf = (t, d) => { gl.bindBuffer(t, gl.createBuffer()); gl.bufferData(t, d, gl.STATIC_DRAW); };
      gl.bindVertexArray(va); buf(gl.ARRAY_BUFFER, V); a(0, 3, gl.UNSIGNED_SHORT, true, 0); a(1, 1, gl.UNSIGNED_SHORT, false, 6); a(2, 3, gl.BYTE, true, 8); a(5, 1, gl.UNSIGNED_BYTE, true, 11); a(3, 4, gl.UNSIGNED_BYTE, false, 12); a(4, 4, gl.UNSIGNED_BYTE, true, 16); buf(gl.ELEMENT_ARRAY_BUFFER, I); gl.bindVertexArray(null); this.hm = { ready: true, va }; H.v = H.i = null; if (this.ex) this.draw(); }); }
  human() { const gl = this.gl; if (!this.hm.ready) return; gl.bindVertexArray(this.hm.va); gl.drawElements(gl.TRIANGLES, H.ni, gl.UNSIGNED_INT, 0); }
  bones(u, S) { const gl = this.gl; gl.uniform1i(u.BT, 2); if (u.PT) gl.uniform1i(u.PT, 3); if (u.AT) gl.uniform1i(u.AT, 4); { const r = S.R.chest; gl.uniform4f(u.GB, -r[3], -r[4], -r[5], [.024, .037, .050][(this.look || {}).bs === undefined ? 1 : this.look.bs]); } gl.uniform3fv(u.lo, H.lo); gl.uniform3fv(u.sz, sub(H.hi, H.lo)); if (this.up !== S) { this.up = S; gl.activeTexture(gl.TEXTURE2); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 3, NJ, gl.RGBA, gl.FLOAT, S.M); gl.activeTexture(gl.TEXTURE0); } }
  bulge() { return { rise: [0, 0] }; }
  wobble() { }
  pose(p, w, props) { const E = this.ex, R = E.mo; if (E.cycle) p = .5 - .5 * Math.cos(6.2832 * p); const m = moment(R, p, w), q = Float32Array.from(m.q);
    /* breathing: the ribs open and close, five breaths in half a minute */
    if (!this.still) { const b = Math.sin(performance.now() / 960) * (E.lie ? .5 : 1); turn(q, ID.spine_04, [1, 0, 0], -.7 * b); turn(q, ID.neck_01, [1, 0, 0], .7 * b); }
    const S = skeleton({ q, T: m.T }); S.at = m; if (props && E.props) E.props(props, S, p, w); return S; }
  /* p goes -1 (start) -> 0 (easier) -> 1 (full), slow at both ends */
  set(ex, wrong, left) { const same = this.ex === ex; super.set(ex, wrong, left); if (!same) { this.cur = this.yaw * this.mx; this.pp = this.from = this.snapTo ? this.goal || 0 : -1; this.tw = null; } }
  phase() { if (this.ex.cycle) { const s = 9.4, t = ((performance.now() - this.t0) / 1000) % s; return t / s; } const g = this.goal || 0, t = performance.now(), [n, m] = this.ex.mo.n;
    if (!this.tw || this.tw.g !== g) { const a = this.pp === undefined ? -1 : this.pp, st = (p) => p < 0 ? (p + 1) * n : n + p * m; this.tw = { g, a, t, T: 700 + 330 * Math.abs(st(g) - st(a)), A: st(a), G: st(g) }; }
    const w = this.tw, u = Math.min(1, (t - w.t) / w.T), e = u < .2 ? u * u / .32 : u > .8 ? 1 - (1 - u) * (1 - u) / .32 : (u - .1) / .8, x = w.A + (w.G - w.A) * e; return this.pp = u >= 1 ? g : x < n ? x / n - 1 : (x - n) / m; }
  paint(act, str) { const gl = this.gl; if (!gl || !this.tp) return; const o = new Uint8Array(512 * 4); for (const [c, , l] of H.st) o.set([...(REST[l] || REST.muscles), 127], c * 4); const E = this.ex || {}, A = {}, B = {};
    /* two plain steps: red = works most, orange = helps. Blue = the pose is meant to stretch it, pale blue = is stretched too */
    for (const k in act || {}) for (const c of list(k)) A[c] = Math.max(A[c] || 0, act[k]); for (const c in str || {}) B[c] = str[c];
    const skin = LOOK.SKIN[(this.look || { sc: 1 }).sc][1]; o.set([...skin, 255], 500 * 4); for (const c of [501, 502]) o.set([...TOPS[(this.look || {}).tc || 0][1], 255], c * 4);
    for (const [c, , l] of H.st) { if (l !== 'muscles' && !A[c] && !B[c]) continue; const a = A[c] || 0, b = B[c] || 0; let to = null, t = 0; if (a >= 1) { to = RED; t = a - 1; } else if (b >= 1) { to = BLUE; t = b - 1; } else if (a > 0) { to = ORANGE; t = a; } else if (b > 0) { to = PALE; t = b * .85; } if (to && t > .02) o.set([...mixc(REST.muscles, to, Math.min(1, t)).map(Math.round), 255], c * 4); }
    gl.activeTexture(gl.TEXTURE3); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 512, 1, gl.RGBA, gl.UNSIGNED_BYTE, o); gl.activeTexture(gl.TEXTURE0); }
}
const TOPS = [['Green', [24, 74, 62]], ['Plum', [104, 44, 92]], ['Coral', [214, 92, 80]], ['Black', [34, 36, 42]], ['White', [232, 232, 226]]];
/* what is stretched at this moment: 1..2 = the muscles the pose is for, 0..1 = others that the body model finds stretched */
const WIDE = /^(biceps_femoris|semi|gluteus|gastro|soleus|rectus_f|vastus|adductor_(l|b|m)[a-z]*_|gracilis|pectineus|latissimus|pectoralis_major|erector|external_oblique|rectus_abd|deltoid|trapezius|triceps|sartorius|tensor)/, wide = {}; H.st.forEach(([c, id]) => { if (WIDE.test(id)) wide[c] = 1; });
function stretched(R, p, w, main, rest, part) { if (part) { const o = {}; for (const k in part) if (part[k] > .02) for (const c of list(k)) o[c] = 1 + part[k]; return o; } const m = moment(R, p, 0), a = R.f[m.i].s, b = R.f[Math.min(R.f.length - 1, m.i + 1)].s, o = {}, on = Math.max(0, Math.min(1, p + 1)); if (rest) for (const c of new Set([...Object.keys(a), ...Object.keys(b)])) { const v = (a[c] || 0) * (1 - m.t) + (b[c] || 0) * m.t; if (wide[c] && v > .35) o[c] = Math.min(.99, (v - .35) / .4) * on; } for (const k in main || {}) for (const c of list(k)) o[c] = 1 + on * (.72 + .28 * Math.max(0, p)); return o; }
const place = (R, p) => skeleton(moment(R, p, 0));
window.HM = { TOPS, place, Human, stretched, list, SC, UP, ID };
})();

;
/* joins the written poses with the solved moves: p -1 = start, 0 = easier, 1 = full, w = the common mistake */
(function () {
'use strict';
const { add, mul, sub, mv, len, I3, frame, mix } = window.SL, { SC, UP } = HM, PIL = [.88, .84, .92], WOOD = [.80, .70, .56], cl = (v) => Math.max(0, Math.min(1, v));
const soft = (o, x, z, top, a, c, box, fix) => { const h = top - UP; if (h < .012) return; const n = fix || Math.max(1, Math.round(h / (box ? .08 : .11))); for (let i = 0; i < n; i++) o.push([box ? 'box' : 'pad', [x, UP + h * (i + .5) / n, z], I3, [a, h / n / 2 * (box ? .985 : 1.04), c], box ? WOOD : PIL, .05]); };
for (const k in POSES) { const E = POSES[k], R = E.mo = MOVES[k], I = R.i, y = (v) => v * SC + UP; E.pose = null; const seatAt = (j) => [I[j].pel[0] * SC, I[j].pel[2] * SC + (k === 'garland' ? -.02 : .03)];
  /* the mat lies where the whole move takes place */
  const zs = R.f.flatMap((f, i) => i % (R.f.length - 1) ? [] : [f.t[2]]), wide = /warrior2|triangle/.test(k), long = /lunge|crescent|calf|dog|plank|birddog|catcow|child/.test(k); let mid = null;
  E.props = (o, S, p, w) => { if (mid === null) { let a = 9, b = -9; for (const q of [-1, 0, 1]) { const T = HM.place(R, q); for (const j in T.P) { a = Math.min(a, T.P[j][2]); b = Math.max(b, T.P[j][2]); } } mid = [(a + b) / 2, Math.max(.80, (b - a) / 2 + .16)]; }
    const mat = []; if (wide) YK.matX(mat); else YK.mat(mid[0], mid[1])(mat); o.push(...mat);
    const q = 1 - cl(p);   /* what helps in the easier version slides away for the full one */
    if ((k === 'easy' || k === 'seated') && q > .02) { const [x, z] = seatAt(1), z1 = seatAt(p < 0 ? 1 : 2)[1]; soft(o, x, z + (z1 - z) * (1 - q) - .02, y(I[1].seat * q + I[2].seat * (1 - q)) - .004, .19, .15); }
    if (k === 'garland' && p > -.45 && q > .3) { const [x, z] = seatAt(1); soft(o, x, z - (1 - q) * .6 - .02, y(I[1].seat) - .002, .12, .08, 1); }
    if (k === 'twist') { const u = cl(p), a = I[1], b = I[2], A = mix(a.knee, a.foot, .25), B = mix(b.knee, b.foot, .25), m = mix(A, B, u); soft(o, m[0] * SC + .02, m[2] * SC, y(a.out + (b.out - a.out) * u) - .006, .12, .13, 0, 2); }
    if (k === 'calf') YK.wall(.42 * SC + .022)(o);
    if (k === 'hamstring' && p >= -.56) { const f = add(S.P.footL, mv(S.R.footL, [0, -.066, .08])), R0 = add(S.P.handR, mv(S.R.handR, [0, -.07, .02])), L0 = add(S.P.handL, mv(S.R.handL, [0, -.07, .02])); for (const [d, h] of [[-.032, R0], [.032, L0]]) { const a = add(f, mv(S.R.footL, [d, 0, 0])), v = sub(h, a); o.push(['box', add(a, mul(v, .5)), frame(v, mv(S.R.footL, [0, 0, 1])), [.012, len(v) / 2, .0016], [.36, .30, .62], .05]); } o.push(['box', f, S.R.footL, [.044, .0016, .012], [.36, .30, .62], .05]); } };
  const lv = E.lv = levels(E.w), quiet = E.kind === 'strong';
  E.col = (S, p, w) => { const on = cl(p + 1); if (E.cycle) { const t = .5 - .5 * Math.cos(6.2832 * p), cow = cl(1 - 2 * t), cat = cl(2 * t - 1); return { act: { erec: .99 * cow, abs: .99 * cat }, str: HM.stretched(R, t, 0, null, 0, { abs: cow, erec: cat }) }; } const act = {}; for (const k in lv) act[k] = lv[k] === 2 ? 1 + on : .99 * on; return { act, str: HM.stretched(R, p, w, E.s, !quiet) }; }; }
/* red: at least a quarter of the strongest pull and close to the hardest one of this pose. Orange: the rest that works */
function levels(w) { const m = Math.max(0, ...Object.values(w || {})), o = {}; for (const k in w || {}) if (w[k] >= .08) o[k] = w[k] >= .25 && w[k] >= .75 * m ? 2 : 1; return o; }
window.EX = POSES; window.EXTRA = {};
})();
