/* Easy Yoga on the Home Screen: everything is kept on the phone, so it opens without internet. VERSION and FILES are written by tools/web.py */
const VERSION = '7b3061689e', C = 'easy-yoga-' + VERSION, FILES = ["./", "manifest.webmanifest", "web.js", "icon-180.png", "icon-192.png", "icon-512.png", "joints.js", "head.js", "thumbs.js", "body.js", "moves.js", "core.js", "app.js"];
self.addEventListener('install', (e) => e.waitUntil(caches.open(C).then((c) => Promise.all(FILES.map(async (f) => { const r = await fetch(new Request(f, { cache: 'reload' })); if (!r.ok) throw new Error(f + ' ' + r.status); return c.put(f, r); })))));
self.addEventListener('activate', (e) => e.waitUntil(caches.keys().then((k) => Promise.all(k.filter((n) => n.startsWith('easy-yoga-') && n !== C).map((n) => caches.delete(n)))).then(() => self.clients.claim())));
self.addEventListener('message', (e) => { if (e.data === 'update') self.skipWaiting(); });
self.addEventListener('fetch', (e) => { const u = new URL(e.request.url); if (e.request.method !== 'GET' || u.origin !== location.origin) return;
  e.respondWith(caches.open(C).then((c) => c.match(e.request.mode === 'navigate' ? './' : e.request, { ignoreSearch: true })).then((r) => r || fetch(e.request))); });
