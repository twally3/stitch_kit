/* Offline-first service worker for the Cross Stitch Template Maker.
 *
 * The app is one self-contained HTML file (inline CSS, inline JS, inline DMC palette, system fonts, no
 * third-party or CDN requests), so the whole app is just the handful of entries in SHELL below. Once
 * those are stored, nothing on screen ever needs the network again — the user's own photos arrive as
 * blob: URLs and their chart is kept in IndexedDB, neither of which this worker has to see.
 *
 * Strategy is cache-first with a *same-cache* background refresh, which is what "offline first" means
 * here: every request is answered from the cache immediately — never from the network, never waiting on
 * it — and the cache is topped up behind that response so the next launch is current. Network-first
 * would add latency to every launch and go blank on a flaky connection; network-first-with-a-timeout
 * still races the network on the critical path.
 *
 * The staleness that cache-first is famous for is handled two ways: every served hit triggers a
 * background re-fetch, and the page reloads itself when a new worker takes control (see index.html), so
 * a deploy lands within one visit instead of never.
 *
 * The worker never intercepts its own script, so the browser can always reach the real sw.js and replace
 * a stale worker.
 */

const CACHE = 'cross-stitch-v2';
const SHELL = [
  './', './index.html', './manifest.json',
  './icons/icon.svg', './icons/icon-maskable.svg', './icons/pin.svg',
  './icons/apple-touch-icon.png', './icons/favicon-32.png',
  './icons/icon-192.png', './icons/icon-512.png',
];

self.addEventListener('install', e => {
  // Deliberately no self.skipWaiting(): let the old worker's clients finish so no page ever runs against
  // a cache being replaced underneath it. index.html offers a Reload instead.
  e.waitUntil((async () => {
    const cache = await caches.open(CACHE);
    /* cache.addAll() rejects as a whole if any single entry 404s, which would leave the app with no
       offline shell at all because of one missing decorative icon — so only the page can fail the install. */
    const page = await fetch('./index.html', { cache:'reload' });
    if (!page.ok) throw new Error('index.html not fetchable (' + page.status + ')');
    await cache.put('./index.html', page);
    /* "/" and "/index.html" are separate cache keys that never match each other, and put() insists the
       stored response was fetched from the key it is filed under, so "/" gets its own request. If the
       host does not serve a directory index, the miss path in cacheFirst() still falls back to the page. */
    await cache.add('./').catch(() => {});
    await Promise.all(SHELL.filter(u => u !== './' && u !== './index.html')
      .map(u => cache.add(u).catch(() => {})));            // manifest and icons are nice-to-have
  })());
});

self.addEventListener('activate', e => {
  e.waitUntil((async () => {
    for (const key of (await caches.keys())) if (key !== CACHE) await caches.delete(key);   // drop old versions
    await clients.claim();               // take over the tab just opened, so the *next* launch is offline-ready
  })());
});

/* index.html sends this only when the user accepts a pending update. It has to be posted to
   registration.waiting — navigator.serviceWorker.controller still points at the *old* active worker. */
self.addEventListener('message', e => {
  if (e.data === 'skipWaiting') self.skipWaiting();
});

const isShell = url => url.origin === self.location.origin && (url.pathname.endsWith('/') || /\/[^/]*\.html?$/i.test(url.pathname));

self.addEventListener('fetch', e => {
  const req = e.request;
  // Skip anything non-GET, opaque, or non-http(s). That last one matters: cache.put() on a blob:, data:
  // or extension URL throws TypeError, and here it would break the app's own image-loading promise chain.
  if (req.method !== 'GET' || req.mode === 'no-cors' || !/^https?:/.test(req.url)) return;

  const url = new URL(req.url);
  if (url.origin === self.location.origin && url.pathname.endsWith('/sw.js')) return;

  e.respondWith(cacheFirst(req, url));
});

/* match() takes one request; matchAll() takes the array and returns hits in argument order. */
const shell = cache => cache.matchAll(['./', './index.html']).then(hits => hits[0]);

async function cacheFirst(req, url) {
  const cache = await caches.open(CACHE);
  const hit = await cache.match(req, { ignoreSearch: isShell(url) });   // index.html?x=1 → the same entry

  /* A miss is folded onto the shell so a deep link still boots the app offline — but only for same-origin
     requests. Handing an image or a cross-origin request an HTML page would be worse than failing it. */
  const rescue = async () => (await shell(cache))
    || (url.origin === self.location.origin
        ? fetch(req).then(r => keep(req, cache, r)).catch(() => Response.error())
        : fetch(req));

  if (hit) { refresh(req, cache); return hit; }
  return rescue();
}

/* Background top-up. Failures are swallowed: an offline refresh is the normal case, and leaving the
   promise unhandled would surface as a noisy page-level unhandledrejection. */
async function refresh(req, cache) {
  try {
    const fresh = await fetch(req, { cache:'reload' });
    if (fresh && fresh.ok && fresh.type === 'basic') await cache.put(req, fresh.clone());
  } catch { /* offline — the cached copy stays put */ }
}

async function keep(req, cache, res) {
  if (res && res.ok && res.type === 'basic') await cache.put(req, res.clone());
  return res;
}