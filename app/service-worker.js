/* 守望 PWA · Service Worker
 * 目标：断网也能打开壳页面；状态接口 network-first（5 秒超时回退缓存）；
 * 离线且无缓存时返回合成 JSON（{_offline:true}），让页面显示"设备离线"而不是白屏/报错。
 */
'use strict';

var VERSION = 'watchman-pwa-1.0.0';
var SHELL_CACHE = VERSION + '-shell';
var API_CACHE = VERSION + '-api';

var SHELL = [
  './',
  './index.html',
  './history.html',
  './settings.html',
  './common.css',
  './common.js',
  './manifest.webmanifest',
  './icons/icon-192.png',
  './icons/icon-512.png',
  './icons/apple-touch-icon-180.png',
  './icons/favicon-32.png'
];

var API_PATHS = ['/api/state', '/chain/tail'];

self.addEventListener('install', function (event) {
  event.waitUntil(
    caches.open(SHELL_CACHE).then(function (cache) {
      // 逐个加入：某个图标缺失不阻断整个安装
      return Promise.all(SHELL.map(function (url) {
        return cache.add(new Request(url, { cache: 'reload' })).catch(function () { });
      }));
    }).then(function () { return self.skipWaiting(); })
  );
});

self.addEventListener('activate', function (event) {
  event.waitUntil(
    caches.keys().then(function (keys) {
      return Promise.all(keys.map(function (k) {
        if (k !== SHELL_CACHE && k !== API_CACHE) return caches.delete(k);
        return null;
      }));
    }).then(function () { return self.clients.claim(); })
  );
});

function timeoutFetch(request, ms) {
  return new Promise(function (resolve, reject) {
    var done = false;
    var timer = setTimeout(function () {
      if (!done) { done = true; reject(new Error('timeout')); }
    }, ms);
    fetch(request).then(function (res) {
      if (!done) { done = true; clearTimeout(timer); resolve(res); }
    }, function (err) {
      if (!done) { done = true; clearTimeout(timer); reject(err); }
    });
  });
}

function isApi(url) {
  var p = url.pathname;
  for (var i = 0; i < API_PATHS.length; i++) {
    if (p === API_PATHS[i] || p.indexOf(API_PATHS[i] + '/') === 0) return true;
  }
  return false;
}

function offlineJSON() {
  return new Response(JSON.stringify({
    _offline: true,
    ts: null,
    final_activity: null,
    probs9: null,
    _hint: '设备离线'
  }), {
    status: 200,
    headers: { 'Content-Type': 'application/json', 'X-Watchman-Offline': '1' }
  });
}

self.addEventListener('fetch', function (event) {
  var req = event.request;
  if (req.method !== 'GET') return;

  var url;
  try { url = new URL(req.url); } catch (e) { return; }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') return;

  // 1) 状态/记录接口：network-first，5 秒超时回退缓存
  if (isApi(url)) {
    event.respondWith(
      timeoutFetch(req, 5000).then(function (res) {
        if (res && res.ok) {
          var copy = res.clone();
          caches.open(API_CACHE).then(function (c) { c.put(req, copy); }).catch(function () { });
        }
        return res;
      }).catch(function () {
        return caches.match(req).then(function (hit) {
          return hit || offlineJSON();
        });
      })
    );
    return;
  }

  // 2) 页面导航：network-first，失败回退缓存首页
  if (req.mode === 'navigate') {
    event.respondWith(
      timeoutFetch(req, 3500).then(function (res) {
        var copy = res.clone();
        caches.open(SHELL_CACHE).then(function (c) { c.put(req, copy); }).catch(function () { });
        return res;
      }).catch(function () {
        return caches.match(req).then(function (hit) {
          return hit || caches.match('./index.html');
        });
      })
    );
    return;
  }

  // 3) 同源静态资源：cache-first，后台更新
  if (url.origin === self.location.origin) {
    event.respondWith(
      caches.match(req).then(function (hit) {
        if (hit) {
          fetch(req).then(function (res) {
            if (res && res.ok) {
              caches.open(SHELL_CACHE).then(function (c) { c.put(req, res.clone()); }).catch(function () { });
            }
          }).catch(function () { });
          return hit;
        }
        return fetch(req).then(function (res) {
          if (res && res.ok && res.type === 'basic') {
            var copy = res.clone();
            caches.open(SHELL_CACHE).then(function (c) { c.put(req, copy); }).catch(function () { });
          }
          return res;
        });
      })
    );
    return;
  }

  // 4) 其他跨源 GET：直连，不缓存
});

self.addEventListener('message', function (event) {
  if (event.data && event.data.type === 'SKIP_WAITING') self.skipWaiting();
});

/* ---------------- Web Push（可选，见 push.md）----------------
 * 收到推送时只显示"有情况，请查看"，不在通知栏放姓名/房间/置信度。
 */
self.addEventListener('push', function (event) {
  var data = {};
  try { data = event.data ? event.data.json() : {}; } catch (e) { data = {}; }
  var title = data.title || '守望提醒';
  var body = data.body || '家里有新的情况，请打开查看。';
  var url = data.url || './index.html';
  event.waitUntil(
    self.registration.showNotification(title, {
      body: body,
      icon: './icons/icon-192.png',
      badge: './icons/favicon-32.png',
      tag: 'watchman-alert',
      renotify: true,
      data: { url: url },
      vibrate: [180, 80, 180]
    })
  );
});

self.addEventListener('notificationclick', function (event) {
  event.notification.close();
  var url = (event.notification.data && event.notification.data.url) || './index.html';
  event.waitUntil(
    self.clients.matchAll({ type: 'window', includeUncontrolled: true }).then(function (list) {
      for (var i = 0; i < list.length; i++) {
        if (list[i].url.indexOf(url) >= 0) return list[i].focus();
      }
      return self.clients.openWindow(url);
    })
  );
});

