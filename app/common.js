/* 守望 PWA · 公共逻辑
 * 只做家庭视角需要的事：读状态、判状态色、格式化中文、兜底网络错误。
 * 不暴露任何内部字段名给用户界面（无 CSI / probs9 / embedding 字样）。
 */
(function (global) {
  'use strict';

  var LS_KEY = 'watchman.pwa.v1';
  var DEFAULTS = { api: '', elder: '爷爷', room: '主卧', phone: '', sound: true, interval: 3, theme: 'auto' };
  var CLASSES = ['无人', '坐着', '行走', '跑步', '转身', '跳跃', '挥手', '蹲下', '跌倒'];
  var EN2CN = {
    empty: '无人', sit: '坐着', walk: '行走', run: '跑步', turn: '转身', jump: '跳跃',
    wave: '挥手', squat: '蹲下', fall: '跌倒', stand: '站立', standup: '起立',
    unknown: '—', none: '—', absent: '无人'
  };

  function clamp(n, a, b) { return Math.min(b, Math.max(a, n)); }
  function num(v) { var n = parseFloat(v); return isFinite(n) ? n : null; }
  function trimSlash(s) { return String(s || '').replace(/\/+$/, ''); }

  /* ---------------- 设置 ---------------- */
  function readSettings() {
    var out = {};
    for (var k in DEFAULTS) { if (Object.prototype.hasOwnProperty.call(DEFAULTS, k)) out[k] = DEFAULTS[k]; }
    try {
      var raw = localStorage.getItem(LS_KEY);
      if (!raw) return out;
      var o = JSON.parse(raw);
      for (var k2 in DEFAULTS) {
        if (Object.prototype.hasOwnProperty.call(DEFAULTS, k2) && o[k2] !== undefined && o[k2] !== null) out[k2] = o[k2];
      }
    } catch (e) { /* 隐私模式/损坏：用默认值 */ }
    return out;
  }

  function saveSettings(patch) {
    var s = readSettings();
    for (var k in patch) { if (Object.prototype.hasOwnProperty.call(patch, k)) s[k] = patch[k]; }
    try { localStorage.setItem(LS_KEY, JSON.stringify(s)); } catch (e) { /* 忽略 */ }
    return s;
  }

  function applyTheme(theme) {
    var el = document.documentElement;
    if (theme === 'light' || theme === 'dark') el.setAttribute('data-theme', theme);
    else el.removeAttribute('data-theme');
  }

  /* ---------------- 接口 ---------------- */
  function apiBase() {
    var q = null;
    try { q = new URLSearchParams(location.search).get('api'); } catch (e) { }
    if (q) return trimSlash(q);
    var s = readSettings();
    if (s.api) return trimSlash(s.api);
    if (location.port === '8321') return '';           // 与 API 同源
    return 'http://127.0.0.1:8321';                    // 本机默认
  }

  function urlFor(path) {
    if (/^https?:\/\//i.test(path)) return path;
    return apiBase() + path;
  }

  function fetchTimeout(url, opts, ms) {
    opts = opts || {};
    ms = ms || 5000;
    if (typeof AbortController === 'function') {
      var ctrl = new AbortController();
      var timer = setTimeout(function () { try { ctrl.abort(); } catch (e) { } }, ms);
      opts.signal = ctrl.signal;
      return fetch(url, opts).then(function (r) {
        clearTimeout(timer);
        return r;
      }, function (e) {
        clearTimeout(timer);
        throw e;
      });
    }
    return Promise.race([
      fetch(url, opts),
      new Promise(function (_, rej) { setTimeout(function () { rej(new Error('timeout')); }, ms); })
    ]);
  }

  function getJSON(path, ms) {
    return fetchTimeout(urlFor(path), { cache: 'no-store', headers: { 'Accept': 'application/json' } }, ms || 5000)
      .then(function (r) {
        if (!r.ok) throw new Error('HTTP ' + r.status);
        return r.json();
      });
  }

  function postJSON(path, body, ms) {
    return fetchTimeout(urlFor(path), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Accept': 'application/json' },
      body: JSON.stringify(body || {})
    }, ms || 5000).then(function (r) {
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return r.json();
    });
  }

  /* ---------------- 状态归一化 ---------------- */
  function cn(v) {
    if (v === null || v === undefined || v === '') return '—';
    var s = String(v);
    return EN2CN[s.toLowerCase()] || s;
  }

  function normalize(s) {
    s = s || {};
    var probs = (s.probs9 && typeof s.probs9 === 'object') ? s.probs9 : null;
    var votes = Array.isArray(s.votes) ? s.votes : [];
    var final = cn(s.final_activity);
    if (final === '—') {
      if (s.presence === false) final = '无人';
      else if (s.abstain) final = '不确定';
    }
    var agree = 0;
    for (var i = 0; i < votes.length; i++) { if (cn(votes[i] && votes[i].class) === final) agree++; }
    var total = votes.length;
    if (!total && typeof s.agreement === 'number') {
      // 没有逐模型投票时，用一致度字段估算（分母按 3 个模型）
      total = 3;
      agree = Math.round(clamp(s.agreement, 0, 1) * 3);
    }
    return {
      raw: s, ts: s.ts || null, presence: s.presence,
      final: final, conf: num(s.conf), abstain: !!s.abstain,
      fall: String(s.fall_state || 'NONE').toUpperCase(),
      drift: num(s.drift), probs: probs, votes: votes,
      agree: agree, total: total, agreement: num(s.agreement),
      offline: s._offline === true || s.offline === true
    };
  }

  function statusOf(st, offline) {
    if (offline || (st && st.offline)) {
      return { key: 'off', cls: 'st-off', label: '设备离线', big: '设备离线', color: '#64748b' };
    }
    if (!st) return { key: 'wait', cls: 'st-off', label: '正在连接', big: '—', color: '#64748b' };
    var f = st.fall || 'NONE';
    if (f === 'CONFIRMED' || f === 'ESCALATED' || st.final === '跌倒') {
      return { key: 'fall', cls: 'st-danger', label: '跌倒告警', big: '跌倒', color: '#ef4444' };
    }
    if (f === 'WATCH') {
      return { key: 'watch', cls: 'st-warn', label: '疑似跌倒 · 请确认', big: '疑似跌倒', color: '#f59e0b' };
    }
    if (st.abstain || st.final === '不确定') {
      return { key: 'unsure', cls: 'st-warn', label: '状态不确定', big: '不确定', color: '#f59e0b' };
    }
    if (st.presence === false || st.final === '无人') {
      return { key: 'empty', cls: 'st-ok', label: '房间无人', big: '无人', color: '#22c55e' };
    }
    return { key: 'ok', cls: 'st-ok', label: '状态正常', big: st.final, color: '#22c55e' };
  }

  /* ---------------- 格式化 ---------------- */
  function pct(v) { return (v === null || v === undefined || !isFinite(v)) ? '—' : (v * 100).toFixed(1) + '%'; }

  function ago(ts, lastOk) {
    var t = null;
    if (ts) { var p = Date.parse(ts); if (isFinite(p)) t = p; }
    if (!t) t = lastOk || null;
    if (!t) return '—';
    var d = Math.max(0, Date.now() - t) / 1000;
    if (d < 2) return '刚刚';
    if (d < 60) return Math.floor(d) + ' 秒前';
    if (d < 3600) return Math.floor(d / 60) + ' 分钟前';
    if (d < 86400) return Math.floor(d / 3600) + ' 小时前';
    return Math.floor(d / 86400) + ' 天前';
  }

  function hhmm(ts) {
    if (!ts) return '--:--';
    var d = new Date(ts);
    if (isNaN(d.getTime())) return '--:--';
    return ('0' + d.getHours()).slice(-2) + ':' + ('0' + d.getMinutes()).slice(-2);
  }

  function todayStr() {
    var d = new Date();
    return d.getFullYear() + '-' + ('0' + (d.getMonth() + 1)).slice(-2) + '-' + ('0' + d.getDate()).slice(-2);
  }

  function esc(s) {
    return String(s === null || s === undefined ? '' : s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }

  /* ---------------- 声音与提示 ---------------- */
  var audioCtx = null;
  function beep(times) {
    if (!readSettings().sound) return;
    try {
      var AC = global.AudioContext || global.webkitAudioContext;
      if (!AC) return;
      audioCtx = audioCtx || new AC();
      if (audioCtx.state === 'suspended') audioCtx.resume();
      var n = times || 2;
      for (var i = 0; i < n; i++) {
        var t0 = audioCtx.currentTime + i * 0.34;
        var osc = audioCtx.createOscillator();
        var g = audioCtx.createGain();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(i % 2 ? 660 : 880, t0);
        g.gain.setValueAtTime(0.0001, t0);
        g.gain.exponentialRampToValueAtTime(0.18, t0 + 0.03);
        g.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.26);
        osc.connect(g); g.connect(audioCtx.destination);
        osc.start(t0); osc.stop(t0 + 0.3);
      }
    } catch (e) { /* 浏览器限制自动播放时静默失败 */ }
  }

  var toastTimer = null;
  function toast(msg, ms) {
    var el = document.getElementById('toast');
    if (!el) {
      el = document.createElement('div');
      el.id = 'toast';
      el.setAttribute('role', 'status');
      document.body.appendChild(el);
    }
    el.textContent = msg;
    el.classList.add('show');
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { el.classList.remove('show'); }, ms || 2400);
  }

  /* ---------------- Service Worker ---------------- */
  function registerSW() {
    if (!('serviceWorker' in navigator)) return;
    var secure = location.protocol === 'https:' ||
      location.hostname === 'localhost' || location.hostname === '127.0.0.1';
    if (!secure) return;   // 局域网 HTTP 下浏览器不允许注册
    navigator.serviceWorker.register('./service-worker.js').catch(function () { /* 静默失败 */ });
  }

  function el(id) { return document.getElementById(id); }

  applyTheme(readSettings().theme);

  global.W = {
    LS_KEY: LS_KEY, DEFAULTS: DEFAULTS, CLASSES: CLASSES,
    readSettings: readSettings, saveSettings: saveSettings, applyTheme: applyTheme,
    apiBase: apiBase, urlFor: urlFor, getJSON: getJSON, postJSON: postJSON,
    normalize: normalize, statusOf: statusOf, cn: cn,
    pct: pct, ago: ago, hhmm: hhmm, todayStr: todayStr, esc: esc,
    beep: beep, toast: toast, registerSW: registerSW, el: el
  };
})(window);
