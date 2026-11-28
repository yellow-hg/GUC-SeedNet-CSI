// 守望小程序 · 统一请求封装
// 约定：永不向外抛异常；失败返回 { ok:false, data:null, offline:true }
// 超时 3 秒；失败自动重试 1 次。
const DEFAULTS = {
  api: 'http://192.168.4.1:8321',
  sound: true,
  interval: 1,
  elder: '爷爷',
  room: '主卧',
  phone: ''
}

const STORAGE_KEY = 'watchman_mp'

function getSettings() {
  const out = Object.assign({}, DEFAULTS)
  try {
    const saved = wx.getStorageSync(STORAGE_KEY)
    if (saved && typeof saved === 'object') {
      Object.keys(DEFAULTS).forEach(function (k) {
        if (saved[k] !== undefined && saved[k] !== null) out[k] = saved[k]
      })
    }
  } catch (e) { /* 忽略 */ }
  return out
}

function saveSettings(patch) {
  const s = Object.assign(getSettings(), patch || {})
  try { wx.setStorageSync(STORAGE_KEY, s) } catch (e) { /* 忽略 */ }
  return s
}

function base() {
  const s = getSettings()
  return String(s.api || DEFAULTS.api).replace(/\/+$/, '')
}

/**
 * 发一个请求：超时 3s，失败重试 1 次，永不 reject。
 * @param {string} path 例如 '/api/state'
 * @param {object} opt { method, data, timeout }
 * @returns {Promise<{ok:boolean,data:any,status?:number}>}
 */
function request(path, opt) {
  opt = opt || {}
  const url = base() + path
  const method = (opt.method || 'GET').toUpperCase()
  const timeout = opt.timeout || 3000

  return new Promise(function (resolve) {
    let settled = false
    let attempts = 0

    function finish(result) {
      if (settled) return
      settled = true
      resolve(result)
    }

    function fire() {
      attempts += 1
      wx.request({
        url: url,
        method: method,
        data: opt.data,
        timeout: timeout,
        header: { 'content-type': 'application/json' },
        success: function (res) {
          if (res.statusCode >= 200 && res.statusCode < 300) {
            finish({ ok: true, data: res.data, status: res.statusCode })
          } else if (attempts < 2) {
            setTimeout(fire, 300)
          } else {
            finish({ ok: false, data: null, status: res.statusCode })
          }
        },
        fail: function () {
          if (attempts < 2) setTimeout(fire, 300)
          else finish({ ok: false, data: null })
        }
      })
    }

    fire()
  })
}

function getState() { return request('/api/state') }
function getHealth() { return request('/health') }
function getChainTail(n) { return request('/chain/tail?n=' + (n || 200)) }
function ack(room, operator) {
  return request('/alert/ack', { method: 'POST', data: { room: room, operator: operator || '家属' } })
}

module.exports = {
  DEFAULTS: DEFAULTS,
  STORAGE_KEY: STORAGE_KEY,
  getSettings: getSettings,
  saveSettings: saveSettings,
  base: base,
  request: request,
  getState: getState,
  getHealth: getHealth,
  getChainTail: getChainTail,
  ack: ack
}
