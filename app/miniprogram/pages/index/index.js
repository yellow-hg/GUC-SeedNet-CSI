// 守望小程序 · 首页（家属视角）
const api = require('../../utils/api.js')

const CLASSES = ['无人', '坐着', '行走', '跑步', '转身', '跳跃', '挥手', '蹲下', '跌倒']
const CN = {
  empty: '无人', sit: '坐着', walk: '行走', run: '跑步', turn: '转身', jump: '跳跃',
  wave: '挥手', squat: '蹲下', fall: '跌倒', stand: '站立', standup: '起立',
  unknown: '—', none: '—', absent: '无人'
}
const MODEL_CN = { A_super9: '模型一', B_p03: '模型二', C_unified: '模型三' }

function cn(v) {
  if (v === null || v === undefined || v === '') return '—'
  const s = String(v)
  return CN[s.toLowerCase()] || s
}

function parseTs(ts) {
  if (!ts) return null
  const m = String(ts).match(/(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2}):(\d{2})/)
  if (!m) return null
  return new Date(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], +m[6]).getTime()
}

function pct(v) {
  const n = parseFloat(v)
  return isFinite(n) ? (n * 100).toFixed(1) + '%' : '—'
}

function agoText(ts, lastOk) {
  let t = parseTs(ts)
  if (!t) t = lastOk || 0
  if (!t) return '—'
  const d = Math.max(0, Date.now() - t) / 1000
  if (d < 2) return '刚刚'
  if (d < 60) return Math.floor(d) + ' 秒前'
  if (d < 3600) return Math.floor(d / 60) + ' 分钟前'
  if (d < 86400) return Math.floor(d / 3600) + ' 小时前'
  return Math.floor(d / 86400) + ' 天前'
}

Page({
  data: {
    elder: '爷爷',
    room: '主卧',
    offline: false,
    status: { cls: 'hero-off', label: '正在连接', big: '—', color: '#64748b', badge: '等待数据' },
    confText: '—',
    agreeText: '—',
    agoText: '—',
    probs: [],
    probsShown: [],
    expanded: false,
    votes: [],
    isFall: false,
    nowText: '正在连接家里…'
  },

  onLoad() {
    this.settings = api.getSettings()
    this.failCount = 0
    this.lastOk = 0
    this.lastTs = null
    this.wasFall = false
    this.offlineToastShown = false
    this.setData({ elder: this.settings.elder, room: this.settings.room })
    this.initAudio()
    this.start()
  },

  onShow() {
    const s = api.getSettings()
    const changed = !this.settings || s.interval !== this.settings.interval || s.api !== this.settings.api
    this.settings = s
    this.setData({ elder: s.elder, room: s.room })
    if (changed) this.start()
    this.tick()
  },

  onHide() { this.stop() },
  onUnload() { this.stop(); if (this.audio) { try { this.audio.destroy() } catch (e) { } } },

  initAudio() {
    try {
      this.audio = wx.createInnerAudioContext()
      this.audio.src = '/assets/alert.wav'
      this.audio.volume = 1
    } catch (e) { this.audio = null }
  },

  start() {
    this.stop()
    this.tick()
    const ms = Math.max(1, Math.min(10, parseInt(this.settings.interval, 10) || 1)) * 1000
    this.pollTimer = setInterval(() => this.tick(), ms)
    this.agoTimer = setInterval(() => {
      this.setData({ agoText: agoText(this.lastTs, this.lastOk) })
    }, 1000)
  },

  stop() {
    if (this.pollTimer) { clearInterval(this.pollTimer); this.pollTimer = null }
    if (this.agoTimer) { clearInterval(this.agoTimer); this.agoTimer = null }
  },

  tick() {
    api.getState().then((r) => {
      if (!r.ok || !r.data || r.data._offline) {
        this.failCount += 1
        if (this.failCount >= 2) this.setOffline(true)
        this.setData({ agoText: agoText(this.lastTs, this.lastOk) })
        return
      }
      this.failCount = 0
      this.lastOk = Date.now()
      if (this.data.offline) this.setOffline(false)
      this.apply(r.data)
    })
  },

  setOffline(on) {
    if (on && !this.data.offline) {
      wx.showToast({ title: '设备离线', icon: 'none', duration: 2000 })
    }
    this.setData({ offline: on })
  },

  apply(raw) {
    const final = cn(raw.final_activity) === '—'
      ? (raw.presence === false ? '无人' : (raw.abstain ? '不确定' : '—'))
      : cn(raw.final_activity)
    const fall = String(raw.fall_state || 'NONE').toUpperCase()
    const isFall = fall === 'CONFIRMED' || fall === 'ESCALATED' || final === '跌倒'
    this.lastTs = raw.ts || null

    let status
    if (isFall) {
      status = { cls: 'hero-danger', label: '跌倒告警', big: '跌倒', color: '#ef4444', badge: '系统很确定 · 请立即确认' }
    } else if (fall === 'WATCH') {
      status = { cls: 'hero-warn', label: '疑似跌倒 · 请确认', big: '疑似跌倒', color: '#f59e0b', badge: '系统有怀疑 · 请看一眼' }
    } else if (raw.abstain || final === '不确定') {
      status = { cls: 'hero-warn', label: '系统看不太清', big: '不确定', color: '#f59e0b', badge: '系统看不太清' }
    } else if (raw.presence === false || final === '无人') {
      status = { cls: 'hero-ok', label: '房间没人', big: '无人', color: '#22c55e', badge: '房间现在是空的' }
    } else {
      const conf = parseFloat(raw.conf)
      const word = conf >= 0.9 ? '系统很确定' : (conf >= 0.7 ? '系统比较确定' : '系统不太确定')
      status = { cls: 'hero-ok', label: '状态正常', big: final, color: '#22c55e', badge: word }
    }

    // 三模型投票
    const votes = Array.isArray(raw.votes) ? raw.votes : []
    const votesView = votes.map((v, i) => ({
      key: i,
      model: MODEL_CN[v.model] || ('模型' + (i + 1)),
      cls: cn(v.class),
      pct: pct(v.conf)
    }))

    // 一致度
    let total = votes.length
    let agree = 0
    votes.forEach((v) => { if (cn(v.class) === final) agree += 1 })
    if (!total && typeof raw.agreement === 'number') {
      total = 3
      agree = Math.round(Math.max(0, Math.min(1, raw.agreement)) * 3)
    }
    const agreeText = (total && final !== '不确定') ? (agree + '/' + total) : '—'

    // 9 类概率（排序 + 补齐）
    let entries = []
    const probs = raw.probs9 || null
    if (probs && typeof probs === 'object') {
      Object.keys(probs).forEach((k) => {
        const v = parseFloat(probs[k])
        if (isFinite(v)) entries.push({ name: cn(k), value: v })
      })
    }
    entries.sort((a, b) => b.value - a.value)
    CLASSES.forEach((c) => {
      if (!entries.some((e) => e.name === c)) entries.push({ name: c, value: 0 })
    })
    entries = entries.map((e) => ({
      name: e.name,
      pct: Math.round(Math.max(0, Math.min(1, e.value)) * 1000) / 10,
      pctText: (Math.max(0, Math.min(1, e.value)) * 100).toFixed(1) + '%',
      isFall: e.name === '跌倒'
    }))
    const probsShown = this.data.expanded ? entries : entries.slice(0, 3)

    this.setData({
      status: status,
      isFall: isFall,
      confText: pct(raw.conf),
      agreeText: agreeText,
      agoText: agoText(raw.ts, this.lastOk),
      probs: entries,
      probsShown: probsShown,
      votes: votesView,
      nowText: isFall ? (this.settings.elder + '可能跌倒了')
        : (status.label === '状态正常' ? (this.settings.elder + '现在') : status.badge)
    })

    // 告警声音：从"非跌倒"进入"跌倒"时响一次
    if (isFall && !this.wasFall) {
      wx.vibrateLong({ fail: function () { } })
      if (this.settings.sound && this.audio) {
        try { this.audio.stop(); this.audio.play() } catch (e) { }
      }
      wx.showToast({ title: '检测到疑似跌倒', icon: 'none', duration: 2500 })
    }
    this.wasFall = isFall
  },

  toggleMore() {
    const expanded = !this.data.expanded
    this.setData({
      expanded: expanded,
      probsShown: expanded ? this.data.probs : this.data.probs.slice(0, 3)
    })
  },

  callHelper() {
    const phone = String(this.settings.phone || '').replace(/[^\d+]/g, '')
    if (!phone) {
      wx.showToast({ title: '请先在设置里填护工电话', icon: 'none' })
      return
    }
    wx.makePhoneCall({ phoneNumber: phone, fail: function () { } })
  },

  goHistory() { wx.switchTab({ url: '/pages/history/history' }) },

  ack() {
    if (!this.data.isFall) {
      wx.showToast({ title: '当前没有需要确认的告警', icon: 'none' })
      return
    }
    api.ack(this.settings.room, '家属').then((r) => {
      wx.showToast({ title: r.ok ? '已确认，感谢' : '已在本机确认', icon: r.ok ? 'success' : 'none' })
    })
  }
})
