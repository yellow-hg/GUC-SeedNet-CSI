// 守望小程序 · 今天的记录
const api = require('../../utils/api.js')

function cn(v) {
  if (v === null || v === undefined || v === '') return '—'
  return String(v)
}

function parseTs(ts) {
  if (!ts) return null
  const m = String(ts).match(/(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2}):(\d{2})/)
  if (!m) return null
  return new Date(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], +m[6])
}

function hhmm(ts) {
  const d = parseTs(ts)
  if (!d) return '--:--'
  const h = ('0' + d.getHours()).slice(-2)
  const m = ('0' + d.getMinutes()).slice(-2)
  return h + ':' + m
}

function todayStr() {
  const d = new Date()
  return d.getFullYear() + '-' + ('0' + (d.getMonth() + 1)).slice(-2) + '-' + ('0' + d.getDate()).slice(-2)
}

function pct(v) {
  const n = parseFloat(v)
  return isFinite(n) ? (n * 100).toFixed(1) + '%' : '—'
}

function classify(ev) {
  const k = ev.kind || ''
  const p = ev.payload || {}
  if (k === 'predict') {
    if (p.activity === '跌倒') return { show: true, t: '检测到疑似跌倒', c: 't-red', d: '置信 ' + pct(p.conf) }
    if (p.abstain) return { show: true, t: '系统看不太清', c: 't-amber', d: '当时未能确认动作' }
    return { show: false }
  }
  if (k === 'sense') return { show: false }
  if (k === 'fall_alarm') return { show: true, t: '跌倒告警', c: 't-red', d: '置信 ' + pct(p.conf) + (p.room ? ' · ' + p.room : '') }
  if (k === 'fall_escalation') return { show: true, t: '告警升级', c: 't-red', d: '已持续 ' + Math.round(parseFloat(p.age_s) || 0) + ' 秒未确认' }
  if (k === 'alert_ack') return { show: true, t: '已确认', c: 't-green', d: (p.operator ? p.operator + ' 确认' : '家人已确认') }
  if (k === 'service_start') return { show: true, t: '设备启动', c: '', d: p.model ? '模型 ' + p.model : '服务已就绪' }
  return { show: false }
}

Page({
  data: {
    dayText: '',
    chips: { fall: 0, ack: 0, upd: 0 },
    items: [],
    onlyAlert: false,
    loading: true,
    error: false,
    emptyText: '今天还没有需要关注的记录'
  },

  onLoad() {
    const d = new Date()
    const w = ['周日', '周一', '周二', '周三', '周四', '周五', '周六'][d.getDay()]
    this.setData({ dayText: (d.getMonth() + 1) + ' 月 ' + d.getDate() + ' 日 · ' + w })
  },

  onShow() {
    this.load()
    this.stop()
    this.timer = setInterval(() => this.load(), 15000)
  },
  onHide() { this.stop() },
  onUnload() { this.stop() },
  stop() { if (this.timer) { clearInterval(this.timer); this.timer = null } },

  load() {
    api.getChainTail(500).then((r) => {
      if (!r.ok || !Array.isArray(r.data)) {
        this.setData({ loading: false, error: true })
        return
      }
      this.cache = r.data
      this.render(r.data)
    })
  },

  render(events) {
    const today = todayStr()
    const items = []
    const chips = { fall: 0, ack: 0, upd: 0 }
    ;(events || []).forEach((ev, evIndex) => {
      if (!ev || !ev.ts) return
      if (String(ev.ts).slice(0, 10) !== today) return
      const c = classify(ev)
      if (ev.kind === 'fall_alarm' || ev.kind === 'fall_escalation' ||
          (ev.kind === 'predict' && (ev.payload || {}).activity === '跌倒')) chips.fall += 1
      if (ev.kind === 'alert_ack') chips.ack += 1
      if (ev.kind === 'predict' || ev.kind === 'sense') chips.upd += 1
      if (c.show) {
        items.push({
          id: ev.ts + '|' + ev.kind + '|' + evIndex,
          time: hhmm(ev.ts),
          ts: ev.ts,
          title: c.t,
          cls: c.c,
          desc: c.d,
          kind: ev.kind
        })
      }
    })
    items.sort((a, b) => String(b.ts).localeCompare(String(a.ts)))
    const view = this.data.onlyAlert
      ? items.filter((x) => x.cls === 't-red' || x.cls === 't-amber' || x.kind === 'alert_ack')
      : items
    this.setData({
      chips: chips,
      items: view,
      loading: false,
      error: false,
      emptyText: this.data.onlyAlert ? '今天没有告警，一切正常' : '今天还没有需要关注的记录'
    })
  },

  switchFilter(e) {
    const only = e.currentTarget.dataset.only === '1'
    this.setData({ onlyAlert: only })
    if (this.cache) this.render(this.cache)
  },

  refresh() { this.load() }
})
