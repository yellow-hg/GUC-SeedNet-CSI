// 守望小程序 · 设置
const api = require('../../utils/api.js')

Page({
  data: {
    api: '',
    elder: '爷爷',
    room: '主卧',
    phone: '',
    sound: true,
    intervalLabels: ['每 1 秒（默认，最及时）', '每 2 秒', '每 3 秒', '每 5 秒'],
    intervalValues: [1, 2, 3, 5],
    intervalIndex: 0,
    testText: '',
    testClass: '',
    testing: false
  },

  onShow() { this.load() },

  load() {
    const s = api.getSettings()
    let idx = this.data.intervalValues.indexOf(parseInt(s.interval, 10) || 1)
    if (idx < 0) idx = 0
    this.setData({
      api: s.api,
      elder: s.elder,
      room: s.room,
      phone: s.phone || '',
      sound: !!s.sound,
      intervalIndex: idx,
      testText: '',
      testClass: ''
    })
  },

  onApi(e) { this.setData({ api: e.detail.value }) },
  onElder(e) { this.setData({ elder: e.detail.value }) },
  onRoom(e) { this.setData({ room: e.detail.value }) },
  onPhone(e) { this.setData({ phone: e.detail.value }) },
  onSound(e) { this.setData({ sound: e.detail.value }) },
  onInterval(e) { this.setData({ intervalIndex: parseInt(e.detail.value, 10) || 0 }) },

  save() {
    api.saveSettings({
      api: String(this.data.api || '').trim(),
      elder: String(this.data.elder || '').trim() || '爷爷',
      room: String(this.data.room || '').trim() || '主卧',
      phone: String(this.data.phone || '').trim(),
      sound: !!this.data.sound,
      interval: this.data.intervalValues[this.data.intervalIndex] || 1
    })
    wx.showToast({ title: '已保存', icon: 'success' })
  },

  reset() {
    try { wx.removeStorageSync(api.STORAGE_KEY) } catch (e) { }
    this.load()
    wx.showToast({ title: '已恢复默认', icon: 'none' })
  },

  test() {
    if (this.data.testing) return
    const base = String(this.data.api || '').trim().replace(/\/+$/, '') || api.DEFAULTS.api
    this.setData({ testing: true, testText: '正在连接…', testClass: '' })
    wx.request({
      url: base + '/health',
      method: 'GET',
      timeout: 3000,
      success: (res) => {
        if (res.statusCode >= 200 && res.statusCode < 300 && res.data && res.data.status === 'ok') {
          const dev = res.data.device ? (' · 设备：' + res.data.device) : ''
          const model = res.data.model ? (' · 模型：' + res.data.model) : ''
          this.setData({ testing: false, testText: '连接成功' + dev + model + '。回到首页就能看到状态。', testClass: 'test-ok' })
        } else {
          this.setData({ testing: false, testText: '连上了，但返回异常。请确认地址是否指向守望服务。', testClass: 'test-bad' })
        }
      },
      fail: () => {
        this.setData({
          testing: false,
          testText: '连不上。请检查：①地址和端口是否正确；②手机与树莓派/电脑是否同一 Wi-Fi；③服务是否已启动。',
          testClass: 'test-bad'
        })
      }
    })
  },

  copyHint() {
    wx.setClipboardData({
      data: this.data.api,
      success: () => wx.showToast({ title: '地址已复制', icon: 'none' })
    })
  }
})
