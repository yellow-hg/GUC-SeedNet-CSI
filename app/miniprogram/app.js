// 守望小程序 · 全局入口
const api = require('./utils/api.js')

App({
  globalData: {
    version: '1.0.0'
  },
  onLaunch() {
    // 兼容旧版本：把默认服务器地址写进缓存（用户可在设置页改）
    const s = api.getSettings()
    if (!s.api) api.saveSettings({ api: api.DEFAULTS.api })
  },
  onShow() {
    // 从设置页返回时，页面自己在 onShow 里重新读取配置
  }
})
