import 'package:flutter/material.dart';

import '../main.dart';
import '../theme.dart';

class SettingsPage extends StatefulWidget {
  final AppController controller;
  const SettingsPage({super.key, required this.controller});

  @override
  State<SettingsPage> createState() => _SettingsPageState();
}

class _SettingsPageState extends State<SettingsPage> {
  late TextEditingController _baseUrl;
  late TextEditingController _broker;
  late TextEditingController _topic;
  late TextEditingController _token;
  late String _source;
  bool _busy = false;

  @override
  void initState() {
    super.initState();
    final s = widget.controller.settings;
    _baseUrl = TextEditingController(text: s.baseUrl);
    _broker = TextEditingController(text: s.broker);
    _topic = TextEditingController(text: s.topic);
    _token = TextEditingController(text: s.token);
    _source = s.source;
  }

  @override
  void dispose() {
    _baseUrl.dispose();
    _broker.dispose();
    _topic.dispose();
    _token.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final c = widget.controller;
    return ListenableBuilder(
      listenable: c,
      builder: (context, _) => ListView(
        padding: const EdgeInsets.all(16),
        children: [
          const Text('数据源', style: TextStyle(fontSize: 17, fontWeight: FontWeight.w800)),
          const SizedBox(height: 10),
          SegmentedButton<String>(
            segments: const [
              ButtonSegment(value: 'rest', label: Text('局域网 REST'), icon: Icon(Icons.wifi)),
              ButtonSegment(value: 'mqtt', label: Text('MQTT 跨网络'), icon: Icon(Icons.cloud)),
            ],
            selected: {_source},
            onSelectionChanged: (v) => setState(() => _source = v.first),
          ),
          const SizedBox(height: 8),
          Text(
            _source == 'rest'
                ? '同一 Wi-Fi 下直接访问 Pi（1 秒轮询，适合调试/家里用）。'
                : '通过 MQTT 代理跨网络接收（无需端口映射，适合子女远程看）。',
            style: TextStyle(color: dimColor, fontSize: 12.5),
          ),
          const SizedBox(height: 18),
          _section('REST 服务器'),
          TextField(
            controller: _baseUrl,
            decoration: const InputDecoration(
              labelText: 'Pi 地址',
              hintText: 'http://192.168.1.50:8321',
              helperText: '也可以用 http://watchman.local:8321',
            ),
          ),
          const SizedBox(height: 8),
          OutlinedButton.icon(
            onPressed: _busy ? null : _testRest,
            icon: const Icon(Icons.network_check),
            label: const Text('测试 REST 连接'),
          ),
          const SizedBox(height: 18),
          _section('MQTT（跨网络）'),
          TextField(
            controller: _broker,
            decoration: const InputDecoration(
              labelText: 'Broker 地址',
              hintText: 'ssl://broker.emqx.io:8883',
            ),
          ),
          const SizedBox(height: 8),
          TextField(
            controller: _topic,
            decoration: const InputDecoration(
              labelText: 'Topic',
              hintText: 'watchman/<deviceId>/state',
            ),
          ),
          const SizedBox(height: 8),
          TextField(
            controller: _token,
            obscureText: true,
            decoration: const InputDecoration(
              labelText: 'Token（可选，私有 broker 认证）',
              hintText: '公共 broker 可留空',
            ),
          ),
          const SizedBox(height: 8),
          OutlinedButton.icon(
            onPressed: _busy ? null : _testMqtt,
            icon: const Icon(Icons.cloud_done_outlined),
            label: const Text('测试 MQTT 连接'),
          ),
          const SizedBox(height: 10),
          Container(
            padding: const EdgeInsets.all(10),
            decoration: BoxDecoration(
              color: const Color(0xFF2A2108),
              borderRadius: BorderRadius.circular(8),
              border: Border.all(color: const Color(0xFF5A4715)),
            ),
            child: const Text(
              '⚠ 公共 broker（broker.emqx.io）仅用于演示，任何人只要知道 topic 就能订阅；'
              '生产请自建 Mosquitto/EMQX + TLS + 随机 topic token。',
              style: TextStyle(color: Color(0xFFEAB308), fontSize: 12.5),
            ),
          ),
          const SizedBox(height: 18),
          FilledButton.icon(
            onPressed: _busy ? null : _save,
            icon: const Icon(Icons.save),
            label: const Text('保存并应用'),
          ),
          const SizedBox(height: 8),
          TextButton(
            onPressed: _busy ? null : _reset,
            child: const Text('恢复默认设置'),
          ),
          const Divider(height: 30),
          Text('状态', style: TextStyle(color: dimColor, fontSize: 13)),
          const SizedBox(height: 6),
          Text('连接：${c.mqttStatus}${c.offline ? "（离线）" : ""}',
              style: TextStyle(color: c.offline ? const Color(0xFFEF4444) : const Color(0xFF22C55E))),
          if (c.lastError != null)
            Text('最近错误：${c.lastError}', style: TextStyle(color: dimColor, fontSize: 12)),
          const SizedBox(height: 6),
          Text('提示：REST 需要手机与 Pi 同一网络；MQTT 需要手机能访问外网（公共 broker 走 8883/TLS）。',
              style: TextStyle(color: dimColor, fontSize: 12)),
        ],
      ),
    );
  }

  Widget _section(String title) => Padding(
        padding: const EdgeInsets.only(bottom: 8),
        child: Text(title,
            style: TextStyle(fontSize: 15, fontWeight: FontWeight.w800, color: fgColor)),
      );

  Future<void> _testRest() async {
    setState(() => _busy = true);
    final msg = await widget.controller.testRest();
    if (!mounted) return;
    setState(() => _busy = false);
    _toast(msg);
  }

  Future<void> _testMqtt() async {
    setState(() => _busy = true);
    final msg = await widget.controller.testMqtt();
    if (!mounted) return;
    setState(() => _busy = false);
    _toast(msg);
  }

  Future<void> _save() async {
    setState(() => _busy = true);
    final s = AppSettings(
      source: _source,
      baseUrl: _baseUrl.text.trim().isEmpty ? 'http://127.0.0.1:8321' : _baseUrl.text.trim(),
      broker: _broker.text.trim().isEmpty ? 'ssl://broker.emqx.io:8883' : _broker.text.trim(),
      topic: _topic.text.trim().isEmpty ? 'watchman/demo/state' : _topic.text.trim(),
      token: _token.text.trim(),
    );
    await widget.controller.saveSettings(s);
    if (!mounted) return;
    setState(() => _busy = false);
    _toast('已保存并重新连接');
  }

  Future<void> _reset() async {
    setState(() => _busy = true);
    final d = AppSettings.defaults();
    setState(() {
      _source = d.source;
      _baseUrl.text = d.baseUrl;
      _broker.text = d.broker;
      _topic.text = d.topic;
      _token.text = d.token;
    });
    await widget.controller.saveSettings(d);
    if (!mounted) return;
    setState(() => _busy = false);
    _toast('已恢复默认');
  }

  void _toast(String msg) {
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(SnackBar(
        content: Text(msg),
        duration: const Duration(seconds: 4),
        behavior: SnackBarBehavior.floating,
      ));
  }
}
