import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'models/state.dart';
import 'pages/history.dart';
import 'pages/home.dart';
import 'pages/settings.dart';
import 'services/api.dart';
import 'services/mqtt.dart';
import 'theme.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final controller = AppController();
  await controller.load();
  runApp(WatchmanApp(controller: controller));
}

class AppSettings {
  String source; // 'rest' | 'mqtt'
  String baseUrl; // http://192.168.1.50:8321
  String broker; // ssl://broker.emqx.io:8883
  String topic; // watchman/<deviceId>/state
  String token; // 私有 broker 认证 / topic 后缀（可选）

  AppSettings({
    this.source = 'rest',
    this.baseUrl = 'http://192.168.1.50:8321',
    this.broker = 'ssl://broker.emqx.io:8883',
    this.topic = 'watchman/demo/state',
    this.token = '',
  });

  static AppSettings defaults() => AppSettings();

  Map<String, dynamic> toJson() => {
        'source': source,
        'baseUrl': baseUrl,
        'broker': broker,
        'topic': topic,
        'token': token,
      };

  factory AppSettings.fromJson(Map<String, dynamic> j) => AppSettings(
        source: (j['source'] ?? 'rest').toString(),
        baseUrl: (j['baseUrl'] ?? 'http://192.168.1.50:8321').toString(),
        broker: (j['broker'] ?? 'ssl://broker.emqx.io:8883').toString(),
        topic: (j['topic'] ?? 'watchman/demo/state').toString(),
        token: (j['token'] ?? '').toString(),
      );
}

class AppController extends ChangeNotifier {
  static const _kSettings = 'settings_v1';
  static const _kHistory = 'history_v1';

  AppSettings settings = AppSettings.defaults();
  WatchState? latest;
  final List<HistoryItem> history = [];
  bool offline = false;
  int failures = 0;
  String? lastError;
  String mqttStatus = '未连接';
  bool alertDismissed = false;

  ApiService? _api;
  MqttService? _mqtt;
  Timer? _timer;
  StreamSubscription<WatchState>? _mqttSub;

  Future<void> load() async {
    final sp = await SharedPreferences.getInstance();
    final raw = sp.getString(_kSettings);
    if (raw != null) {
      try {
        settings = AppSettings.fromJson(jsonDecode(raw) as Map<String, dynamic>);
      } catch (_) {}
    }
    final hist = sp.getString(_kHistory);
    if (hist != null) {
      try {
        final list = (jsonDecode(hist) as List).cast<dynamic>();
        history
          ..clear()
          ..addAll(list.map((e) => HistoryItem.fromJson(e as Map<String, dynamic>)));
      } catch (_) {}
    }
    latest = history.isNotEmpty ? history.last.state : null;
    notifyListeners();
  }

  Future<void> saveSettings(AppSettings s) async {
    settings = s;
    final sp = await SharedPreferences.getInstance();
    await sp.setString(_kSettings, jsonEncode(s.toJson()));
    alertDismissed = false;
    notifyListeners();
    restartSource();
  }

  void dismissAlert() {
    alertDismissed = true;
    notifyListeners();
  }

  void restartSource() {
    _timer?.cancel();
    _mqttSub?.cancel();
    _mqtt?.disconnect();
    _mqtt = null;
    failures = 0;
    offline = false;
    if (settings.source == 'mqtt') {
      _startMqtt();
    } else {
      _startRest();
    }
    notifyListeners();
  }

  void _startRest() {
    _api = ApiService(settings.baseUrl);
    mqttStatus = 'REST 轮询中';
    _poll();
    _timer = Timer.periodic(const Duration(seconds: 1), (_) => _poll());
  }

  Future<void> _poll() async {
    try {
      final s = await _api!.fetchState();
      _onState(s);
    } catch (e) {
      failures++;
      lastError = e.toString();
      if (failures >= 2) offline = true;
      notifyListeners();
    }
  }

  Future<void> _startMqtt() async {
    final svc = MqttService(
      onStatus: (s) {
        mqttStatus = s;
        if (s.contains('已连接')) {
          failures = 0;
          offline = false;
        } else if (s.contains('失败') || s.contains('断开')) {
          failures++;
          if (failures >= 2) offline = true;
        }
        notifyListeners();
      },
    );
    _mqtt = svc;
    _mqttSub = svc.states.listen(_onState);
    try {
      await svc.connect(
        broker: settings.broker,
        topic: settings.topic,
        token: settings.token,
      );
    } catch (e) {
      // 连接失败不崩溃：转离线灰条 + 友好提示，用户可在设置页重试
      failures++;
      offline = true;
      lastError = e.toString();
      mqttStatus = '连接失败：${e.toString()}';
      notifyListeners();
    }
  }

  void _onState(WatchState s) {
    failures = 0;
    offline = false;
    lastError = null;
    if (latest?.ts != s.ts || latest?.finalActivity != s.finalActivity) {
      latest = s;
      _addHistory(s);
    } else {
      latest = s;
    }
    notifyListeners();
  }

  void _addHistory(WatchState s) {
    history.add(HistoryItem(at: DateTime.now(), state: s));
    while (history.length > 100) {
      history.removeAt(0);
    }
    _persistHistory();
  }

  Future<void> _persistHistory() async {
    final sp = await SharedPreferences.getInstance();
    await sp.setString(
        _kHistory, jsonEncode(history.map((e) => e.toJson()).toList()));
  }

  Future<void> clearHistory() async {
    history.clear();
    final sp = await SharedPreferences.getInstance();
    await sp.remove(_kHistory);
    notifyListeners();
  }

  Future<String> testRest() async {
    try {
      final s = await ApiService(settings.baseUrl).fetchState();
      return '连接成功：${s.finalActivity}（置信 ${(s.conf * 100).toStringAsFixed(1)}%）';
    } catch (e) {
      return '连接失败：$e';
    }
  }

  Future<String> testMqtt() async {
    final svc = MqttService(onStatus: (_) {});
    try {
      await svc.connect(
        broker: settings.broker,
        topic: settings.topic,
        token: settings.token,
        timeout: const Duration(seconds: 8),
      );
      await Future.delayed(const Duration(milliseconds: 300));
      svc.disconnect();
      return 'MQTT 连接成功（已收到代理握手，等待消息）';
    } catch (e) {
      svc.disconnect();
      return 'MQTT 连接失败：$e';
    }
  }

  @override
  void dispose() {
    _timer?.cancel();
    _mqttSub?.cancel();
    _mqtt?.disconnect();
    super.dispose();
  }
}

class WatchmanApp extends StatefulWidget {
  final AppController controller;
  const WatchmanApp({super.key, required this.controller});

  @override
  State<WatchmanApp> createState() => _WatchmanAppState();
}

class _WatchmanAppState extends State<WatchmanApp> {
  int _index = 0;

  @override
  void initState() {
    super.initState();
    widget.controller.restartSource();
  }

  @override
  Widget build(BuildContext context) {
    final c = widget.controller;
    final pages = <Widget>[
      HomePage(controller: c),
      HistoryPage(controller: c),
      SettingsPage(controller: c),
    ];
    return ListenableBuilder(
      listenable: c,
      builder: (context, _) => MaterialApp(
        title: '守望',
        debugShowCheckedModeBanner: false,
        theme: buildWatchmanTheme(),
        home: Scaffold(
          body: SafeArea(child: pages[_index]),
          bottomNavigationBar: NavigationBar(
            selectedIndex: _index,
            onDestinationSelected: (i) => setState(() => _index = i),
            destinations: const [
              NavigationDestination(icon: Icon(Icons.home_outlined), selectedIcon: Icon(Icons.home), label: '首页'),
              NavigationDestination(icon: Icon(Icons.history), label: '历史'),
              NavigationDestination(icon: Icon(Icons.settings_outlined), selectedIcon: Icon(Icons.settings), label: '设置'),
            ],
          ),
        ),
      ),
    );
  }
}
