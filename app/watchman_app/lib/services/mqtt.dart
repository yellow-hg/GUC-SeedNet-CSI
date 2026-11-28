import 'dart:async';
import 'dart:convert';
import 'dart:math';

import 'package:mqtt_client/mqtt_client.dart';
import 'package:mqtt_client/mqtt_server_client.dart';

import '../models/state.dart';

/// MQTT over TLS：Pi 发布 → broker → APP 订阅；跨网络无需端口映射。
/// 默认公共 broker 仅用于演示，生产请换成自建 Mosquitto/EMQX + TLS。
class MqttService {
  final void Function(String status) onStatus;
  final _stateCtrl = StreamController<WatchState>.broadcast();
  MqttServerClient? _client;
  String _topic = '';
  bool _closed = false;

  MqttService({required this.onStatus});

  Stream<WatchState> get states => _stateCtrl.stream;

  static String _clientId() {
    final r = Random();
    return 'watchman_app_${DateTime.now().millisecondsSinceEpoch}_${r.nextInt(9999)}';
  }

  Future<void> connect({
    required String broker,
    required String topic,
    String token = '',
    Duration timeout = const Duration(seconds: 6),
  }) async {
    disconnect();
    _closed = false;
    _topic = topic.trim().isEmpty ? 'watchman/demo/state' : topic.trim();
    final uri = Uri.tryParse(broker.trim());
    if (uri == null || uri.host.isEmpty) {
      onStatus('连接失败：broker 地址格式不对（示例 ssl://broker.emqx.io:8883）');
      throw const FormatException('broker 地址格式不对');
    }
    final bool useTls = uri.scheme == 'ssl' ||
        uri.scheme == 'mqtts' ||
        uri.scheme == 'tls' ||
        uri.port == 8883;
    final int port = uri.hasPort
        ? uri.port
        : (useTls ? 8883 : 1883);
    onStatus('连接中… ${uri.host}:$port${useTls ? " (TLS)" : ""}');

    final client = MqttServerClient.withPort(uri.host, _clientId(), port);
    _client = client;
    client.secure = useTls;
    client.keepAlivePeriod = 30;
    client.autoReconnect = true;
    client.resubscribeOnAutoReconnect = true;
    client.connectTimeoutPeriod = timeout.inMilliseconds;
    client.onConnected = () => onStatus('已连接 ${uri.host}，订阅 $_topic');
    client.onDisconnected = () => onStatus('已断开，自动重连中…');
    client.onAutoReconnect = () => onStatus('正在自动重连…');
    client.onAutoReconnected = () => onStatus('已重连 ${uri.host}');
    // 私有 broker 的认证（公共 broker 留空；mqtt_client 的 connect 参数是位置参数）
    final user = token.trim().isEmpty ? null : 'watchman';
    final pass = token.trim().isEmpty ? null : token.trim();

    try {
      await client.connect(user, pass).timeout(timeout);
    } catch (e) {
      client.disconnect();
      onStatus('连接失败：${_friendly(e)}');
      throw WatchMqttException(_friendly(e));
    }
    if (client.connectionStatus?.state != MqttConnectionState.connected) {
      client.disconnect();
      onStatus('连接失败：${client.connectionStatus?.returnCode ?? "未收到 CONNACK"}');
      throw WatchMqttException('broker 未确认连接：${client.connectionStatus?.returnCode ?? ""}');
    }
    client.subscribe(_topic, MqttQos.atLeastOnce);
    client.updates?.listen((messages) {
      for (final m in messages) {
        try {
          final payload = m.payload;
          if (payload is! MqttPublishMessage) continue;
          // mqtt_client 的 bytesToStringAsString 在中文 UTF-8（字节 >127）时会抛错返回空串；
          // 这里手动按无符号字节解码，避免中文 payload 被丢掉。
          final bytes = payload.payload.message
              .toList()
              .map((b) => b & 0xFF)
              .toList();
          final text = utf8.decode(bytes, allowMalformed: true);
          final state = parseStateJson(text);
          if (!_closed) _stateCtrl.add(state);
        } catch (_) {
          // 单条坏消息不杀连接
        }
      }
    });
    onStatus('已连接 ${uri.host}，订阅 $_topic');
  }

  static String _friendly(Object e) {
    final s = e.toString();
    if (s.contains('SocketException') || s.contains('Failed host lookup')) {
      return '网络不可达/域名解析失败（检查手机网络或 broker 地址）';
    }
    if (s.contains('HandshakeException') || s.contains('CERTIFICATE')) {
      return 'TLS 证书校验失败（公共 broker 一般正常；自建请用有效证书）';
    }
    if (s.contains('TimeoutException') || s.contains('timed out')) {
      return '连接超时（检查 8883 端口是否被网络屏蔽）';
    }
    return s.replaceFirst('Exception: ', '');
  }

  void disconnect() {
    _closed = true;
    try {
      _client?.disconnect();
    } catch (_) {}
    _client = null;
  }

  Future<void> dispose() async {
    disconnect();
    await _stateCtrl.close();
  }
}

class WatchMqttException implements Exception {
  final String message;
  WatchMqttException(this.message);
  @override
  String toString() => message;
}
