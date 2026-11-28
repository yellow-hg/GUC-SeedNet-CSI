// MQTT 连通性验证（开发机运行，不打包进 APP）：
//   dart run tool/mqtt_probe.dart
// 连接 ssl://broker.emqx.io:8883，订阅随机 topic，发布一条 /api/state 同构 JSON，
// 收到后按 App 的 parseStateJson 解析，证明「MQTT over TLS + 9 类 JSON」链路可用。
import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:mqtt_client/mqtt_client.dart';
import 'package:mqtt_client/mqtt_server_client.dart';
import 'package:watchman_app/models/state.dart';

Future<void> main() async {
  final stamp = DateTime.now().millisecondsSinceEpoch;
  final topic = 'watchman/probe/$stamp';
  final cid = 'wm_probe_${stamp % 100000}';
  final client = MqttServerClient.withPort('broker.emqx.io', cid, 8883);
  client.secure = true;
  client.keepAlivePeriod = 30;
  client.autoReconnect = false;
  client.connectTimeoutPeriod = 10000;

  final got = Completer<String>();
  client.onConnected = () => print('[probe] TCP/TLS 已连接 broker.emqx.io:8883');
  client.onDisconnected = () => print('[probe] 已断开');

  final payload = jsonEncode({
    'ts': '2026-11-19T22:30:00',
    'presence': true,
    'final_activity': '行走',
    'conf': 0.8123,
    'abstain': false,
    'agreement': 0.667,
    'votes': [
      {'model': 'A_super9', 'class': '行走', 'conf': 0.81},
      {'model': 'B_p03', 'class': '行走', 'conf': 0.66},
      {'model': 'C_unified', 'class': '转身', 'conf': 0.42},
    ],
    'probs9': {
      '无人': 0.02, '行走': 0.81, '跑步': 0.03, '转身': 0.06,
      '跳跃': 0.01, '挥手': 0.02, '蹲下': 0.01, '跌倒': 0.02, '坐着': 0.02,
    },
    'fall_state': 'NONE',
    'ratio': 0.78,
    'amp_mean': 7.1,
    'drift': 0.03,
    'route': 'ensemble3',
  });

  try {
    await client.connect().timeout(const Duration(seconds: 12));
    if (client.connectionStatus?.state != MqttConnectionState.connected) {
      throw StateError('CONNACK 未确认：${client.connectionStatus}');
    }
    // 先等 SUBACK，确保订阅真正生效后再发布（否则可能收不到自己刚发的消息）
    final subAck = Completer<void>();
    client.onSubscribed = (t) {
      if (t == topic && !subAck.isCompleted) subAck.complete();
    };
    client.subscribe(topic, MqttQos.atLeastOnce);
    await subAck.future.timeout(const Duration(seconds: 8));
    print('[probe] SUBACK 已收到');
    client.updates!.listen((messages) {
      for (final m in messages) {
        final p = m.payload;
        print('[probe] recv topic=${m.topic} payloadType=${p.runtimeType}');
        if (p is MqttPublishMessage) {
          final raw = p.payload.message;
          print('[probe]   rawBytes=${raw.length} head=${raw.take(24).toList()} qos=${p.header?.qos}');
          final text = utf8.decode(
              raw.toList().map((b) => b & 0xFF).toList(),
              allowMalformed: true);
          print('[probe]   payload len=${text.length} head=${text.length > 60 ? text.substring(0, 60) : text}');
          if (text.isNotEmpty && !got.isCompleted) got.complete(text);
        }
      }
    });
    await Future.delayed(const Duration(milliseconds: 300));
    final b = MqttClientPayloadBuilder()..addUTF8String(payload);
    print('[probe] builder length=${b.length}');
    for (var i = 0; i < 3; i++) {
      final rc = client.publishMessage(topic, MqttQos.atLeastOnce, b.payload!);
      print('[probe] publish $i rc=$rc topic=$topic');
      await Future.delayed(const Duration(seconds: 2));
      if (got.isCompleted) break;
    }
    final text = await got.future.timeout(const Duration(seconds: 10));
    final state = parseStateJson(text);
    print('[probe] 收到并解析成功：activity=${state.finalActivity} '
        'conf=${(state.conf * 100).toStringAsFixed(1)}% '
        'probs9=${state.probs9.length} votes=${state.votes.length} '
        'fall=${state.fallState} route=${state.route}');
    print('[probe] PASS：MQTT over TLS + 9 类 JSON 解析链路可用');
  } catch (e) {
    print('[probe] FAIL：$e');
    exitCode = 1;
  } finally {
    try {
      client.disconnect();
    } catch (_) {}
  }
}
