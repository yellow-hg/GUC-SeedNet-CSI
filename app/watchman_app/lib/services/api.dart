import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:http/http.dart' as http;

import '../models/state.dart';

class ApiException implements Exception {
  final String message;
  ApiException(this.message);
  @override
  String toString() => message;
}

/// 局域网 REST：GET `<base>/api/state`，1 秒轮询（调试/同网用）。
class ApiService {
  final String baseUrl;
  ApiService(String base) : baseUrl = _normalize(base);

  static String _normalize(String base) {
    var b = base.trim();
    if (b.isEmpty) b = 'http://127.0.0.1:8321';
    if (!b.startsWith('http://') && !b.startsWith('https://')) {
      b = 'http://$b';
    }
    while (b.endsWith('/')) {
      b = b.substring(0, b.length - 1);
    }
    return b;
  }

  Uri get stateUri => Uri.parse('$baseUrl/api/state');

  Future<WatchState> fetchState() async {
    http.Response resp;
    try {
      resp = await http
          .get(stateUri, headers: {'Cache-Control': 'no-cache'})
          .timeout(const Duration(seconds: 3));
    } on TimeoutException {
      throw ApiException('请求超时（3 秒）：检查手机与 Pi 是否同一 Wi-Fi，地址是否正确');
    } on SocketException catch (e) {
      throw ApiException('网络不可达：${e.message}（检查 IP/端口 8321 与防火墙）');
    } on http.ClientException catch (e) {
      throw ApiException('连接失败：${e.message}（检查服务器地址）');
    } catch (e) {
      throw ApiException('连接失败：$e');
    }
    if (resp.statusCode != 200) {
      throw ApiException('服务器返回 ${resp.statusCode}（确认 Pi 上 watchman-api 已启动）');
    }
    try {
      final decoded = jsonDecode(utf8.decode(resp.bodyBytes));
      if (decoded is Map<String, dynamic>) return WatchState.fromJson(decoded);
      if (decoded is Map) return WatchState.fromJson(decoded.cast<String, dynamic>());
      throw const FormatException('返回不是 JSON 对象');
    } on FormatException {
      throw ApiException('返回格式不对：不是有效的 /api/state JSON');
    }
  }

  Future<String> ping() async {
    try {
      final s = await fetchState();
      return '连接成功：${s.finalActivity}（置信 ${(s.conf * 100).toStringAsFixed(1)}%）';
    } catch (e) {
      return '连接失败：$e';
    }
  }
}
