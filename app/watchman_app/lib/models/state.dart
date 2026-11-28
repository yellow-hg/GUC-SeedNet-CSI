import 'dart:convert';

class VoteItem {
  final String model;
  final String cls;
  final double conf;
  const VoteItem({required this.model, required this.cls, required this.conf});

  factory VoteItem.fromJson(Map<String, dynamic> j) => VoteItem(
        model: (j['model'] ?? '').toString(),
        cls: (j['class'] ?? '—').toString(),
        conf: _toDouble(j['conf']),
      );
}

double _toDouble(dynamic v) {
  if (v == null) return 0;
  if (v is num) return v.toDouble();
  return double.tryParse(v.toString()) ?? 0;
}


class WatchState {
  final String ts;
  final bool? presence;
  final String finalActivity;
  final double conf;
  final bool abstain;
  final double agreement;
  final Map<String, double> probs9;
  final List<VoteItem> votes;
  final String fallState; // NONE / WATCH / CONFIRMED
  final double ratio;
  final double ampMean;
  final double? drift;
  final String? route;
  final String? backend;
  final bool? ensemble;

  const WatchState({
    required this.ts,
    required this.presence,
    required this.finalActivity,
    required this.conf,
    required this.abstain,
    required this.agreement,
    required this.probs9,
    required this.votes,
    required this.fallState,
    required this.ratio,
    required this.ampMean,
    required this.drift,
    required this.route,
    required this.backend,
    required this.ensemble,
  });

  factory WatchState.fromJson(Map<String, dynamic> j) {
    Map<String, double> probs = {};
    final src = j['probs9'] ?? j['probs'];
    if (src is Map) {
      for (final e in src.entries) {
        probs[e.key.toString()] = _toDouble(e.value);
      }
    }
    final votesRaw = j['votes'];
    final votes = <VoteItem>[];
    if (votesRaw is List) {
      for (final v in votesRaw) {
        if (v is Map<String, dynamic>) votes.add(VoteItem.fromJson(v));
      }
    }
    // 兼容 REST 白名单返回 agreement 为 bool 的情况
    double agreement = 0;
    final ag = j['agreement'];
    if (ag is num) {
      agreement = ag.toDouble();
    } else if (ag is bool) {
      agreement = ag ? 1 : 0;
    }
    return WatchState(
      ts: (j['ts'] ?? '').toString(),
      presence: j['presence'] is bool ? j['presence'] as bool : null,
      finalActivity: (j['final_activity'] ?? j['activity'] ?? '—').toString(),
      conf: _toDouble(j['conf']),
      abstain: j['abstain'] == true,
      agreement: agreement,
      probs9: probs,
      votes: votes,
      fallState: (j['fall_state'] ?? 'NONE').toString().toUpperCase(),
      ratio: _toDouble(j['ratio']),
      ampMean: _toDouble(j['amp_mean']),
      drift: j['drift'] == null ? null : _toDouble(j['drift']),
      route: j['route']?.toString(),
      backend: j['backend']?.toString(),
      ensemble: j['ensemble'] is bool ? j['ensemble'] as bool : null,
    );
  }

  Map<String, dynamic> toJson1() => {
        'ts': ts,
        'presence': presence,
        'final_activity': finalActivity,
        'conf': conf,
        'abstain': abstain,
        'agreement': agreement,
        'probs9': probs9,
        'fall_state': fallState,
        'ratio': ratio,
        'amp_mean': ampMean,
        'drift': drift,
        'route': route,
        'backend': backend,
        'ensemble': ensemble,
      };

  String get presenceText =>
      presence == true ? '有人' : (presence == false ? '无人' : '未知');

  bool get isFall => finalActivity == '跌倒' || fallState == 'CONFIRMED';
}

class HistoryItem {
  final DateTime at;
  final WatchState state;
  const HistoryItem({required this.at, required this.state});

  factory HistoryItem.fromJson(Map<String, dynamic> j) => HistoryItem(
        at: DateTime.tryParse((j['at'] ?? '').toString()) ?? DateTime.now(),
        state: WatchState.fromJson(
            (j['state'] as Map?)?.cast<String, dynamic>() ?? <String, dynamic>{}),
      );

  Map<String, dynamic> toJson() => {
        'at': at.toIso8601String(),
        'state': state.toJson1(),
      };
}

/// 把 /api/state 的 JSON 文本解析成 WatchState（MQTT 与 REST 共用）。
WatchState parseStateJson(String payload) {
  final map = jsonDecode(payload);
  if (map is Map<String, dynamic>) return WatchState.fromJson(map);
  if (map is Map) return WatchState.fromJson(map.cast<String, dynamic>());
  throw const FormatException('payload 不是 JSON 对象');
}
