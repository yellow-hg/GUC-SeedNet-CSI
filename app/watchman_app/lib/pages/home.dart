import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../main.dart';
import '../models/state.dart';
import '../theme.dart';

class HomePage extends StatefulWidget {
  final AppController controller;
  const HomePage({super.key, required this.controller});

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  Timer? _alertTimer;
  String _lastFall = 'NONE';

  @override
  void initState() {
    super.initState();
    widget.controller.addListener(_onController);
    _onController();
  }

  @override
  void dispose() {
    widget.controller.removeListener(_onController);
    _alertTimer?.cancel();
    super.dispose();
  }

  void _onController() {
    final s = widget.controller.latest;
    final fall = s?.fallState ?? 'NONE';
    if (fall == 'CONFIRMED' && _lastFall != 'CONFIRMED') {
      _startAlert();
    } else if (fall != 'CONFIRMED' && _alertTimer != null) {
      _stopAlert();
    }
    _lastFall = fall;
  }

  void _startAlert() {
    _alertTimer?.cancel();
    HapticFeedback.heavyImpact();
    SystemSound.play(SystemSoundType.alert);
    _alertTimer = Timer.periodic(const Duration(seconds: 2), (_) {
      HapticFeedback.heavyImpact();
      SystemSound.play(SystemSoundType.alert);
    });
  }

  void _stopAlert() {
    _alertTimer?.cancel();
    _alertTimer = null;
  }

  @override
  Widget build(BuildContext context) {
    final c = widget.controller;
    return ListenableBuilder(
      listenable: c,
      builder: (context, _) {
        final s = c.latest;
        if (s != null &&
            s.fallState == 'CONFIRMED' &&
            !c.alertDismissed) {
          return _FullScreenFall(
            state: s,
            onDismiss: () {
              _stopAlert();
              c.dismissAlert();
            },
          );
        }
        return Column(
          children: [
            if (c.offline) _offlineBar(c),
            Expanded(
              child: LayoutBuilder(
                builder: (context, constraints) {
                  final wide = constraints.maxWidth > 720;
                  final status = _StatusBlock(
                      state: s, offline: c.offline, source: c.mqttStatus);
                  final probs = _ProbsPanel(state: s);
                  if (wide) {
                    return Row(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Expanded(flex: 5, child: SingleChildScrollView(child: status)),
                        Expanded(flex: 4, child: SingleChildScrollView(child: probs)),
                      ],
                    );
                  }
                  return ListView(
                    padding: const EdgeInsets.all(14),
                    children: [status, const SizedBox(height: 12), probs],
                  );
                },
              ),
            ),
          ],
        );
      },
    );
  }

  Widget _offlineBar(AppController c) => Container(
        width: double.infinity,
        color: const Color(0xFF3A3F46),
        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
        child: Row(
          children: [
            const Icon(Icons.cloud_off, size: 16, color: Colors.white70),
            const SizedBox(width: 8),
            Expanded(
              child: Text(
                '设备离线 · 保留最后画面${c.lastError != null ? "（${c.lastError}）" : ""}',
                maxLines: 2,
                overflow: TextOverflow.ellipsis,
                style: const TextStyle(color: Colors.white70, fontSize: 12.5),
              ),
            ),
          ],
        ),
      );
}

class _StatusBlock extends StatelessWidget {
  final WatchState? state;
  final bool offline;
  final String source;
  const _StatusBlock({required this.state, required this.offline, required this.source});

  @override
  Widget build(BuildContext context) {
    final s = state;
    final act = s?.finalActivity ?? '等待数据';
    final color = s == null ? dimColor : colorFor(act);
    final conf = s?.conf ?? 0;
    return Container(
      padding: const EdgeInsets.fromLTRB(18, 22, 18, 18),
      decoration: BoxDecoration(
        color: cardColor,
        borderRadius: BorderRadius.circular(18),
        border: Border.all(
          color: s?.isFall == true ? const Color(0xFFEF4444) : borderColor,
          width: 2,
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Text('当前状态',
                  style: TextStyle(color: dimColor, fontSize: 13)),
              const Spacer(),
              if (s?.abstain == true)
                _chip('拒识', const Color(0xFF9CA3AF)),
              if (s?.ensemble == true) ...[
                const SizedBox(width: 6),
                _chip('三模型', const Color(0xFF4B9CF5)),
              ],
            ],
          ),
          const SizedBox(height: 10),
          FittedBox(
            fit: BoxFit.scaleDown,
            alignment: Alignment.centerLeft,
            child: Text(
              act,
              style: TextStyle(fontSize: 64, fontWeight: FontWeight.w900, color: color),
            ),
          ),
          const SizedBox(height: 10),
          Wrap(
            spacing: 8,
            runSpacing: 8,
            children: [
              _chip(s?.presenceText ?? '未知', s?.presence == true
                  ? const Color(0xFF22C55E)
                  : const Color(0xFF8B98A8)),
              _chip('置信 ${(conf * 100).toStringAsFixed(1)}%',
                  const Color(0xFF4B9CF5)),
              _chip('更新 ${_shortTime(s?.ts)}', const Color(0xFF93A7BB)),
              if (s?.route != null) _chip(s!.route!, const Color(0xFFA855F7)),
            ],
          ),
          const SizedBox(height: 12),
          ClipRRect(
            borderRadius: BorderRadius.circular(6),
            child: LinearProgressIndicator(
              value: conf.clamp(0, 1),
              minHeight: 8,
              backgroundColor: card2Color,
              valueColor: AlwaysStoppedAnimation<Color>(color),
            ),
          ),
          const SizedBox(height: 12),
          Row(
            children: [
              Icon(offline ? Icons.cloud_off : Icons.sensors,
                  size: 14, color: dimColor),
              const SizedBox(width: 6),
              Expanded(
                child: Text(
                  offline ? '离线（$source）' : '在线 · $source',
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(color: dimColor, fontSize: 12),
                ),
              ),
            ],
          ),
          const SizedBox(height: 6),
          _FallBar(state: s),
        ],
      ),
    );
  }

  static String _shortTime(String? ts) {
    if (ts == null || ts.isEmpty) return '—';
    return ts.replaceFirst('T', ' ').split('.').first;
  }

  Widget _chip(String text, Color color) => Container(
        padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 4),
        decoration: BoxDecoration(
          color: color.withValues(alpha: 0.14),
          borderRadius: BorderRadius.circular(8),
          border: Border.all(color: color.withValues(alpha: 0.45)),
        ),
        child: Text(text, style: TextStyle(color: color, fontSize: 12, fontWeight: FontWeight.w700)),
      );
}

class _FallBar extends StatelessWidget {
  final WatchState? state;
  const _FallBar({required this.state});

  @override
  Widget build(BuildContext context) {
    final fs = state?.fallState ?? 'NONE';
    final items = [
      ('NONE', '无人跌倒', const Color(0xFF33404F)),
      ('WATCH', '观察中 WATCH', const Color(0xFFEAB308)),
      ('CONFIRMED', '确认跌倒 CONFIRMED', const Color(0xFFEF4444)),
    ];
    return Row(
      children: [
        for (final it in items) ...[
          Expanded(
            child: Container(
              padding: const EdgeInsets.symmetric(vertical: 7, horizontal: 4),
              decoration: BoxDecoration(
                color: fs == it.$1 ? it.$3 : card2Color,
                borderRadius: BorderRadius.circular(9),
                border: Border.all(
                    color: fs == it.$1 ? it.$3 : borderColor),
              ),
              child: Text(
                it.$2,
                textAlign: TextAlign.center,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  fontSize: 11.5,
                  fontWeight: FontWeight.w800,
                  color: fs == it.$1
                      ? (it.$1 == 'WATCH' ? Colors.black : Colors.white)
                      : dimColor,
                ),
              ),
            ),
          ),
          if (it != items.last) const SizedBox(width: 6),
        ],
      ],
    );
  }
}

class _ProbsPanel extends StatelessWidget {
  final WatchState? state;
  const _ProbsPanel({required this.state});

  @override
  Widget build(BuildContext context) {
    final probs = state?.probs9 ?? {};
    final entries = probs.entries.toList()
      ..sort((a, b) => b.value.compareTo(a.value));
    return Container(
      padding: const EdgeInsets.all(6),
      decoration: BoxDecoration(
        color: cardColor,
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: borderColor),
      ),
      child: Theme(
        data: Theme.of(context).copyWith(dividerColor: Colors.transparent),
        child: ExpansionTile(
          initiallyExpanded: false,
          title: Text('9 类概率分布',
              style: TextStyle(color: dimColor, fontSize: 14, fontWeight: FontWeight.w700)),
          subtitle: entries.isEmpty
              ? null
              : Text(
                  '最高 ${entries.first.key} ${(entries.first.value * 100).toStringAsFixed(1)}%',
                  style: TextStyle(color: dimColor, fontSize: 12)),
          childrenPadding: const EdgeInsets.fromLTRB(10, 0, 10, 12),
          children: entries.isEmpty
              ? [
                  Padding(
                    padding: const EdgeInsets.all(12),
                    child: Text('等待数据 / 当前后端未返回 probs9',
                        style: TextStyle(color: dimColor, fontSize: 13)),
                  )
                ]
              : entries.map((e) {
                  final maxV = entries.first.value <= 0 ? 1.0 : entries.first.value;
                  return Padding(
                    padding: const EdgeInsets.symmetric(vertical: 4),
                    child: Row(
                      children: [
                        SizedBox(
                          width: 44,
                          child: Text(e.key,
                              style: TextStyle(
                                  color: colorFor(e.key),
                                  fontWeight: FontWeight.w800,
                                  fontSize: 13)),
                        ),
                        Expanded(
                          child: ClipRRect(
                            borderRadius: BorderRadius.circular(5),
                            child: LinearProgressIndicator(
                              value: (e.value / maxV).clamp(0, 1),
                              minHeight: 10,
                              backgroundColor: card2Color,
                              valueColor: AlwaysStoppedAnimation<Color>(
                                  colorFor(e.key)),
                            ),
                          ),
                        ),
                        SizedBox(
                          width: 58,
                          child: Text('${(e.value * 100).toStringAsFixed(1)}%',
                              textAlign: TextAlign.right,
                              style: const TextStyle(
                                  fontSize: 12.5, fontWeight: FontWeight.w700)),
                        ),
                      ],
                    ),
                  );
                }).toList(),
        ),
      ),
    );
  }
}

class _FullScreenFall extends StatelessWidget {
  final WatchState state;
  final VoidCallback onDismiss;
  const _FullScreenFall({required this.state, required this.onDismiss});

  @override
  Widget build(BuildContext context) {
    return Container(
      color: const Color(0xFFB91C1C),
      child: Center(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(24),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              const Icon(Icons.warning_amber_rounded, color: Colors.white, size: 88),
              const SizedBox(height: 14),
              const Text('检测到跌倒',
                  style: TextStyle(color: Colors.white, fontSize: 34, fontWeight: FontWeight.w900)),
              const SizedBox(height: 8),
              Text('请立即查看房间内人员安全',
                  style: TextStyle(color: Colors.white.withValues(alpha: 0.9), fontSize: 16)),
              const SizedBox(height: 18),
              Text('置信 ${(state.conf * 100).toStringAsFixed(1)}% · ${state.presenceText} · ${state.ts}',
                  style: TextStyle(color: Colors.white.withValues(alpha: 0.85), fontSize: 13)),
              const SizedBox(height: 26),
              SizedBox(
                width: 220,
                height: 52,
                child: FilledButton(
                  style: FilledButton.styleFrom(
                    backgroundColor: Colors.white,
                    foregroundColor: const Color(0xFFB91C1C),
                  ),
                  onPressed: onDismiss,
                  child: const Text('我知道了', style: TextStyle(fontSize: 18, fontWeight: FontWeight.w800)),
                ),
              ),
              const SizedBox(height: 12),
              Text('关闭本次全屏提醒后，仍会继续监测',
                  style: TextStyle(color: Colors.white.withValues(alpha: 0.75), fontSize: 12)),
            ],
          ),
        ),
      ),
    );
  }
}
