import 'package:flutter/material.dart';

import '../main.dart';
import '../theme.dart';

class HistoryPage extends StatelessWidget {
  final AppController controller;
  const HistoryPage({super.key, required this.controller});

  @override
  Widget build(BuildContext context) {
    return ListenableBuilder(
      listenable: controller,
      builder: (context, _) {
        final items = controller.history.reversed.toList();
        return Column(
          children: [
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 12, 8, 4),
              child: Row(
                children: [
                  const Text('最近判定（最多 100 条）',
                      style: TextStyle(fontSize: 16, fontWeight: FontWeight.w800)),
                  const Spacer(),
                  TextButton(
                    onPressed: items.isEmpty ? null : () => _confirmClear(context),
                    child: const Text('清空'),
                  ),
                ],
              ),
            ),
            Expanded(
              child: items.isEmpty
                  ? Center(
                      child: Text('暂无记录（收到第一条状态后自动记录）',
                          style: TextStyle(color: dimColor)))
                  : ListView.separated(
                      padding: const EdgeInsets.all(12),
                      itemCount: items.length,
                      separatorBuilder: (_, _) => const SizedBox(height: 6),
                      itemBuilder: (context, i) {
                        final h = items[i];
                        final s = h.state;
                        final isFall = s.isFall || s.fallState == 'CONFIRMED';
                        return Container(
                          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
                          decoration: BoxDecoration(
                            color: isFall ? const Color(0xFF3B1214) : cardColor,
                            borderRadius: BorderRadius.circular(10),
                            border: Border.all(
                                color: isFall ? const Color(0xFFEF4444) : borderColor),
                          ),
                          child: Row(
                            children: [
                              Icon(isFall ? Icons.warning_amber : Icons.circle,
                                  size: isFall ? 20 : 10,
                                  color: isFall ? const Color(0xFFEF4444) : colorFor(s.finalActivity)),
                              const SizedBox(width: 10),
                              Expanded(
                                child: Column(
                                  crossAxisAlignment: CrossAxisAlignment.start,
                                  children: [
                                    Text(s.finalActivity,
                                        style: TextStyle(
                                          fontSize: 16,
                                          fontWeight: FontWeight.w800,
                                          color: isFall
                                              ? const Color(0xFFFF6B6B)
                                              : colorFor(s.finalActivity),
                                        )),
                                    const SizedBox(height: 2),
                                    Text(
                                      '${_fmt(h.at)} · 置信 ${(s.conf * 100).toStringAsFixed(1)}%'
                                      '${s.fallState != 'NONE' ? ' · ${s.fallState}' : ''}',
                                      style: TextStyle(color: dimColor, fontSize: 12),
                                    ),
                                  ],
                                ),
                              ),
                              if (isFall)
                                const Text('跌倒', style: TextStyle(color: Color(0xFFEF4444), fontWeight: FontWeight.w800)),
                            ],
                          ),
                        );
                      },
                    ),
            ),
          ],
        );
      },
    );
  }

  static String _fmt(DateTime t) {
    String two(int v) => v.toString().padLeft(2, '0');
    return '${t.month}/${t.day} ${two(t.hour)}:${two(t.minute)}:${two(t.second)}';
  }

  Future<void> _confirmClear(BuildContext context) async {
    final ok = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('清空历史？'),
        content: const Text('只清空手机端记录，不影响 Pi 上的见证链。'),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('取消')),
          FilledButton(onPressed: () => Navigator.pop(ctx, true), child: const Text('清空')),
        ],
      ),
    );
    if (ok == true) await controller.clearHistory();
  }
}
