import 'package:flutter/material.dart';

const Color bgColor = Color(0xFF080C12);
const Color cardColor = Color(0xFF111823);
const Color card2Color = Color(0xFF182231);
const Color borderColor = Color(0xFF263343);
const Color fgColor = Color(0xFFEAF1F8);
const Color dimColor = Color(0xFF93A7BB);

const List<String> classes9 = [
  '无人', '行走', '跑步', '转身', '跳跃', '挥手', '蹲下', '跌倒', '坐着'
];

const Map<String, Color> classColors = {
  '无人': Color(0xFF8B98A8),
  '行走': Color(0xFF3B82F6),
  '跑步': Color(0xFF1D4ED8),
  '转身': Color(0xFF06B6D4),
  '跳跃': Color(0xFFA855F7),
  '挥手': Color(0xFFEAB308),
  '蹲下': Color(0xFFF97316),
  '跌倒': Color(0xFFEF4444),
  '坐着': Color(0xFF22C55E),
  '不确定': Color(0xFF9CA3AF),
};

Color colorFor(String? name) => classColors[name] ?? const Color(0xFF9CA3AF);

ThemeData buildWatchmanTheme() {
  final base = ThemeData.dark(useMaterial3: true);
  return base.copyWith(
    scaffoldBackgroundColor: bgColor,
    colorScheme: base.colorScheme.copyWith(
      primary: const Color(0xFF4B9CF5),
      secondary: const Color(0xFF22C55E),
      surface: cardColor,
    ),
    cardColor: cardColor,
    dividerColor: borderColor,
    textTheme: base.textTheme.apply(
      bodyColor: fgColor,
      displayColor: fgColor,
    ),
    navigationBarTheme: NavigationBarThemeData(
      backgroundColor: cardColor,
      indicatorColor: const Color(0xFF1B2B3D),
      labelTextStyle: WidgetStateProperty.all(
          const TextStyle(fontSize: 12, color: dimColor)),
      iconTheme: WidgetStateProperty.all(const IconThemeData(color: dimColor)),
    ),
    inputDecorationTheme: InputDecorationTheme(
      filled: true,
      fillColor: card2Color,
      border: OutlineInputBorder(
        borderRadius: BorderRadius.circular(10),
        borderSide: const BorderSide(color: borderColor),
      ),
      enabledBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(10),
        borderSide: const BorderSide(color: borderColor),
      ),
      labelStyle: const TextStyle(color: dimColor),
      hintStyle: const TextStyle(color: dimColor),
    ),
  );
}
