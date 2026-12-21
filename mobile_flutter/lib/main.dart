import 'package:flutter/material.dart';

import 'screens/home_screen.dart';

/// EdgeDepth mobile companion.
///
/// On-device Depth-Anything-V2-Small (ONNX) relative-depth inference and
/// latency benchmarking, targeting a Snapdragon 695 (6 GB RAM) phone.
/// The model outputs affine-invariant relative inverse depth — the UI
/// must never present it as metric depth.
void main() {
  runApp(const EdgeDepthApp());
}

class EdgeDepthApp extends StatelessWidget {
  const EdgeDepthApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'EdgeDepth',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        useMaterial3: true,
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF0E7C7B),
          brightness: Brightness.light,
        ),
      ),
      darkTheme: ThemeData(
        useMaterial3: true,
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF0E7C7B),
          brightness: Brightness.dark,
        ),
      ),
      home: const HomeScreen(),
    );
  }
}
