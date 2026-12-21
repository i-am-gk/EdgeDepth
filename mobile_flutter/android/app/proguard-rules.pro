# Required by flutter_onnxruntime for Android release builds
# (per the plugin README): keep ONNX Runtime Java classes unobfuscated.
-keep class ai.onnxruntime.** { *; }
