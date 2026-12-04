import 'dart:convert';
import 'dart:ffi';
import 'dart:isolate';

import 'package:ffi/ffi.dart';
import 'package:fllama_cpp/fllama_universal.dart';
import 'package:fllama_cpp/fllama_io.dart';
import 'package:fllama_cpp/io/fllama_io_helpers.dart';

/// What the chat template of the model at [modelPath] supports, as
/// llama-server reports it in `chat_template_caps` of GET /props. null if the
/// model or the template cannot be read.
///
/// [jinjaTemplate] replaces the model's template, as
/// [OpenAiRequest.jinjaTemplate] does. Use the same value as the requests.
///
/// It loads only the vocabulary, not the weights, and keeps it for 30 s, as
/// `fllamaTokenize` does. It runs on a helper isolate.
Future<FllamaChatTemplateCaps?> fllamaChatTemplateCaps(
  String modelPath, {
  String? jinjaTemplate,
}) {
  return Isolate.run(() {
    final path = stringToPointerChar(modelPath);
    final template = jinjaTemplate == null
        ? nullptr
        : stringToPointerChar(jinjaTemplate);
    Pointer<Char> result = nullptr;
    try {
      result = fllamaBindings.fllama_chat_template_caps(path, template);
      if (result == nullptr) return null;
      final json = jsonDecode(result.cast<Utf8>().toDartString());
      if (json is! Map<String, Object?>) return null;
      return FllamaChatTemplateCaps.fromJson(json);
    } on FormatException {
      return null;
    } finally {
      // Allocated by fllama with the Dart VM's allocator (dart_alloc.h).
      if (result != nullptr) malloc.free(result);
      calloc.free(path);
      if (template != nullptr) calloc.free(template);
    }
  });
}
