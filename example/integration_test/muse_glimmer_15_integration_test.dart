// ignore_for_file: avoid_print

import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:fllama_cpp/fllama_cpp.dart' as fllama;
import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:path_provider/path_provider.dart';

import 'test/initialize.dart';

/// Opt-in test of Muse Glimmer 1.5 30B through fllama: text, an image, and
/// the DFlash2 drafter. Set the three paths to run it:
///
/// ```sh
/// MUSE_GLIMMER_15_MODEL_PATH=.../Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
/// MUSE_GLIMMER_15_MMPROJ_PATH=.../mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \
/// MUSE_GLIMMER_15_DRAFT_PATH=.../dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
/// flutter test -d macos integration_test/muse_glimmer_15_integration_test.dart
/// ```
///
/// The files are from huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF.
/// The vision projector needs llama.cpp b13489 or later (PR 35153).
void main() {
  if (kIsWeb) {
    print('Skipping Muse Glimmer 1.5 integration test on web');
    return;
  }
  const skipPlatforms = {
    TargetPlatform.android,
    TargetPlatform.iOS,
    TargetPlatform.windows,
  };
  if (skipPlatforms.contains(defaultTargetPlatform)) {
    print(
      'Skipping Muse Glimmer 1.5 integration test on '
      '$defaultTargetPlatform',
    );
    return;
  }

  group('Muse Glimmer 1.5 integration', () {
    File? model;
    File? mmproj;
    File? draft;

    setUpAll(() async {
      prepareAllowNetworkRequests();
      prepareTestBindings();
      await preparePathProviderAsync();
      final env = Platform.environment;
      final paths = [
        env['MUSE_GLIMMER_15_MODEL_PATH'],
        env['MUSE_GLIMMER_15_MMPROJ_PATH'],
        env['MUSE_GLIMMER_15_DRAFT_PATH'],
      ];
      if (paths.any((p) => p == null || !File(p).existsSync())) {
        print(
          '[muse glimmer 1.5 test] skipping: set '
          'MUSE_GLIMMER_15_MODEL_PATH, MUSE_GLIMMER_15_MMPROJ_PATH and '
          'MUSE_GLIMMER_15_DRAFT_PATH to existing files.',
        );
        return;
      }
      model = await _stageForSandbox(File(paths[0]!));
      mmproj = await _stageForSandbox(File(paths[1]!));
      draft = await _stageForSandbox(File(paths[2]!));
    });

    test('answers a text prompt at low effort', () async {
      if (model == null) return;
      final run = await _chat(
        modelPath: model!.path,
        prompt: 'What is the capital of France? Answer with one word.',
        maxTokens: 1500,
      );
      print('[muse glimmer 1.5 test] text: ${run.summary}');
      expect(run.error, isNull);
      expect(run.content.toLowerCase(), contains('paris'));
      expect(
        run.reasoning,
        isNotEmpty,
        reason: 'Glimmer always reasons; low is its smallest effort.',
      );
    }, timeout: const Timeout(Duration(minutes: 10)));

    test('describes an image with the 1.5 projector', () async {
      if (model == null) return;
      final run = await _chat(
        modelPath: model!.path,
        mmprojPath: mmproj!.path,
        prompt: '<img src="data:image/png;base64,$_redBlueGreenPngBase64">\n\n'
            'The image has a left half, a right half and a square in the '
            'middle. Name the color of each, in this format: '
            'left=COLOR right=COLOR square=COLOR',
        maxTokens: 1500,
      );
      print('[muse glimmer 1.5 test] image: ${run.summary}');
      expect(run.error, isNull);
      final answer = run.content.toLowerCase();
      expect(answer, contains('left=red'));
      expect(answer, contains('right=blue'));
      expect(answer, contains('square=green'));
    }, timeout: const Timeout(Duration(minutes: 10)));

    test('drafts with DFlash2 at n_max 6', () async {
      if (model == null) return;
      const prompt = 'Write a Python function that returns the n-th '
          'Fibonacci number iteratively. Code only.';
      final baseline = await _chat(
        modelPath: model!.path,
        prompt: prompt,
        maxTokens: 400,
      );
      final drafted = await _chat(
        modelPath: model!.path,
        draftModelPath: draft!.path,
        draftNMax: 6,
        draftPMin: 0,
        prompt: prompt,
        maxTokens: 400,
      );
      print('[muse glimmer 1.5 test] baseline: ${baseline.summary}');
      print('[muse glimmer 1.5 test] dflash:   ${drafted.summary}');
      for (final line in drafted.logs.where(
        (l) => l.toLowerCase().contains('draft') || l.contains('MTP'),
      )) {
        print('[muse glimmer 1.5 test] log: $line');
      }
      expect(baseline.error, isNull);
      expect(drafted.error, isNull);
      expect(baseline.draftN, 0);
      expect(drafted.draftN, greaterThan(0));
      expect(drafted.draftAccepted, greaterThan(0));
      expect(
        drafted.logs.any((l) => l.contains('head=DFlash2, n_max=6,')),
        isTrue,
        reason: 'The drafter has selector_hidden.weight, so llama.cpp '
            'must pick the DFlash2 head.',
      );
    }, timeout: const Timeout(Duration(minutes: 20)));
  });
}

Future<_Run> _chat({
  required String modelPath,
  required String prompt,
  required int maxTokens,
  String? mmprojPath,
  String? draftModelPath,
  int? draftNMax,
  double? draftPMin,
}) async {
  final logs = <String>[];
  final chunks = <Map<String, dynamic>>[];
  final done = Completer<fllama.FllamaError?>();
  await fllama.fllamaChat(
    fllama.OpenAiRequest(
      modelPath: modelPath,
      mmprojPath: mmprojPath,
      draftModelPath: draftModelPath,
      draftNMax: draftNMax,
      draftPMin: draftPMin,
      messages: [fllama.Message(fllama.Role.user, prompt)],
      contextSize: 16384,
      maxTokens: maxTokens,
      numGpuLayers: 99,
      // Meta's recommended sampling (model card).
      temperature: 1.0,
      topP: 0.95,
      topK: 64,
      seed: 42,
      reasoningEffort: 'low',
      logger: logs.add,
    ),
    (result, json, isDone, error) {
      if (json.isNotEmpty) {
        final decoded = jsonDecode(json);
        for (final chunk in decoded is List ? decoded : [decoded]) {
          if (chunk is Map<String, dynamic>) chunks.add(chunk);
        }
      }
      if (isDone && !done.isCompleted) done.complete(error);
    },
  );
  final error = await done.future.timeout(const Duration(minutes: 15));
  await Future<void>.delayed(Duration.zero);
  return _Run(chunks, logs, error);
}

class _Run {
  final List<Map<String, dynamic>> chunks;
  final List<String> logs;
  final fllama.FllamaError? error;

  _Run(this.chunks, this.logs, this.error);

  String _delta(String key) {
    final out = StringBuffer();
    for (final chunk in chunks) {
      final choices = chunk['choices'];
      if (choices is! List) continue;
      for (final choice in choices) {
        final delta = choice is Map ? choice['delta'] : null;
        if (delta is Map && delta[key] is String) out.write(delta[key]);
      }
    }
    return out.toString();
  }

  String get content => _delta('content');
  String get reasoning => _delta('reasoning_content');

  Map<String, dynamic> get _timings {
    for (final chunk in chunks.reversed) {
      final timings = chunk['timings'];
      if (timings is Map<String, dynamic>) return timings;
    }
    return const {};
  }

  int get draftN => (_timings['draft_n'] as num?)?.toInt() ?? 0;
  int get draftAccepted => (_timings['draft_n_accepted'] as num?)?.toInt() ?? 0;
  double get tokensPerSecond =>
      (_timings['predicted_per_second'] as num?)?.toDouble() ?? 0;

  String get summary => '${tokensPerSecond.toStringAsFixed(1)} t/s, '
      'draft $draftAccepted/$draftN, error=${error?.type}, '
      'reasoning ${reasoning.length} chars, content: '
      '${content.replaceAll('\n', r'\n')}';
}

Future<File> _stageForSandbox(File source) async {
  final documents = await getApplicationDocumentsDirectory();
  final dir = Directory('${documents.path}/fllama_muse_glimmer_15_test_models');
  await dir.create(recursive: true);
  final staged = File('${dir.path}/${source.uri.pathSegments.last}');
  if (await staged.exists() && await staged.length() == await source.length()) {
    return staged;
  }
  if (await staged.exists()) await staged.delete();
  // A hard link avoids a copy of 19 GB of model files.
  final ln = await Process.run('ln', [source.absolute.path, staged.path]);
  if (ln.exitCode == 0 && await staged.exists()) return staged;
  return source.copy(staged.path);
}

/// 448x336: red left half, blue right half, green square in the middle.
const _redBlueGreenPngBase64 =
    'iVBORw0KGgoAAAANSUhEUgAAAcAAAAFQCAIAAACnITlnAAAFy0lEQVR42u3UMQ0A'
    'IBAEQURQf40IFKOEGkXI4EImGQu77VRBrJobYjWJYqBgoBgoGCgYKAYKBoqBgoGC'
    'gWKgYKAYKBgoGCgGCgaKgYKBgoFioGCgGCgYKBgoBgoGioGCgYKBYqBgoGCgGCgY'
    'KAYKBgoGioGCgWKgYKBgoBgoGCgGCgYKBoqBgoFioGCgYKAYKBgoBgoGCgaKgYKB'
    'gkQxUDBQDBQMFAwUAwUDxUDBQMFAMVAwUAwUDBQMFAMFA8VAwUDBQDFQMFAMFAwU'
    'DBQDBQPFQMFAwUAxUDBQMFAMFAwUAwUDBQPFQMFAMVAwUDBQDBQMFAMFAwUDxUDB'
    'QDFQMFAwUAwUDBQDBQMFA8VAwUDBQDFQMFAMFAwUDBQDBQPFQMFAwUAxUDBQDBQM'
    'FAwUAwUDxUDBQMFAMVAwUAwUDBQMFAMFA8VAwUDBQDFQMFAwUAwUDBQDBQMFA8VA'
    'wUAxUDBQMFAMFAwUAwUDBQPFQMFAMVAwUDBQDBQMFAMFAwUDxUDBQMFAMVAwUAwU'
    'DBQMFAMFA8VAwUDBQDFQMFAMFAwUDBQDBQPFQMFAwUAxUDBQDJQP9TV4yGIMFAPF'
    'QDFQA8VAMVAM1EAxUAzUQDFQDBQDNVAMFAPFQDFQA8VAMVADxUAxUAPFQDFQDNRA'
    'XcZAMVAMFAM1UAwUAzVQDBQDNVAMFAPFQDFQA8VAMVAM1EAxUAzUQDFQDBQDNVAM'
    'FAPFQA0UA8VAMVADxUAxUAPFQDFQDNRAMVAMFAPFQA0UA8VADRQDxUANFAPFQDFQ'
    'DNRAMVAMFAM1UAwUAzVQDBQDxUANFAPFQDFQA8VAMVAM1EAxUAzUQDFQDBQDNVAM'
    'FAPFQDFQA8VAMVADxUAxUAPFQDFQDBQDNVAMFAPFQA0UA8VADRQDxUAxUAPFQDFQ'
    'DNRAMVAMFAM1UAwUAzVQDBQDxUANFAPFQDFQDNRAMVAM1EAxUAzUQDFQDBQDxUAN'
    'FAPFQDFQA8VAMVADxUAxUAzUQDFQDBQDNVAMFAPFQA0UA8VADRQDxUAxUAPFQDFQ'
    'DBQDNVAMFAM1UAwUAzVQDBQDxUAN1GIMFAPFQDFQA8VAMVADxUAxUAPFQDFQDBQD'
    'NVAMFAPFQA0UA8VADRQDxUAxUAPFQDFQDNRAXcxAMVAM1EAxUAzUQDFQDBQDNVAM'
    'FAPFQDFQA8VAMVADxUAxUAPFQDFQDBQDNVAMFAPFQA0UA8VADRQDxUAxUAPFQDFQ'
    'DNRAMVAMFAM1UAwUAzVQDBQDxUANFAPFQDFQDNRAMVAM1EAxUAzUQDFQDBQDxUAN'
    'FAPFQDFQA8VAMVADxUAxUAzUQDFQDBQDNVAMFAPFQA0UA8VADRQDxUAxUAPFQDFQ'
    'DBQDNVAMFAM1UAwUAzVQDBQDxUAxUAPFQDFQDNRAMVAM1EAxUAwUAzVQDBQDxUAN'
    'FAPFQDFQA8VAMVADxUAxUAzUQCGJRDFQMFAMFAwUDBQDBQPFQMFAwUAxUDBQDBQM'
    'FAwUAwUDxUDBQMFAMVAwUAwUDBQMFAMFA8VAwUDBQDFQMFAwUAwUDBQDBQMFA8VA'
    'wUAxUDBQMFAMFAwUAwUDBQPFQMFAMVAwUDBQDBQMFAMFAwUDxUDBQMFAMVAwUAwU'
    'DBQMFAMFA8VAwUDBQDFQMFAMFAwUDBQDBQPFQMFAwUAxUDBQDBQMFAwUAwUDxUDB'
    'QMFAMVAwUDBQDBQMFAMFAwUDxUDBQDFQMFAwUAwUDBQDBQMFA8VAwUAxUDBQMFAM'
    'FAwUAwUDBQPFQMFAwUAxUDBQDBQMFAwUAwUDxUDBQMFAMVAwUAwUDBQMFAMFA8VA'
    'wUDBQDFQMFAMFAwUDBQDBQPFQMFAwUAxUDBQMFAMFAwUAwUDBQPFQMFAMVAwUDBQ'
    'DBQMFAMFAwUDxUDBQDFQMFAwUAwUDBQDBQMFA8VAwUDBQDFQMFAMFAwUDBQDBQPF'
    'QMFAwUAxUDBQDBQMFAwUAwUDxUDBQMFAMVAwUAwU4lwjtMTrv2AdVAAAAABJRU5E'
    'rkJggg==';
