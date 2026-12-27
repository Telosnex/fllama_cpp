// ignore_for_file: avoid_print

// The CUDA pack on an NVIDIA GPU (ADR 004 D8, D13, I6). Runs only with
// --dart-define=FLLAMA_TEST_REQUIRE_CUDA=true, on a Linux or Windows x64
// machine with an NVIDIA GPU and its driver: .github/workflows/cuda_gpu.yml
// runs it on a GitHub-hosted T4. Its own file, so no other pack loads
// first: with Vulkan loaded first, llama.cpp gives the GPU to Vulkan (I6).
//
// It loads the published CUDA pack as an app does (D14), then runs a
// request with automatic GPU layers and checks that the model is on the
// CUDA device: the device's free memory drops while the request runs.

import 'dart:async';
import 'dart:io';

import 'package:fllama_cpp/fllama_cpp.dart' as fllama;
import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:path/path.dart' as path;

import 'test/initialize.dart';
import 'test/test_model_manager.dart';

const _kRequireCuda = bool.fromEnvironment('FLLAMA_TEST_REQUIRE_CUDA');

/// Half the model file (532 MB): the check fails if the model stays on the
/// CPU.
const _kMinModelBytesOnGpu = 256 * 1024 * 1024;

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  final skip = kIsWeb || !_kRequireCuda
      ? 'Needs an NVIDIA GPU: --dart-define=FLLAMA_TEST_REQUIRE_CUDA=true'
      : null;

  group('CUDA pack on an NVIDIA GPU', () {
    late File modelFile;

    setUpAll(() async {
      if (skip != null) return;
      prepareAllowNetworkRequests();
      modelFile = await TestModelManager(
        cacheDirectory: _modelCacheDirectory(),
      ).getModel(TestModel.qwen35_08b);
    });

    test(
      'loads the CUDA pack and runs the model on the GPU',
      () async {
        expect(await fllama.fllamaHasCudaGpu(), isTrue,
            reason: 'fllama finds no NVIDIA GPU with a CUDA 12 driver.');

        final cudaFiles = [
          for (final file in fllama.fllamaGpuPackFiles())
            if (file.pack == 'cuda') file,
        ];
        print('[cuda test] pack files: '
            '${cudaFiles.map((f) => f.name).join(', ')}');
        expect(cudaFiles, isNotEmpty,
            reason: 'This fllama build has no CUDA pack.');
        final ggmlCuda =
            cudaFiles.singleWhere((f) => f.name.contains('ggml-cuda')).name;

        final dir = await _unpackPack(cudaFiles);
        final stopwatch = Stopwatch()..start();
        expect(await fllama.fllamaLoadGpuPack('cuda', dir.path), isNull);
        print('[cuda test] pack loaded in ${stopwatch.elapsedMilliseconds} ms');

        final loaded = await fllama.fllamaLoadedBackendFiles();
        print('[cuda test] backends: $loaded');
        expect(loaded, contains(ggmlCuda));

        final before = await _cudaDevices();
        expect(before, isNotEmpty, reason: 'No CUDA device after the load.');
        for (final gpu in before) {
          print('[cuda test] ${gpu.deviceKey}: free ${gpu.freeBytes} of '
              '${gpu.totalBytes}');
        }

        // Long enough to query the GPU while the model is loaded.
        final logs = <String>[];
        final firstToken = Completer<void>();
        final done = Completer<void>();
        String? lastJson;
        Object? error;
        final requestId = await fllama.fllamaChat(
          fllama.OpenAiRequest(
            modelPath: modelFile.absolute.path,
            messages: [
              fllama.Message(fllama.Role.user, 'Count from 1 to 100.'),
            ],
            contextSize: 2048,
            maxTokens: 300,
            numGpuLayers: -1,
            enableThinking: false,
            logger: logs.add,
          ),
          (result, json, isDone, err) {
            lastJson = json;
            error ??= err;
            if (result.isNotEmpty && !firstToken.isCompleted) {
              firstToken.complete();
            }
            if (isDone && !done.isCompleted) done.complete();
          },
        );
        try {
          await firstToken.future.timeout(const Duration(minutes: 5));
          var used = 0;
          for (final gpu in await _cudaDevices()) {
            final old = before.firstWhere((b) => b.deviceKey == gpu.deviceKey);
            final drop = old.freeBytes - gpu.freeBytes;
            print('[cuda test] ${gpu.deviceKey}: ${drop ~/ (1024 * 1024)} MiB '
                'more in use while the model runs');
            if (drop > used) used = drop;
          }
          await done.future.timeout(const Duration(minutes: 5));
          print('[cuda test] llama.cpp lines about the device:');
          for (final line in logs) {
            if (RegExp('CUDA|offload|GPU').hasMatch(line)) {
              print('[llama.cpp] ${line.trimRight()}');
            }
          }
          print('[cuda test] last chunk: $lastJson');
          expect(error, isNull);
          expect(used, greaterThan(_kMinModelBytesOnGpu),
              reason: 'The model is not on the CUDA device.');
        } finally {
          fllama.fllamaCancelInference(requestId);
          try {
            await dir.delete(recursive: true);
          } on FileSystemException catch (e) {
            print('[cuda test] could not delete ${dir.path}: $e');
          }
        }
      },
      skip: skip,
      // The first run downloads the pack: about 0.7 GB.
      timeout: const Timeout(Duration(minutes: 20)),
    );
  });
}

Future<List<fllama.FllamaGpuMemoryInfo>> _cudaDevices() async => [
      for (final gpu in await fllama.fllamaGpuMemoryInfoGetAll())
        if (gpu.backend == 'CUDA') gpu,
    ];

Directory _modelCacheDirectory() {
  final configured = Platform.environment['MODEL_CACHE_DIR'];
  return Directory(configured != null && configured.isNotEmpty
      ? configured
      : path.join(Directory.current.path, '.model_cache'));
}

/// Downloads and gunzips the pack files into gpu_packs/ of the model cache
/// once, by SHA-256, then copies them to a new temporary directory, as the
/// app does (D14). fllama checks each SHA-256 when it loads the pack.
Future<Directory> _unpackPack(List<fllama.FllamaGpuPackFile> files) async {
  final dir = await Directory.systemTemp.createTemp('fllama_cuda_pack');
  final cache = Directory(path.join(_modelCacheDirectory().path, 'gpu_packs'));
  await cache.create(recursive: true);
  for (final file in files) {
    final cached = File(path.join(cache.path, file.sha256));
    if (!await cached.exists()) {
      print('[cuda test] downloading ${file.url}');
      final client = HttpClient();
      try {
        final request = await client.getUrl(Uri.parse(file.url));
        final response = await request.close();
        if (response.statusCode != HttpStatus.ok) {
          throw HttpException('HTTP ${response.statusCode}', uri: request.uri);
        }
        final temp = File('${cached.path}.tmp$pid');
        await response.transform(gzip.decoder).pipe(temp.openWrite());
        await temp.rename(cached.path);
      } finally {
        client.close();
      }
    }
    await cached.copy(path.join(dir.path, file.name));
  }
  return dir;
}
