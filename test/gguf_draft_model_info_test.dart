import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:fllama_cpp/fllama_universal.dart';
import 'package:fllama_cpp/io/fllama_io_gguf.dart';
import 'package:test/test.dart';

void main() {
  late Directory dir;

  setUp(() async {
    dir = await Directory.systemTemp.createTemp('fllama_draft_test');
  });

  tearDown(() async {
    await dir.delete(recursive: true);
  });

  FllamaDraftModelInfo? read(List<int> bytes) {
    final file = File('${dir.path}/draft.gguf')..writeAsBytesSync(bytes);
    return fllamaDraftModelInfo(file.path);
  }

  test('a file that is not dflash is MTP', () {
    final info = read(
      _gguf(
        [_kvString('general.architecture', 'gemma4')],
        tensors: ['blk.0.nextn.eh_proj.weight'],
      ),
    );
    expect(info!.kind, FllamaDraftKind.mtp);
    expect(info.maxDraftTokens, isNull);
    expect(info.isDflashFamily, isFalse);
  });

  test('a file without an architecture is MTP, as fllama runs it', () {
    expect(read(_gguf([]))!.kind, FllamaDraftKind.mtp);
  });

  test('Inkling 2 DSpark: no confidence head, Markov context', () {
    // Metadata and tensor names of dspark-Inkling-2-Mini-Q8_0 (mainline).
    final info = read(
      _gguf(
        [
          _kvString('general.architecture', 'dflash'),
          _kvU32('dflash.block_size', 8),
          _kvBool('dflash.sample_from_anchor', false),
          _kvBool('dflash.has_confidence_head', false),
          _kvBool('dflash.has_markov_context', true),
          _kvStringArray('tokenizer.ggml.tokens', ['a', 'b' * 100000]),
        ],
        tensors: [
          'joint_proj.weight',
          'markov_ctx_mix.weight',
          'markov_w1.weight',
          'markov_w2.weight',
        ],
      ),
    )!;
    expect(info.kind, FllamaDraftKind.dspark);
    expect(info.maxDraftTokens, 7);
    expect(info.lacksConfidenceHead, isTrue);
    expect(info.isDflashFamily, isTrue);
  });

  test('DSpark defaults: anchor sampling, and a missing key has a head', () {
    final info = read(
      _gguf(
        [
          _kvString('general.architecture', 'dflash'),
          _kvU32('dflash.block_size', 8),
        ],
        tensors: ['markov_w1.weight'],
      ),
    )!;
    expect(info.kind, FllamaDraftKind.dspark);
    expect(info.maxDraftTokens, 8);
    expect(info.lacksConfidenceHead, isFalse);
  });

  test('a string confidence-head value is read as llama.cpp prints it', () {
    final info = read(
      _gguf(
        [
          _kvString('general.architecture', 'dflash'),
          _kvString('dflash.has_confidence_head', 'false'),
        ],
        tensors: ['markov_w1.weight'],
      ),
    )!;
    expect(info.lacksConfidenceHead, isTrue);
  });

  test('the Markov head wins over the selector and Lilicorr', () {
    final info = read(
      _gguf(
        [
          _kvString('general.architecture', 'dflash'),
          _kvU32('lilicorr.hidden_size', 1024),
        ],
        tensors: ['selector_hidden.weight', 'markov_w1.weight'],
      ),
    )!;
    expect(info.kind, FllamaDraftKind.dspark);
  });

  test('DFlash2, Lilicorr, and DFlash draft block size - 1', () {
    final arch = _kvString('general.architecture', 'dflash');
    final dflash2 = read(
      _gguf(
        [arch, _kvU32('dflash.block_size', 16)],
        tensors: ['selector_hidden.weight'],
      ),
    )!;
    expect(dflash2.kind, FllamaDraftKind.dflash2);
    expect(dflash2.maxDraftTokens, 15);

    final lilicorr = read(_gguf([arch, _kvU32('lilicorr.hidden_size', 1024)]))!;
    expect(lilicorr.kind, FllamaDraftKind.lilicorr);

    // Without dflash.block_size, llama.cpp uses 16.
    final dflash = read(_gguf([arch]))!;
    expect(dflash.kind, FllamaDraftKind.dflash);
    expect(dflash.maxDraftTokens, 15);
  });

  test('is null for a file that is not GGUF or ends early', () {
    expect(read(utf8.encode('not gguf')), isNull);
    expect(fllamaDraftModelInfo('${dir.path}/missing.gguf'), isNull);
    final bytes = _gguf(
      [_kvString('general.architecture', 'dflash')],
      tensors: ['markov_w1.weight'],
    );
    // Ends in the tensor name: 2 sizes, type, and offset are 28 bytes.
    expect(read(bytes.sublist(0, bytes.length - 28 - 3)), isNull);
  });
}

List<int> _gguf(List<List<int>> keyValues, {List<String> tensors = const []}) =>
    [
      ..._u32(0x46554747), // "GGUF"
      ..._u32(3), // Version.
      ..._u64(tensors.length),
      ..._u64(keyValues.length),
      for (final kv in keyValues) ...kv,
      for (final name in tensors) ...[
        ..._string(name),
        ..._u32(2), // Dimensions.
        ..._u64(4),
        ..._u64(8),
        ..._u32(0), // F32.
        ..._u64(0), // Offset.
      ],
    ];

List<int> _string(String value) {
  final bytes = utf8.encode(value);
  return [..._u64(bytes.length), ...bytes];
}

List<int> _kvString(String key, String value) => [
  ..._string(key),
  ..._u32(8),
  ..._string(value),
];

List<int> _kvU32(String key, int value) => [
  ..._string(key),
  ..._u32(4),
  ..._u32(value),
];

List<int> _kvBool(String key, bool value) => [
  ..._string(key),
  ..._u32(7),
  value ? 1 : 0,
];

List<int> _kvStringArray(String key, List<String> values) => [
  ..._string(key),
  ..._u32(9),
  ..._u32(8),
  ..._u64(values.length),
  for (final value in values) ..._string(value),
];

List<int> _u32(int value) =>
    (ByteData(4)..setUint32(0, value, Endian.little)).buffer.asUint8List();

List<int> _u64(int value) =>
    (ByteData(8)..setUint64(0, value, Endian.little)).buffer.asUint8List();
