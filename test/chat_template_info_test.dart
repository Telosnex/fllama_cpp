import 'package:fllama_cpp/fllama_universal.dart';
import 'package:test/test.dart';

void main() {
  test('reads chat_template_caps as llama-server reports it', () {
    // fllama_chat_template_info of Inkling-2-Mini-UD-Q4_K_M (b12846).
    final caps = FllamaChatTemplateInfo.fromJson({
      'supports_object_arguments': true,
      'supports_reasoning_effort': true,
      'supports_enable_thinking': false,
      'supports_system_role': true,
      'supports_tools': true,
      'reasoning_effort_levels': [
        'none',
        'minimal',
        'low',
        'medium',
        'high',
        'max',
      ],
      'reasoning_effort_rejected': <String>[],
    });
    expect(caps.reasoningEffortLevels, [
      'none',
      'minimal',
      'low',
      'medium',
      'high',
      'max',
    ]);
    expect(caps.reasoningEffortRejected, isEmpty);
    expect(caps.hasReasoningEffort, isTrue);
    expect(caps.hasThinkingSwitch, isFalse);
    expect(caps.flags['supports_tools'], isTrue);
    expect(caps.flags, isNot(contains('reasoning_effort_levels')));
  });

  test('a template without effort levels', () {
    final caps = FllamaChatTemplateInfo.fromJson({
      'supports_reasoning_effort': false,
      'supports_enable_thinking': true,
      'reasoning_effort_levels': <String>[],
      'reasoning_effort_rejected': <String>[],
    });
    expect(caps.hasReasoningEffort, isFalse);
    expect(caps.hasThinkingSwitch, isTrue);
  });

  test('ignores values of the wrong type', () {
    final caps = FllamaChatTemplateInfo.fromJson({
      'reasoning_effort_levels': ['low', 3, null, 'high'],
      'reasoning_effort_rejected': 'max',
      'supports_tools': 'yes',
    });
    expect(caps.reasoningEffortLevels, ['low', 'high']);
    expect(caps.reasoningEffortRejected, isEmpty);
    expect(caps.flags, isEmpty);
  });
}
