## 1.5.6

- Realtime conversations take images, for models that see and speak, such as LFM3-Omni. Send `conversation.item.create` with `input_image` content (a JPEG or PNG data URI), or with `input_video` content (2 to 8 decoded frames and their times). The images go in at the point where they arrive in the turn. An image that cannot be used gives an `error` event, and the session goes on.

## 1.5.5

- Native: updates arrive while a request waits for its model. `response` is empty, and the JSON chunk has an empty `choices` and a `fllama_status`: `{"phase": "loading", "value": 0.4}` while its model loads, also if another request started the load, or `{"phase": "waiting"}` when requests with other load settings must finish or another model loads first. `value` is absent while a draft model or an image projector loads. A model that is already loaded sends none.
- Native: a cancel stops a model load at the next tensor, and frees what was loaded. Before, the load continued to its end, and other models waited for it. A cancelled request also stops waiting for another request's load.

## 1.5.4

- Native: updates arrive while the prompt is processed, before the first token: one at the start, then one after each batch. `response` is empty, and the JSON chunk has llama-server's `prompt_progress` (`total`, `cache`, `processed`, `time_ms`). An app can show progress, and can tell a slow prompt from a hang.
- Native: the request's logger also gets the warnings and errors that llama.cpp logs on the thread that runs the model, for example a GPU error during generation. Before, they went only to stderr.

## 1.5.3

- Web: update wllama to 4.1.0. Pending requests now fail instead of hanging when the worker fails. The llama.cpp version is unchanged.

## 1.5.2

- Web: update wllama to `2a188bc`. Model files are read from JavaScript without Emscripten's file system, and the code outside the ggml kernels is built for size, so the Wasm files are smaller.
- Update llama.cpp to b13526 (`d2413ce`) on native and web. `web_build/wllama.patch` moves wllama's llama.cpp to the same commit.
- Web: port three llama-server changes of b13526 to wllama's copy of the server: chat prompts with media use `tokenize_chat_prompt`, decision requests take their options and split sets to fit the batch, and all deferred tasks return to the queue in order.
- Muse Glimmer 1.5 images: the vision projector `muse-glimmer-1.5` (llama.cpp PR 35153). Text and the DFlash2 drafter already worked.
- Parallel requests that together fill the shared context no longer fail with `contextSizeExceeded`. llama.cpp now pauses one request, frees its cache, and computes it again when another request ends (llama.cpp PR 33562). A single request that does not fit still fails with `contextSizeExceeded`.

## 1.5.1

- `numGpuLayers: 0` gives the model no GPU, as llama.cpp's `--device none`, also when `gpuDeviceKey` names a GPU. Before, llama.cpp still started the GPU backend for the request, and could send large batches to it (op offload). The image encoder and the draft model follow.

## 1.5.0

- Qwen 4 (`qwen4exp`), including Unsloth's GGUFs whose per-layer n-gram embedding table is a second split file. llama.cpp maps that table and reads it from disk as needed.
- Built-in MTP: a `draftModelPath` equal to the model path drafts with the model's own MTP (nextn) layers, with no second file, for example Unsloth's Qwen 4 GGUFs. A model without them runs without drafting. The log names the head `MTP (built in)`.
- Update llama.cpp to b13035 (`8e821c7`). wllama stays at `eab61b0`; `web_build/wllama.patch` moves its llama.cpp to the same commit, so native and web still match.

## 1.4.0

- `OpenAiRequest.reasoningEffort` sends OpenAI's `reasoning_effort`, on native and web. llama.cpp passes it to chat templates that read one, such as GPT-OSS and Inkling 2. `none` also turns thinking off. A level that makes the template fail fails the request with `invalid_request`.
- `fllamaChatTemplateInfo(path, {jinjaTemplate})` returns what a model's chat template supports, as llama-server reports it in `/props`: the reasoning effort levels it renders, lowest first, the levels it rejects, whether `enableThinking` changes the prompt (`hasThinkingSwitch`), and flags such as `supports_tools`. On native it loads only the vocabulary. On the web it is known once the model has been loaded in the page, for example by a chat request, and is null before that; the web runtime reports it at load (`web_build/wllama.patch`).

## 1.3.2

- Speculative decoding with DFlash family drafters: DFlash, DFlash2, DSpark, and Lilicorr, including the Inkling 2 DSpark drafter. fllama reads the type from the drafter GGUF; other files still run as MTP. The log names the type, for example `type=draft-dflash, head=DSpark`.
- A DSpark drafter without a confidence head runs with `draftPMin` 0. llama.cpp does not load it with a higher value; fllama logs that it changed the value.
- `fllamaDraftModelInfo(path)` returns the drafter type, the most tokens it can draft per step, and whether it lacks a confidence head. It reads only the metadata and tensor names. It returns null on the web.
- Requires kiln 1.0.1. A hot-reload `flutter run` on a native device no longer fails installing web files: in an app without `web/`, or when the package sources differ from its web files.
- Update llama.cpp to b12846 and wllama to `eab61b0`. Native and web still use the same llama.cpp commit.

## 1.3.1

- Fixes the native file check of 1.3.0 in an app (`dart run kiln:check` and release checks reported that the sources did not match the manifest). The published package did not have one llama.cpp script that the source key included. The libraries have no code change.

## 1.3.0

- The web runtime supports decisions with `fllamaDecide` and realtime audio with `fllamaRealtimeOpen`.
- Update llama.cpp to b12637 and wllama to 4.0.0 (`c875858`). Native and web still use the same llama.cpp commit.
- For LFM3 D1, llama.cpp batches questions that share a state, including an image. The Decision API response format stays the same. Scores and input token counts can change.
- On web, both builds use 32-bit Wasm. Models with more than 4 GiB of CPU-resident weights need cross-origin isolation and multiple inference threads. The compat build supports browsers without JSPI or relaxed SIMD.

## 1.2.0

- Decision API: `fllamaDecide` runs llama.cpp's `/v1/systemone` in process, with no server: choice, score and yes/no questions about text, images and audio, answered by a decision model such as LFM3 D1 Omni. Native only.
- `FllamaErrorType` has `notSupported` and `cancelled`, used by the decision API.

## 1.1.1

- Flutter 3.50 compatability

## 1.1.0

- Realtime API: `fllamaRealtimeOpen` runs llama.cpp's `/v1/realtime` WebSocket API in process, with no server. With LFM3-Audio-2B it holds a voice conversation with tool calls. Native only.
- llama.cpp patch: a realtime conversation that does not fit in the context ends with an error. It aborted the app.
- Realtime API: live transcription (Voxtral Realtime) no longer stops after its first token. A realtime request has no token limit of its own.
- llama.cpp patch: on macOS and iOS, an app that exits with a model loaded no longer aborts in `ggml_metal_device_free`.

## 1.0.2

- llama.cpp b12211 (was b11719) and wllama 6647c1e (was 3bb2a46). On an M4 Max with Qwen 3.5 0.8B: web generation about 7% faster in Chrome, native CPU prompt processing about 11% faster; Metal unchanged.
- Android: the ggml CPU variant libraries are linked for 16 KB pages, like the other libraries, also when they are built from source.

## 1.0.1

- Web: model files download one at a time. With a model and an mmproj downloading together, Firefox sometimes never finished opening a cache file, and the load waited forever.

## 1.0.0

- First stable release. Requires kiln 1.0.0, whose source key leaves out the pubspec's `version` and `description`, so a release that changes only those needs no new native build.

## 0.1.3

- `LICENSE` has only the package's MIT license. The notices of the bundled native code are in `NOTICES`, which Flutter reads in place of `LICENSE`, so an app's license page still shows all of them.

## 0.1.2

- Requires `code_assets` 2.2, `hooks` 2.2 and `kiln` 0.2. With `code_assets` 1.x, the package could not be installed with current `objective_c` and `shared_preferences_foundation`.

## 0.1.1

- The package no longer includes iOS and macOS files that `flutter pub get`
  generates on the publishing machine. No code changes.

## 0.1.0

- First release on pub.dev, as fllama_cpp (fllama 0.0.1 on pub.dev is an
  older, unrelated release). MIT licensed.
