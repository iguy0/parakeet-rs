# AGENTS.md — parakeet-rs

Primary reference for AI agents and developers working in this directory.

**Upstream (consume):** [altunenes/parakeet-rs](https://github.com/altunenes/parakeet-rs) — `upstream` remote, fetch/merge only  
**Fork (publish):** [iguy0/parakeet-rs](https://github.com/iguy0/parakeet-rs) — `origin` remote, all pushes go here  
**This copy:** Local checkout under `/home/v2/projects/onnx/parakeet-rs`. Changes should stay mergeable with upstream.

---

## Fork Development Philosophy

This fork exists to **extend and improve** the upstream library — not to maintain a divergent product. Every change should satisfy three goals:

1. **Minimal necessary scope** — Touch only the files and APIs required for the goal. Prefer additive changes (new optional params, new scripts, new Cargo features) over refactors that reshape existing modules.
2. **Generic and portable** — Solutions should work for any developer embedding `parakeet-rs` in their own project without fork-specific wiring. Avoid hardcoded local paths, one-off environment assumptions, or behavior that only makes sense in this workspace. Configuration belongs in function arguments, `ModelConfig`, ONNX metadata, or export CLI flags — not in scattered constants tied to a single deployment.
3. **Upstream-mergeable** — Structure work so it can become an upstream PR: follow existing module layout, match naming/style, gate optional capabilities behind Cargo features, and keep `src/lib.rs` re-exports stable unless there is a compelling, documented API reason.

**Prefer extension over modification:**

| Do | Avoid |
|----|-------|
| Add a new export script alongside existing ones | Rewrite `sortformer.rs` for one model variant when metadata-driven config suffices |
| Add optional `ModelConfig` fields with sensible defaults | Change default chunk sizes or EP behavior for all users |
| Document latency tables in export script headers | Embed workspace-specific model paths in Rust or examples |
| Put experimental tooling in `scripts/` (quantize, 8spk export) | Fork the inference core with copy-pasted `model_*.rs` logic |

When a local experiment proves stable, propose it upstream as a small, focused PR rather than letting the fork accumulate permanent divergence.

---

## Fork & Upstream Sync Policy

### Git remotes

| Remote | URL | Use |
|--------|-----|-----|
| `origin` | `iguy0/parakeet-rs` | **Push all branches and tags.** Default push target. |
| `upstream` | `altunenes/parakeet-rs` | **Fetch and merge only** (`pushurl` disabled). Never push here. |

```bash
git sync-upstream    # fetch upstream + merge upstream/master into current branch
git push-fork        # push current branch to origin (iguy0)
```

**Daily workflow:** develop on `master` (or feature branches) → `git sync-upstream` periodically → `git push origin <branch>`.

| Rule | Rationale |
|------|-----------|
| **Extend with minimal diffs** — smallest change that achieves the goal | Keeps review burden low and merge conflicts rare |
| **Keep changes generic** — no project-specific paths, secrets, or deployment hooks | Other developers should `cargo add parakeet-rs` and use features as documented |
| Keep public API changes minimal and documented | Upstream consumers depend on stable `parakeet_rs` exports in `src/lib.rs` |
| Prefer extending `scripts/` over inlining export logic in Rust | Upstream maintains Python NeMo export scripts; Rust constants must match export params |
| When changing streaming constants (e.g. `CHUNK_SIZE` in `nemotron.rs`), update the matching export script and document latency | Export-time `--right-context` and Rust mel-frame counts must agree |
| Run `cargo build` and `cargo test` before proposing upstream PRs | CI only runs build + test on Ubuntu (`/.github/workflows/rust.yml`) |
| Do not commit ONNX weights, model dirs, or `scripts/__pycache__/` | Models are downloaded separately from HuggingFace |
| Commit `samples/smoke/` only | Small smoke fixture for WebGPU/benchmark tests on any clone; other `samples/` stays local |

**Current local delta (vs `upstream/master`):**

| Path | Status | Notes |
|------|--------|-------|
| `src/decoding/` | Added | Beam search module (`ctc_beam`, `tdt_beam`, `rnnt_beam`) + `DecodingStrategy`/`BeamConfig`; ported from parakeet-mlx defaults. CTC beam also accepts an `ArrayView2` (`decode_ctc_beam_view`). `BeamConfig::frame_topk` (`0` = `beam_size`) is CTC-only; default hypotheses stay the same |
| `src/parakeet.rs`, `src/parakeet_tdt.rs`, `src/parakeet_unified.rs`, `src/nemotron.rs`, `src/model_tdt.rs` | Modified | `from_pretrained_with_decoding` / `set_decoding_strategy` wiring for greedy-vs-beam. Parakeet CTC beam decodes through `ParakeetModel::with_logits` (no owned `T x V` copy) |
| `tests/model_benchmark.rs`, `tests/common/mod.rs` | Added | Model-backed WER/DER smoke + benchmark tests (skip gracefully when weights absent). Granite: `granite_long_audio_completes` (`PARAKEET_BENCH_ALL=1`, ceiling `GRANITE_LONG_MAX_WER` default 0.35), ignored `granite_beam_peak_rss`, `granite_ctc_beam_matches_before` (`PARAKEET_GRANITE_BEAM_BASELINE`) |
| `scripts/benchmark/` | Added | `run_all.sh`, `manifest.toml`, `compare_greedy_beam.py` greedy-vs-beam harness |
| `plans/BEAM_SEARCH_IMPLEMENTATION_PLAN.md` | Added | Design notes for the beam search work |
| `scripts/export_nemotron_streaming.py` | Modified | Export/latency documentation and `--right-context` presets |
| `src/nemotron.rs` | Modified | 560 ms chunk config comment + beam decoding hook; `flush` / `flush_with_tokens` finish the streaming tail (offline last-chunk pad); `#[doc(hidden)] stage_timing_ns` |
| `scripts/quantize_nemotron_streaming.py` | Added | INT8/INT4 quantization tooling (candidate for upstream) |
| `scripts/quantize_qwen3_asr_int4.py` | Added | Weight-only INT4 (`--recipe int4`) and mixed INT4/INT8 (`--recipe mixed`) quantization of sherpa-onnx style Qwen3-ASR bundles (`conv_frontend`/`encoder`/`decoder`, e.g. `oruk/oruk-fourier-2b`, Qwen3-ASR-0.6B/1.7B). ONNX only: there is no Rust loader for this family yet. Results in section 4 Testing |
| `scripts/export_ultra_diar_8spk.py` | Added | 8-speaker Sortformer export |
| `scripts/export_nemotron3_diarization.py` | Added | `nvidia/Nemotron-3-Diarization` export (31-layer RoPE transformer, 8 spk, 99.2M params). Same 6-in/3-out ONNX contract as the other Sortformer exports; presets `offline`/`low`/`verylow`/`ultralow`; swaps NeMo FlexAttention for dense-mask SDPA at export time; stamps cache-compression metadata; optional `--int8-output` + `--compare-wav` |
| `src/sortformer.rs` (metadata) | Modified | `num_speakers` (default 4), plus optional `spkcache_sil_frames_per_spk` (default 3), `scores_boost_latest` (default 0), `sil_emb` (fixed silence embedding replacing the running mean). Absent keys keep legacy behaviour |
| `src/sortformer.rs` (API) | Modified | `SessionRouter` + `set_session_router`; `diarize()` = `predict_raw()` + `post_process()`; `feed_raw`/`flush_raw` (raw 80 ms probabilities); `feed`/`flush` post-process continuously across windows via private `StreamPost` (`set_continuous_feed(false)` = legacy per-window); `DiarizationConfig::nemotron3()` preset. `session_runs` (`doc(hidden)`) counts streaming ONNX runs since `reset_state` |
| `src/multitalker.rs` | Modified | Opt-in `MultitalkerConfig::diar_strategy`: `DiarStrategy::PerChunk` (default, one `diarize_chunk_raw` per ASR chunk) or `Buffered` (`feed_raw` / `flush_raw`, ASR chunks wait until 80 ms frames cover them; `flush` finishes the tail). Vocab size and blank id come from the tokenizer and the joint-network output, falling back to 1024/1024 |
| `tests/common/mod.rs`, `tests/model_benchmark.rs` (diarization) | Modified | Env knobs `PARAKEET_DIAR_PRESET`, `PARAKEET_BENCH_SAMPLES`, `PARAKEET_STREAM_ROUTES`; tests `sortformer_streaming_der_report` and `diarization_threshold_sweep` (`--ignored`). See section 4 Testing |
| `src/config.rs` | Modified | `CtcConfig`/`CtcFrontendConfig`/`NormalizationMode` — metadata-driven CTC blank-id/token-offset/frontend (deltas, frame stacking, db-floor normalization, encoder subsample), read from ONNX `metadata_props` with Parakeet-CTC-0.6b defaults when absent. `logit_frame_ratio_disagrees` checks `encoder_subsample * stack_factor` against the first forward |
| `scripts/patch_ctc_onnx_metadata.py` | Added | Stamps `ctc_*` metadata keys onto third-party CTC ONNX graphs (e.g. Granite TurboCTC) so `CtcConfig::from_metadata` picks them up |
| `src/model.rs` | Modified | Reads `CtcConfig` from session metadata at load time via `ctc_config_from_session`. `with_logits` borrows the logit buffer; `forward` still returns an owned array. One stderr warning if the first forward's frame ratio disagrees with metadata |
| `src/execution.rs` | Modified | Private `default_environment()` (process-wide `ort` Environment, required since rc.14; an embedder-created `ort::init().build()` first causes "only one environment" error); `ModelConfig::build_session()` public; `ModelConfig` is `Send + Sync` (`configure` hook now `Arc<dyn Fn(...) + Send + Sync>`); `coreml_cache_dir` (skip CoreML recompilation); `webgpu_device_id` *(feature `webgpu`)*; forces sequential execution + disabled memory pattern for WebGPU/DirectML |
| `src/model_tdt.rs` | Modified | `ParakeetTDTModel::from_pretrained_with_configs` — separate `ExecutionConfig` for the encoder vs. the decoder/joint session |
| `src/ark_asr.rs`, `src/model_ark.rs` | Added | `ArkAsr` speech-LLM transcriber *(feature `ark-asr`)* — Whisper-style audio encoder + adapter + Qwen2 causal LM with static KV cache, for `Audio8/ark-asr-0.6b-int8-onnx`. `ArkLongAudioPolicy` (default `Truncate`) + `transcribe_long`; audio-token count taken from the encoder output; optional `set_repeat_guard` (default off) |
| `src/cohere.rs`, `src/model_cohere.rs`, `src/audio.rs` | Modified | Targets `CohereLabs/cohere-transcribe-2.0` (2B) and `CohereLabs/cohere-transcribe-2.0-nano` (450M), both `cohere_asr_v2`. They replace `CohereLabs/cohere-transcribe-03-2026`, which no longer loads. `transcribe_audio(audio, language, CohereTranscriptMode)`; `language` may be `"auto"`. Cross-attention K/V come from the encoder graph and both caches stay ORT values between steps. `transcribe_audio_long` + `set_max_chunk_secs` (default 35 s, quiet-point split shared with Ark via `audio::split_at_quiet_point`). Loop guard needs 3 copies over >= 24 tokens |
| `scripts/export_cohere_transcribe2.py` | Added | Dynamo export + INT8 of Cohere Transcribe 2. 1x1 convs become MatMuls; dynamic uint8 MatMulInteger, except the feed-forward `down_proj` of encoder and decoder, which use 8-bit `MatMulNBits` |
| `src/parakeet_tdt.rs` (sidecar defaults) | Modified | Optional `parakeet_rs` object in the model dir's `config.json`: `decoding` (`greedy`/`beam`, only for constructors without an explicit strategy) and `max_chunk_secs` (long audio is split at quiet points, joined, timestamps shifted; `max_chunk_secs()` / `set_max_chunk_secs()`). Absent keys keep legacy behavior (greedy, one call per clip). Local Fluid Speech Pro and v3 INT8 dirs are stamped `greedy` + `120` |
| `tests/common/mod.rs` (`tdt_available`) | Modified | Accepts `encoder-model.int8.onnx` / `decoder_joint-model.int8.onnx` as well as the fp32 names, so INT8-only TDT dirs (e.g. Fluid Speech Pro) are not skipped. `src/model_tdt.rs` already loaded the INT8 names |
| `tests/model_benchmark.rs` (`asr_knob_sweep`) | Modified | Ignored per-model knob sweep (Granite, Nemotron, Cohere, Ark, Multitalker); results and recommendations in section 4 Testing |
| `tests/auto_traits.rs` | Added | Compile-time `Send`/`Sync` assertion for `Sortformer` (gated on feature `sortformer`) |
| `plans/WEBGPU_IMPLEMENTATION_PLAN.md` | Added | WebGPU EP validation plan/progress (Linux Vulkan dev, Windows D3D12 path, Nemotron-only correctness policy) |
| `plans/ASR_PERFORMANCE_IMPLEMENTATION_PLAN.md` | Added | Phased ASR throughput/correctness plan (Ark, Cohere, Nemotron flush, Granite, Multitalker, Cohere steady decoder) with baselines and thread sweep |
| `plans/2026-10-26-upstream-fixes-dynamo-exports.md` | Added | Completed plan (commits `6fabc14`..`69d66c1`): upstream fixes, `tokenizers` bump, dynamo export migration. Records constraints, e.g. do not replace this fork's Sortformer export scripts with upstream's (`preds_diar`/`preds_hires` outputs break the 6-in/3-out contract) |
| `src/timestamps.rs` | Modified | Word/sentence grouping no longer dedups repeated words case-insensitively (a real second "the" was dropped) |
| `src/sortformer.rs` (mel input) | Modified | Mel features are forced into standard (row-major) layout before ORT; a transposed `to_owned` stays column-major and ORT rejects it on full-size chunks |
| `Cargo.toml` | Modified | `tokenizers` 0.23.2; `api-29`..`api-31` ORT features added (default stays `api-28`); `ort` stays non-optional |
| `AGENTS.md` | Added | This file |

---

## 1. High-Level Architecture

### Tech Stack

| Layer | Technology |
|-------|------------|
| Language | Rust 2024 (`parakeet-rs` v0.3.8) |
| Inference | [ort](https://docs.rs/ort) 2.0.0-rc.15 (ONNX Runtime bindings; needs a process-wide `Environment`, see `execution.rs`) |
| Arrays | `ndarray` 0.17 |
| Tokenizers | `tokenizers` 0.23 (CTC/EOU/Cohere), custom SentencePiece (Nemotron/TDT/Unified) |
| Audio I/O | `hound` (WAV), `realfft` (STFT/mel) |
| Errors | `eyre` (examples), custom `error::Error` (library) |
| Export tooling | Python + NeMo / PyTorch / Optimum (`scripts/*.py`) |
| CI | GitHub Actions — `cargo build`, `cargo test` on push/PR to `master` |

### System Design

Monolithic Rust library crate with **feature-gated model families**. Each ASR/diarization variant follows a consistent layering:

```
Public API (Parakeet, Nemotron, Sortformer, …)
    → High-level wrapper (audio prep, decode loop, streaming state)
        → model_*.rs (ONNX session I/O, cache tensors)
            → execution.rs (SessionBuilder, EP selection)
```

There is no server, database, or UI. Entry points are:

- **Library API** — `parakeet_rs::*` re-exports from `src/lib.rs`
- **Examples** — `examples/*.rs` (CLI demos)
- **Export scripts** — offline Python pipelines producing ONNX artifacts

Optional Cargo features gate heavier modules: `sortformer`, `multitalker` (implies `sortformer`), `cohere`, `ark-asr`, hardware EPs (`cuda`, `tensorrt`, `webgpu`, etc.), and ORT API level (`api-24`..`api-31`, default `api-28`).

---

## 2. Feature-to-Code Mapping

### Offline ASR

| Feature | Public API | Core Logic | ONNX Layer | Decoder / Vocab |
|---------|------------|------------|------------|-----------------|
| **CTC (English)** | `Parakeet` | `src/parakeet.rs` | `src/model.rs` | `src/decoder.rs` + `tokenizer.json` |
| **TDT (Multilingual, 25 langs)** | `ParakeetTDT` | `src/parakeet_tdt.rs` | `src/model_tdt.rs` | `src/decoder_tdt.rs` + `src/vocab.rs` |
| **Unified (offline + buffered streaming RNNT)** | `ParakeetUnified`, `ParakeetUnifiedHandle` | `src/parakeet_unified.rs` | `src/model_unified.rs` | SentencePiece via `nemotron::SentencePieceVocab` |
| **Cohere Transcribe 2 (2B and nano; 14 langs, auto-detect, long-form)** | `CohereASR` *(feature `cohere`)* | `src/cohere.rs` | `src/model_cohere.rs` | HuggingFace `Tokenizer` + 6-token prompt (`CohereTranscriptMode`) |
| **Ark ASR (speech-LLM, greedy only)** | `ArkAsr` *(feature `ark-asr`)* | `src/ark_asr.rs` | `src/model_ark.rs` | HuggingFace `Tokenizer` (Qwen2 vocab) + prompt/audio-token assembly |

**Shared offline path:** `Transcriber` trait (`src/transcriber.rs`) → `audio::extract_features_with_cache` → model forward → decode → `timestamps::process_timestamps`. `ArkAsr` follows the `Transcriber` trait too, but uses its own Whisper-log-mel frontend (`audio::extract_whisper_logmel`) and an autoregressive LLM decode loop instead of CTC/RNNT decoding — it does not participate in the beam-search or `TimestampMode` machinery below.

**Decoding strategy:** CTC, TDT, and Unified (RNNT) — plus Nemotron streaming — support optional **beam search** via `DecodingStrategy::Beam(BeamConfig)`. Greedy stays the default; opt in with `from_pretrained_with_decoding(...)` or `set_decoding_strategy(...)`. `BeamConfig` field applicability per family is documented in `src/decoding/mod.rs` (not all fields are honored by all decoders — e.g. `patience` is TDT-only, `length_penalty` is RNNT/TDT-only).

**Example:** `examples/raw.rs` (CTC), `examples/unified.rs`, `examples/cohere.rs`.

### Streaming ASR

| Feature | Public API | Core Logic | Model I/O | Chunk Size |
|---------|------------|------------|-----------|------------|
| **EOU (real-time, 120M)** | `ParakeetEOU`, `ParakeetEOUHandle` | `src/parakeet_eou.rs` | `src/model_eou.rs` | 160 ms (2560 samples @ 16 kHz) |
| **Nemotron (EN + multilingual 3.5)** | `Nemotron`, `NemotronHandle` | `src/nemotron.rs` | `src/model_nemotron.rs` | 560 ms default (`CHUNK_SIZE=56` mel frames) |
| **Multitalker (multi-speaker streaming ASR)** | `MultitalkerASR` *(feature `multitalker`)* | `src/multitalker.rs` | `src/model_multitalker.rs` | Configurable via `LatencyMode` |

**Streaming state:** encoder caches (`EncoderCache`, `NemotronEncoderCache`, `MultitalkerEncoderCache`), LSTM decoder states, audio FIFO/pre-encode buffers. Handle types (`*Handle`) allow sharing one loaded ONNX session across concurrent streams.

**Examples:** `examples/streaming.rs`, `examples/multitalker.rs`.

### Speaker Diarization

| Feature | Public API | Core Logic | Entry Points |
|---------|------------|------------|--------------|
| **Sortformer v2/v2.1 (4 speakers)** | `sortformer::Sortformer` *(feature `sortformer`)* | `src/sortformer.rs` | `diarize()` (= `predict_raw()` + `post_process()`), `diarize_chunk()` |
| **Ultra Sortformer 8spk** | Same type; `num_speakers` read from ONNX metadata | `src/sortformer.rs`, `scripts/export_ultra_diar_8spk.py` | Same entry points; start post-processing from `DiarizationConfig::ultra_8spk()` |
| **Nemotron-3-Diarization (8 spk, 31-layer RoPE transformer)** | Same type, no new code path: exported with the identical ONNX contract | `scripts/export_nemotron3_diarization.py`, metadata reads in `Sortformer::with_config` | Same entry points; start post-processing from `DiarizationConfig::nemotron3()` (or `callhome()`) |
| **Sortformer + TDT combined** | Example composition | `examples/diarization.rs` | Offline full-file |
| **Streaming diarization** | `Sortformer::feed` / `flush` (absolute timestamps), `feed_raw` / `flush_raw` (raw 80 ms probabilities) | `src/sortformer.rs` (`StreamPost`, `run_ready_windows`, `run_final_window`) | `examples/streaming_diarization.rs` |

`diarize_chunk()` keeps FIFO/cache state across calls but returns timestamps relative to each call and post-processes each call separately; use `feed`/`flush` for live audio with absolute times.

Post-processing: `DiarizationConfig` presets (`callhome()`, `dihard3()`, `ultra_8spk()`, `nemotron3()`, `for_num_speakers()`, `custom()`). `for_num_speakers` picks `ultra_8spk` above 4 speakers and does not know about `nemotron3()`.

### Streaming vs Batch/Chunk Summary

"Streaming" (this table) means an encoder/decoder cache persists across calls on the same instance (`EncoderCache`/`NemotronEncoderCache`/`MultitalkerEncoderCache`, LSTM decoder states, FIFO/speaker-cache), so audio is fed chunk-by-chunk in real time. "Batch/offline" means each call is stateless — feeding "chunks" (e.g. Cohere's ≤35 s training window) is just the caller splitting long audio and calling the same one-shot API repeatedly, with no cache continuity between calls.

| Model | Category | Notes |
|-------|----------|-------|
| CTC, TDT | Batch/offline only | `Transcriber` trait, one call per clip. The ~4-5 min limit applies to Parakeet FastConformer CTC/TDT. Granite TurboCTC completed one-shot greedy calls at 632.28 s and 1750.30 s (2026-10-24) |
| Cohere Transcribe 2 | Batch/offline only | `transcribe_audio` is one window (<= 35 s). `transcribe_audio_long` splits at a quiet point in the last 5 s of each window (default 35 s) and joins text. No persisted cache |
| Ark ASR | Batch/offline only | Fixed-length static KV cache sized by model manifest; no chunk/streaming API |
| EOU, Nemotron, Multitalker | Streaming only | `*Handle` + chunk method; see Streaming ASR table above |
| Sortformer (4spk, 8spk, Nemotron-3) | Both | `diarize()` = offline full-file; `feed()`/`flush()` = buffered streaming with persisted FIFO/cache and continuous cross-window post-processing; `diarize_chunk()` = stateful but per-call relative timestamps |
| Unified (RNNT) | Both (hybrid, same struct) | `transcribe_audio`/`transcribe_file` (offline) vs `transcribe_chunk` + `flush` (buffered streaming per `UnifiedStreamingConfig`); `reset()` clears streaming state |

### Cross-Cutting Infrastructure

| Concern | Location | Notes |
|---------|----------|-------|
| Audio load + mel/STFT | `src/audio.rs` | **Must use FFT** — naive DFT breaks models (comment at L70–73); `extract_whisper_logmel` variant feeds `ArkAsr` |
| Execution providers | `src/execution.rs` | `ExecutionProvider`, `CoreMLComputeUnits`, public `ModelConfig::build_session()`; `ModelConfig` is `Send + Sync`; `coreml_cache_dir`, `webgpu_device_id` *(feature `webgpu`)*; GPU EPs fall back to CPU; WebGPU/DirectML forced sequential + no memory pattern |
| Decoding strategy | `src/decoding/` | `DecodingStrategy` (Greedy default / Beam) + `BeamConfig`; per-family beam decoders (`ctc_beam`, `tdt_beam`, `rnnt_beam`). Opt in via `*_with_decoding` constructors or `set_decoding_strategy`. `ArkAsr` is greedy-only (LLM decode loop, not a beam-eligible decoder) |
| Timestamps | `src/timestamps.rs`, `src/decoder.rs` | `TimestampMode`: Tokens / Words / Sentences |
| ONNX tensor helpers | `src/tensor_utils.rs` | Flat/3D/4D f32 extraction from `ort` outputs |
| Config structs | `src/config.rs` | `PreprocessorConfig`, `ModelConfigJson` (`config.json`-shaped, still Parakeet-CTC-0.6b defaults); `CtcConfig`/`CtcFrontendConfig`/`NormalizationMode` are metadata-driven (`CtcConfig::from_metadata`, read from ONNX `metadata_props` by `src/model.rs`) — see `scripts/patch_ctc_onnx_metadata.py` |
| Session routing (diarization) | `src/sortformer.rs` | `SessionRouter` trait + `Sortformer::set_session_router` — supplies a session per `(chunk, spkcache, fifo)` window for graphs with fixed input shapes (e.g. multi-shape exports); `graph_window()` inspects a session's static input dims |
| Errors | `src/error.rs` | `Result<T>`, variants: Io, Ort, Audio, Model, Tokenizer, Config |

### Export & Quantization Scripts

| Script | Purpose | Rust counterpart |
|--------|---------|------------------|
| `scripts/onnx_export.py` | Shared dynamo ONNX export helper, opset 23 | Used by the export scripts below |
| `scripts/export_parakeet_ctc.py` | Parakeet CTC 0.6B ONNX export (`logits`) | `parakeet.rs`, `model.rs` |
| `scripts/export_parakeet_tdt.py` | Parakeet TDT 0.6B v3 ONNX export; `--ultra` loads Moondream's Parakeet Ultra weights into the same graph | `parakeet_tdt.rs`, `model_tdt.rs` |
| `scripts/export_nemotron_streaming.py` | Nemotron EN ONNX export; `--right-context` sets latency. Graphs are exported with `scripts/onnx_export.py` | `nemotron.rs` `CHUNK_SIZE`, `PRE_ENCODE_CACHE` |
| `scripts/export_nemotron_streaming_multilingual.py` | Multilingual 3.5 export. Graphs are exported with `scripts/onnx_export.py` | Same `Nemotron` API, auto-detects mode |
| `scripts/quantize_nemotron_streaming.py` | Local INT8/INT4 quantization *(fork-only)* | Load quantized ONNX like any other model dir |
| `scripts/quantize_qwen3_asr_int4.py` | INT4 / mixed INT4+INT8 `MatMulNBits` + `GatherBlockQuantized` for Qwen3-ASR sherpa-onnx bundles. FP32 source comes from the pinned sherpa-onnx exporter (`Wasser1462/Qwen3-ASR-onnx` at `0829a577`; oruk's `prepare_onnx_input.py` adapts the checkpoint) | None yet (validated with a Python ONNX Runtime harness) |
| `scripts/export_realtime_eou_120m.py` | EOU model export | `parakeet_eou.rs` constants |
| `scripts/export_parakeet_unified.py` | Unified RNNT export | `parakeet_unified.rs` |
| `scripts/export_multitalker.py` | Multitalker encoder/decoder export. Graphs are exported with `scripts/onnx_export.py` | `multitalker.rs` |
| `scripts/export_diar_sortformer.py` | Sortformer 4spk with tunable chunk/FIFO/cache params. Graphs are exported with `scripts/onnx_export.py` | `sortformer.rs` constants (overridable via ONNX metadata) |
| `scripts/export_ultra_diar_8spk.py` | 8-speaker Sortformer export. Graphs are exported with `scripts/onnx_export.py` | `sortformer.rs` reads `num_speakers` from ONNX metadata |
| `scripts/export_nemotron3_diarization.py` | Nemotron-3-Diarization export (+ optional INT8). Graphs are exported with `scripts/onnx_export.py` | `sortformer.rs` reads `sil_emb`, `scores_boost_latest`, `spkcache_sil_frames_per_spk` from ONNX metadata |
| `scripts/benchmark/run_all.sh` | Greedy-vs-beam example harness (env-driven model/clip selection) | Drives `examples/*` with `--decoding greedy|beam` |
| `scripts/benchmark/compare_greedy_beam.py` | Transcript edit-distance / optional WER diff for greedy vs beam | Consumed by `run_all.sh` |
| `scripts/patch_ctc_onnx_metadata.py` | Stamps `ctc_*` `metadata_props` (blank id, token offset, frontend deltas/stacking/normalization, encoder subsample) onto third-party single-file CTC ONNX graphs | `config.rs` `CtcConfig::from_metadata`, `model.rs` `ctc_config_from_session` |
| `scripts/export_cohere_transcribe2.py` | Cohere Transcribe 2 / nano export + INT8; needs a `transformers` with `cohere_asr_v2` | `cohere.rs`, `model_cohere.rs` (graph contract in the script header) |

Cohere Transcribe 2 needs `transformers` main, which requires `huggingface-hub` 2.x and would break the `onnx` env's `transformers` 4.x. Leave the env alone: put a `transformers` checkout and `pip install --target` copies of `huggingface-hub` and `tokenizers` on `PYTHONPATH` (this workspace keeps them in `models/cohere-transcribe-2.0-work/`). Ark ASR consumes a pre-built INT8 ONNX package from HuggingFace (`Audio8/ark-asr-0.6b-int8-onnx`) — no export script in-repo.

---

## 3. Data Flow & Integration

### Life of an Offline Transcription Request

```mermaid
flowchart LR
    A[WAV file or f32 samples] --> B[load_audio / resample to mono 16kHz]
    B --> C[FeatureCache: preemphasis → STFT → mel → log]
    C --> D[model_*.forward ONNX session.run]
    D --> E[Decoder: CTC collapse / RNNT greedy / beam stub]
    E --> F[timestamps::process_timestamps]
    F --> G[TranscriptionResult text + TimedToken vec]
```

1. Caller invokes `Transcriber::transcribe_file` or `transcribe_samples`.
2. `audio.rs` loads WAV (`hound`), converts stereo→mono if needed, builds log-mel features.
3. Model module runs ONNX with named inputs (`input_features`, caches, etc. per variant).
4. Decoder maps logits/token IDs to text; streaming models maintain state between chunks.
5. Optional timestamp grouping via `TimestampMode`.

### Life of a Streaming Chunk

1. Caller passes fixed-size audio chunk (e.g. 8960 samples for Nemotron 560 ms).
2. Wrapper accumulates pre-encode cache, computes mel for new samples only.
3. Encoder session updates `NemotronEncoderCache` tensors; decoder joint network emits tokens.
4. Text appended incrementally; `NemotronHandle` + `Nemotron::from_shared` clone state per stream.

### Life of Diarization

1. `Sortformer::with_config` loads ONNX and reads `metadata_props`: `chunk_len`, `fifo_len`, `spkcache_len`, `right_context`, `num_speakers`, and the optional `spkcache_sil_frames_per_spk`, `scores_boost_latest`, `sil_emb`. Missing keys fall back to the legacy 4spk defaults.
2. Mel features (128 mel, 10 ms hop) feed windows of `chunk_len + right_context` 80 ms frames. Each `streaming_update` runs the ONNX graph on `[spkcache | fifo | chunk]`, keeps `chunk_len` predictions, pushes the chunk's `pre_encode` embeddings into the FIFO, and moves overflow into the speaker cache (`compress_spkcache`: score, boost, top-k per speaker, silence-embedding padding).
3. Offline: `diarize` = `predict_raw` (all windows) then `post_process`.
4. Streaming: `feed` appends audio, runs every ready window, and passes the raw frames to `StreamPost`, which re-runs median filter + hysteresis over a rolling buffer and emits only segments that can no longer change; `flush` finalizes the rest. `feed_raw`/`flush_raw` return the raw frames instead.
5. Post-processing: median filter, hysteresis binarize with onset/offset and padding, `min_duration_on`/`min_duration_off` merge, giving `SpeakerSegment { speaker_id, start, end }` in samples at 16 kHz.

### External Integrations

| Integration | Role |
|-------------|------|
| **HuggingFace** | Pre-exported ONNX + tokenizer artifacts (not vendored) |
| **NVIDIA NeMo** | Source checkpoints for export scripts (`.nemo`) |
| **ONNX Runtime** | Inference via `ort`; EPs selected at compile + runtime |
| **No network at runtime** | Library is fully offline once models are local |

---

## 4. Technical Debt & Constraints

### Hard Constraints

- **Python environment:** All Python work (export, quantize, patch, benchmark scripts under `scripts/`) must run inside the `onnx` conda environment (`conda activate onnx`). Do not use the base env or create ad-hoc venvs. When a task needs a missing or outdated library (e.g. `torch`, `onnx`, `onnxruntime`, `optimum`, `nemo-toolkit`), install or upgrade it into `onnx` with `pip install` / `conda install` rather than elsewhere, and keep pins noted here (e.g. the NeMo `main` + `lhotse` constraint below). Scripts must not hardcode this env name; the requirement is a workflow rule for this workspace.
- **Audio:** 16 kHz mono; 16-bit PCM or 32-bit float WAV.
- **CTC/TDT length limit:** The ~4-5 minute per-call limit applies to Parakeet FastConformer CTC/TDT; use streaming models or chunking for longer audio on those graphs. Granite TurboCTC (block attention) completed without chunking on committee (632.28 s, greedy WER 0.0959, RTFx 17.76; beam WER 0.0959, RTFx 16.03) and on datascience-staff-meeting (1750.30 s, greedy WER 0.1131, RTFx 17.30). Datascience beam was not measured.
- **Nemotron latency is export-time locked:** Changing `--right-context` in export requires updating `CHUNK_SIZE` in `src/nemotron.rs` (see table in `export_nemotron_streaming.py` header).
- **Mel/STFT must match training:** Custom STFT in Rust (librosa-inspired for Sortformer); do not swap for naive DFT.
- **CTC config is metadata-driven, not `config.json`-driven:** `CtcConfig` (blank id, token offset, frontend deltas/stacking/normalization, encoder subsample) is read from ONNX `metadata_props` at session-load time (`model.rs` `ctc_config_from_session`), falling back to Parakeet-CTC-0.6b defaults when absent. Third-party graphs (e.g. Granite TurboCTC) need `scripts/patch_ctc_onnx_metadata.py` run once to stamp the keys; `ModelConfigJson`/`PreprocessorConfig` in `config.rs` still assume Parakeet-CTC-0.6b shapes and are not read from `config.json` at runtime.
- **Sortformer streaming preset is stamped at export, not hardcoded:** `chunk_len`/`right_context`/`fifo_len`/`spkcache_len` come from ONNX metadata. For Nemotron-3 pick `--preset offline|low|verylow|ultralow` in `export_nemotron3_diarization.py` (latency = `(chunk_len + right_context) * 80 ms`; `spkcache_len` stays 264).
- **Nemotron-3 export needs NeMo Speech `main`:** neither `nemo-toolkit` 2.7.3 nor the 3.0.0 PyPI release can restore the checkpoint (RoPE `TransformerEncoder`, `learnable_sil_emb`, high-resolution head). Point `PYTHONPATH` at a checkout (plus `lhotse==2.0.0a6`) instead of upgrading the environment. The NeMo encoder uses FlexAttention, which cannot be traced; the script swaps in a dense padding mask + `scaled_dot_product_attention`, valid only for `attn_mode="full"` with `causal_tail_len=0` (the script prints both).
- **`ArkAsr` (feature `ark-asr`) is a fixed-length KV cache:** `max_total_len` comes from the loaded model's manifest; `prompt_len + max_new_tokens` must not exceed it or `decode_greedy` errors. No beam search, streaming, or `TimestampMode` support.

### Known Gotchas

| Area | Detail |
|------|--------|
| **CoreML** | Slower than CPU for dynamic-shape Parakeet graphs; use WebGPU or CPU on Apple (`execution.rs` L12–14, README) |
| **WebGPU EP** | Marked experimental; may produce incorrect results |
| **EOU reset-on-EOU** | Example notes poor real-world behavior (`examples/streaming.rs` L48–49) |
| **Beam search** | Implemented in `src/decoding/` for CTC/TDT/RNNT + Nemotron; opt-in (`DecodingStrategy::Beam`). Greedy remains default. Not every `BeamConfig` field applies to every decoder (see `decoding/mod.rs` table) |
| **Multilingual Nemotron langs** | Prompt dictionary embedded in `nemotron.rs`; 8 "adaptation-ready" langs need fine-tuning for production quality |
| **Sortformer + multitalker** | Multitalker depends on Sortformer raw predictions for speaker masks |
| **Threading** | Streaming handles use `Arc<Mutex<...>>` for ONNX sessions — avoid hot-path lock contention in multi-stream servers |
| **Sortformer `SessionRouter`** | Optional trait to swap sessions per streaming window shape; must stay `Send + Sync` (enforced by `tests/auto_traits.rs`) since it lives behind `Sortformer`'s own auto-trait bounds |
| **Nemotron-3 vs Sortformer metadata** | Without `sil_emb`/`scores_boost_latest`/`spkcache_sil_frames_per_spk` the same graph scored 30.9% DER vs 19.3% on the 11-speaker clip: always export with `export_nemotron3_diarization.py`, never strip the metadata |
| **`feed()` finalization delay** | Segments are returned once final (a few frames + `min_duration_off` after they end), not immediately. A long monologue keeps its segment pending, so `StreamPost`'s buffer grows with it. Legacy per-window output: `set_continuous_feed(false)` (breaks below `min_duration_on`-sized windows) |
| **`nemotron3()` preset** | Tuned on two clips only (about 0.7 DER points over `callhome()`); `callhome()` remains a sound default. Nemotron-3's higher missed-speech rate on many-speaker audio is not a threshold problem |
| **Nemotron-3 INT8 on CUDA** | The CUDA EP needs cuDNN on `LD_LIBRARY_PATH` (e.g. the conda env's `nvidia/cudnn/lib`), and dynamic-INT8 ops fall back to CPU, so the GPU gave only about 1.3x vs 1.0x on the 0.32 s preset. fp32 on CUDA is untested |
| **Low-latency CPU cost** | Each step reprocesses `spkcache + fifo + chunk` (about 530 frames); INT8 on CPU runs about 1.0x real time at 1.04 s, 0.7x at 0.64 s, 0.4x at 0.32 s |
| **Qwen3-ASR INT4 bundles** | `oruk/oruk-fourier-2b` is CC BY-NC 4.0 (commercial and hosted use need Oruk's licence), so keep its weights and derived bundles local and out of README/benchmark manifests; the Apache-2.0 Qwen3-ASR-1.7B uses the same graphs and script. The sherpa export declares the default opset twice (`""` and `ai.onnx`) at opset 17, and ORT's own quantizer only relabels it as 21 (invalid for e.g. `ReduceMean`), so the script runs `onnx.version_converter` on a structure-only copy first. ONNX refuses symlinked external data. The decoder cache length is a symbolic dim (`max_total_len`), not baked in. Use RTN: HQQ writes zero points and ran about 15x slower on CPU (0.3 vs 5 tok/s). `GatherBlockQuantized` needs ORT >= 1.20. Layer 0 nodes have no numeric suffix (`/v_proj/MatMul`), so `--int8-regex` patterns need `(_\d+)?`. HQQ on a GPU that another process holds fails with CUDA OOM: set `CUDA_VISIBLE_DEVICES=""` |
| **Stray files** | `scripts/test_write.txt` (scratch, contains `ok`) and `scripts/__pycache__/` are not part of the project and must not be committed |
| **`ModelConfig::configure` closures** | Must be `Send + Sync + 'static` (wrapped in `Arc`) now that `ModelConfig` itself is `Send + Sync` — custom `SessionBuilder` closures capturing non-`Sync` state will fail to compile |

### Linting / Style

- Rust 2024, standard `cargo fmt` / `cargo clippy` expectations (not enforced in CI beyond build+test).
- Module layout: one `model_*.rs` per ONNX graph family; public facades in `parakeet_*.rs` / top-level names.
- Feature gates: never expose `sortformer`/`multitalker`/`cohere`/`ark-asr` symbols without the corresponding feature.

### Testing

- **Model-backed integration tests** live in `tests/model_benchmark.rs` (helpers in `tests/common/mod.rs`). They run real ONNX inference over `samples/`, compute WER/CER (ASR) and DER/JER (diarization), and write CSV reports under `samples/`.
- **Weight-gated:** when models under `models/` (or `PARAKEET_*` env overrides) are missing, each test prints a skip notice and passes, so CI without weights stays green. The 20 s smoke clip is asserted when weights are present (`SMOKE_MAX_WER` ceiling, default 0.15).
- Run: `cargo test --release --test model_benchmark --features "sortformer multitalker cohere" -- --nocapture`. Set `PARAKEET_BENCH_ALL=1` to include the long (~10–29 min) clips.
- **Greedy-vs-beam harness:** `scripts/benchmark/run_all.sh` (config in `manifest.toml`) drives the examples in both decodings and diffs transcripts via `compare_greedy_beam.py`; all model dirs/clips are env-overridable and skip gracefully.
- **Auto-trait tests:** `tests/auto_traits.rs` asserts `Sortformer: Send + Sync` at compile time (gated on feature `sortformer`); extend similarly if new public types pick up `Arc<dyn Fn>`/session-router style fields.
- **Diarization benchmark knobs** (all optional, defaults unchanged): `PARAKEET_SORTFORMER_ONNX` (model path; default 4spk v2.1), `PARAKEET_DIAR_PRESET` (`callhome` | `dihard3` | `ultra8` | `nemotron3`), `PARAKEET_BENCH_SAMPLES` (comma list of `samples/` names, e.g. `smoke,committee`), `PARAKEET_STREAM_ROUTES` (`feed`, `feed_raw`), `PARAKEET_BENCH_LABEL` (tag in the CSV), `PARAKEET_EP` (`cpu`, or `cuda` when built with feature `cuda`).
- **Diarization tests:** `diarization_benchmark_report` (offline DER, `samples/diarization_report.csv`); `sortformer_streaming_der_report` (1 s input increments through `feed`/`flush` and `feed_raw` + one `post_process`, `samples/diarization_streaming_report.csv`); `sortformer_streaming_smoke` (`diarize_chunk` + `flush`); `diarization_threshold_sweep` (`-- --ignored`, scores about 450 `DiarizationConfig`s on cached raw predictions, ranks by the clips in `PARAKEET_SWEEP_TUNE`). Unit tests in `src/sortformer.rs` check that `StreamPost` equals offline `post_process` for 1/3/9/340-frame steps and that its buffer stays bounded.
- **WebGPU phase matrix:** `webgpu_phase_matrix` (`--ignored`, feature `webgpu`) times load, cold and warm smoke runs, and long clips (`PARAKEET_MATRIX_SAMPLES`, default `committee`) for `PARAKEET_MATRIX_MODELS` (default all of granite, cohere, ark, nemotron, multitalker, sortformer) under `PARAKEET_EP`, writing `samples/webgpu_matrix.csv`. Run one model per process. Results and conclusions are in `plans/WEBGPU_IMPLEMENTATION_PLAN.md` ("Expanded WebGPU matrix").
- **Per-model knob sweep:** `asr_knob_sweep` (`-- --ignored`, features `sortformer multitalker cohere ark-asr`) scores named configs for one model over the selected samples and writes them to `samples/asr_report.csv` (config name in the `decoding` column, mode `knob`). Env: `PARAKEET_KNOB_MODEL` (`granite`, `nemotron`, `cohere`, `ark`, `multitalker`; one per process), optional `PARAKEET_KNOB_CONFIGS` (comma list), `PARAKEET_BENCH_ALL=1`, `PARAKEET_BENCH_SAMPLES`. Multitalker runs on `smoke` only (its per-speaker transcripts are not time ordered, so combined WER on meetings is meaningless). Never start two sweeps at once.
- **ASR knob findings** (CPU, 4 threads, WER % smoke / committee / datascience, RTFx; baseline in bold):

| Model | Knob | Result | Recommendation |
|-------|------|--------|----------------|
| Granite TurboCTC | `greedy` vs CTC beam 2/5/10/20, `frame_topk` | **greedy 3.7 / 9.9 / 11.1 at 18x**; every beam is equal or 0.1-0.2 worse and 15% (beam 5) to 55% (beam 20) slower | Keep greedy; beam has no benefit |
| Nemotron EN streaming | greedy, beam 2/5/10, `length_penalty` 0/0.013/0.1, peak-normalize, streaming vs offline | **stream greedy 1.8 / 11.1 / 8.8 at 2.4x**; beam 2 is 0.6 worse, beam 5 is 1.0-1.5 worse and 2x slower, beam 10 below real time; offline greedy 1.8 / 10.5 / 8.9 (0.6 better on committee, same speed); no-normalize is within 0.2 | Keep greedy. Beam hurts on long meetings (the hypothesis carry across 560 ms chunks degrades), do not enable it for Nemotron |
| Ark ASR | `set_max_audio_seconds` 30/20/15, `set_repeat_guard` | **win30 0.0 / 5.7 at 1.2x**; win 20 and 15 give 5.3 (0.4 better) at the same speed; the guard changes nothing on these clips | Use `transcribe_long` with `set_max_audio_seconds(20)`; the guard stays optional (no loops seen) |
| Cohere Transcribe 2 (2B / nano) | `set_max_chunk_secs` 35/30/25/20, `CohereTranscriptMode`, `"auto"` language | **chunk35 verbatim 0.0 / 10.4 at 3.0x (2B), 0.0 / 10.7 at 10.7x (nano)**; shorter chunks were equal or worse; `Clean` scores 4.3 (2B) and 4.8 (nano) because the references are edited text; `auto` is within 0.1 | Keep 35 s. Use `Clean` for readable transcripts. 8 intra-op threads give about 1.6x over the default 4 (smoke RTFx 2B 3.0 -> 5.1, nano 10.7 -> 16.8; 28 threads 7.6 / 22.2) |
| Multitalker (smoke only) | `LatencyMode`, `DiarStrategy` | **Normal + PerChunk 1.8 at 1.2x**; Normal + Buffered 0.0 at 3.4x; Low 3.7 (0.6x per chunk, 2.2x buffered at 5.6); VeryLow 9.3 at 0.2x; Ultra 27.8 at 0.1x | Use `Normal` + `Buffered` (best WER and 2.8x faster); lower latency modes trade accuracy and fall below real time on CPU |

  Datascience (29 min) was run for Granite and Nemotron only. Ark and Cohere used `smoke` and `committee` (a datascience clip would take about 40 min per config at 0.6-1.2x). A duplicate sweep process ran for about 25 minutes by accident and was killed; its extra CSV rows have the same WER and similar RTFx (56 cores, 4 threads each). Compare against the TDT results above: Fluid Speech Pro clean mode (5.7 / 5.9) is the only config near Ark (5.7 / n.a.) and Cohere (6.2 / n.a.) on committee, and the references are edited text.
- **Slow configs:** low-latency Sortformer presets run near or below real time on CPU; restrict clips with `PARAKEET_BENCH_SAMPLES` and never launch several benchmark processes at once (they contend for CPU and make RTF meaningless).
- **Reference diarization results** (DER %, CPU, `samples/`: committee 6 spk, datascience 11 spk, smoke 2 spk; only 3 clips, not comparable with published numbers):

| Model / setting | committee | datascience | smoke |
|-----------------|-----------|-------------|-------|
| 4spk v2.1, `callhome` | 21.3 | 30.9 | 12.7 |
| 8spk ultra, `ultra8` | 13.1 | 15.7 | 13.1 |
| Nemotron-3 INT8 offline, `callhome` | 11.5 | 19.1 | 12.3 |
| Nemotron-3 INT8 offline, `nemotron3` | 11.0 | 18.3 | 12.7 |
| Nemotron-3 INT8, `feed()` offline window, `nemotron3` | 10.9 | 18.1 | 12.7 |
| Nemotron-3 INT8, `feed()` 1.04 s window, `nemotron3` | 12.0 | not run | 12.7 |
| Nemotron-3 INT8, `feed()` 0.32 s window, `nemotron3` | not run | not run | 12.7 |

  Nemotron-3 fp32 and INT8 agree within 0.2 points; the older 8spk model is better on the 11-speaker clip.
- **Cohere Transcribe 2 INT8 fidelity** (28 FLEURS clips shipped with the checkpoints, 14 languages): the fp32 export matches `transformers` 28/28 for both sizes, and so does Rust on the fp32 graphs (nano). Error against the human references, fp32 -> INT8: nano 12.03 -> 12.03 explicit language, 11.76 -> 11.67 `auto`; 2B 11.21 -> 11.21 explicit, 11.39 -> 11.49 `auto`. 23 to 24 of 28 INT8 transcripts are identical to fp32 (0.7 to 1.0% of tokens differ). Check `auto` as well as an explicit language after any quantization change: a fully dynamic INT8 decoder passed every explicit-language check but dropped all punctuation and casing from the 2B model in `auto`. Do not use plain dynamic INT8 on the whole encoder: s8 weights saturate on x86 without VNNI (output is garbage), and u8 still changes about 7% of tokens because of the `down_proj` inputs. All-`MatMulNBits` 8-bit is accurate but its encoder is 1.5x slower than fp32 on AVX2. INT8 here is a CPU format; the CUDA EP was not tested.
- **Qwen3-ASR INT4 results** (`oruk/oruk-fourier-2b`, greedy, 20 s chunks cut at quiet points, CPU 4 threads, ORT 1.27, Broadwell AVX2 without VNNI; harness lives in `models/oruk-fourier-2b-work/`, not in the repo; WER % smoke / committee, RTFx on committee):

| Bundle | Size | Smoke | Committee | RTFx | Committee transcript edits vs FP32 |
|--------|------|-------|-----------|------|------------------------------------|
| FP32 export | 9.4 GB | 0.0 | 6.43 | 0.73 (8 thr) | n.a. |
| `--recipe int4` (all 4-bit, block 32) | 1.4 GB | 0.0 | 6.43 | 1.25 | 29 (1.68%) |
| `--recipe mixed` (see below, block 16) | 2.0 GB | 0.0 | 6.66 | 0.94 | 10 (0.58%) |

 `int4` keeps 4-bit everywhere except what has no 4-bit op (3 frontend Conv2d, norms, attention MatMuls). `mixed` puts the frontend `conv_out`, all 146 encoder MatMuls and the decoder `lm_head`, `v_proj` and `down_proj` (57 nodes) at 8 bit; q/k/o/gate/up and the token embedding stay 4-bit. WER differences of 0.2 points are about 4 words and are noise on committee (1721 words), so choose by fidelity: the transcript edit distance to FP32 is the better signal. `accuracy_level=4` is 30% faster than float compute on this CPU; decode stops scaling past 8 threads (graph KV plumbing dominates). `mixed` decodes about 25% slower (3.5 vs 4.6 tok/s).
 Sensitivity study (12 committee chunks, teacher-forced KL against FP32 decoder logits, lower is better): all-4-bit decoder 0.052; `lm_head` 8-bit 0.051; `v_proj` 8-bit 0.042; `down_proj` 8-bit 0.036; attention q/k/v/o 8-bit 0.033; first/last two layers 8-bit 0.044; block 16 instead of 32 0.042; `v_proj`+`down_proj`+`lm_head` 8-bit 0.023 (block 32) and 0.017 (block 16); adding q/k/o 0.013. Encoder output cosine vs FP32: 4-bit 0.982 (relative error 19%), 8-bit 0.9995 (3%), so the audio encoder is where 4-bit hurts and the first thing to promote.
- **Musci-ASR INT4 results** (`Musci-research/Musci-ASR-qwen-1019-hf` @ `90caacb`, GRPO fine-tune of Qwen3-ASR-1.7B, same 24-layer encoder / 28-layer decoder / hidden 2048 graph as the sherpa exporter). Native HF snapshot remapped onto the pinned exporter (`0829a577`); tied `lm_head` copied from `embed_tokens`. FP32 ONNX vs PyTorch on the export dummy: conv max abs 4e-6, encoder 0, decoder 1.6e-5. Quantized with `scripts/quantize_qwen3_asr_int4.py` (RTN, `accuracy_level=4`). Bundles (not in the repo): `models/musci-asr-qwen-1019-int4-onnx`, `models/musci-asr-qwen-1019-int4-mixed-onnx`. Harness: `models/oruk-fourier-2b-work/bench.py --source models/musci-asr-qwen-1019-work/musci-input`. CPU 4 threads, greedy, 20 s quiet-point chunks. WER %:

| Bundle | Size | Smoke | Committee | Datascience | RTFx (committee / datascience) | Decode tok/s |
|--------|------|-------|-----------|-------------|--------------------------------|--------------|
| `--recipe int4` (block 32) | 1.4 GB | 0.0 | 8.53 | 6.33 | 1.34 / 1.26 | 4.9 |
| `--recipe mixed` (block 16 / INT8 block 64) | 2.0 GB | 0.0 | 7.66 | 6.62 | 0.98 / 0.96 | 3.6 |

 Op counts match the oruk bundles (int4: 1+146+197 `MatMulNBits` 4-bit; mixed: those encoder and `conv_out` nodes plus 57 decoder nodes at 8-bit). Transcript edits of int4 vs mixed: smoke 0, committee 70 (4.2% of int4 words), datascience 108 (2.3%). FP32 WER on these clips was not run. The published Open ASR average (4.36, bf16, H200) is a different set.
- Validation is otherwise manual via `examples/` with downloaded ONNX weights (including `examples/ark_asr.rs`, feature `ark-asr`).

---

## 5. Development Roadmap (Inferred)

| Priority | Item | Where |
|----------|------|-------|
| High | Upstream `quantize_nemotron_streaming.py` if stable | `scripts/` |
| High | Runtime-configurable Nemotron chunk size (read from `config.json` export sidecar) | `nemotron.rs`, `model_nemotron.rs` |
| High | Parameterize `NUM_SPEAKERS` in Sortformer (read from ONNX metadata, default 4) | **Done locally** — `sortformer.rs` |
| Medium | Beam search (CTC/TDT/RNNT) | **Done locally** — `src/decoding/`; remaining: optional LM rescoring, honor `patience`/`length_penalty` uniformly across families |
| Medium | Model-backed WER/DER benchmark suite | **Done locally** — `tests/model_benchmark.rs` (real-weight, weight-gated). Remaining: tiny fixture ONNX graphs for weight-free CI |
| Medium | Load CTC configs from metadata instead of hardcoding | **Done locally** — `config.rs` `CtcConfig::from_metadata` + `scripts/patch_ctc_onnx_metadata.py`. Remaining: same treatment for TDT (`model_tdt.rs` still assumes fixed vocab/shape); `ModelConfigJson`/`PreprocessorConfig` still not read from `config.json` at runtime |
| Medium | WebGPU EP validation (Linux dev → Windows 11 D3D12 certification) | **In progress** — `plans/WEBGPU_IMPLEMENTATION_PLAN.md`; Nemotron WebGPU parity now passes on `ort` rc.15 (Linux/Vulkan); remaining: Windows D3D12 validation |
| High | Nemotron-3-Diarization support (export, INT8, metadata-driven cache compression, streaming) | **Done locally** — `scripts/export_nemotron3_diarization.py`, `sortformer.rs`. Remaining: upstream as small PRs (export script; optional metadata keys; `StreamPost`, noting that `feed()` output now arrives after finalization), and run the low-latency presets on the 11-speaker clip |
| Medium | Benchmark Nemotron-3 fp32 on CUDA (INT8 falls back to CPU, so low-latency presets are about real-time or slower on CPU) | `tests/model_benchmark.rs` with `PARAKEET_EP=cuda` + cuDNN on `LD_LIBRARY_PATH` |
| Medium | Make `DiarizationConfig::for_num_speakers` / presets model-aware (e.g. stamp a preferred preset name into ONNX metadata) so `Sortformer::new` is tuned per export without caller knowledge | `sortformer.rs`, export scripts |
| Medium | Bound `StreamPost` memory for very long single-speaker segments (emit open segments incrementally) | `sortformer.rs` |
| Low | Investigate Nemotron-3 missed speech on many-speaker audio (not threshold-driven) | export/model side |
| Low | CoreML graph rewriting for static shapes | `execution.rs` |
| Low | Batch transcription API (currently sequential in `transcriber.rs`) | `Transcriber` trait |
| Low | Beam search / streaming support for `ArkAsr` | `src/ark_asr.rs` (currently greedy-only, fixed KV cache) |

---

## 6. Quick Reference — File Map

```
parakeet-rs/
├── Cargo.toml              # Features, examples, ort EP flags
├── src/
│   ├── lib.rs              # Public re-exports — start here
│   ├── transcriber.rs      # Transcriber trait (offline batch API)
│   ├── execution.rs        # ONNX Runtime session builder
│   ├── audio.rs            # WAV I/O, mel features, FeatureCache
│   ├── parakeet.rs         # CTC facade
│   ├── parakeet_tdt.rs     # TDT facade
│   ├── parakeet_eou.rs     # EOU streaming facade
│   ├── parakeet_unified.rs # Unified RNNT facade
│   ├── nemotron.rs         # Nemotron streaming (EN + multilingual)
│   ├── sortformer.rs       # Diarization [feature sortformer]; SessionRouter, StreamPost, feed/feed_raw
│   ├── multitalker.rs      # Multi-speaker ASR [feature multitalker]
│   ├── cohere.rs           # Cohere ASR [feature cohere]
│   ├── ark_asr.rs          # Ark ASR speech-LLM facade [feature ark-asr]
│   ├── model*.rs           # ONNX session wrappers (incl. model_ark.rs)
│   ├── decoder*.rs         # CTC / TDT greedy decoders
│   ├── decoding/           # Beam search: mod.rs (DecodingStrategy/BeamConfig) + ctc/tdt/rnnt_beam.rs
│   ├── config.rs           # PreprocessorConfig, ModelConfigJson, CtcConfig (metadata-driven)
│   └── timestamps.rs       # Token/word/sentence grouping
├── examples/               # Runnable demos (need local model dirs)
├── tests/                  # model_benchmark.rs (weight-gated WER/DER) + common/mod.rs + auto_traits.rs
├── scripts/                # NeMo → ONNX export (+ local quantize, CTC metadata patch, Nemotron-3 diarization export)
│   └── benchmark/          # run_all.sh, manifest.toml, compare_greedy_beam.py
├── plans/                  # Design docs (BEAM_SEARCH_, WEBGPU_, ASR_PERFORMANCE_IMPLEMENTATION_PLAN.md, 2026-10-26-upstream-fixes-dynamo-exports.md)
└── .github/workflows/rust.yml
```

### Model Directory Layouts (on disk, not in repo)

| Variant | Required files |
|---------|----------------|
| CTC | `model.onnx`, `model.onnx_data`, `tokenizer.json` |
| TDT | `encoder-model.onnx`, `decoder_joint-model.onnx`, `vocab.txt` (or the `.int8.onnx` variants) |
| Fluid Speech Pro (TDT) | Published INT8 ONNX from `FluidVoice-Labs/fluid-speech-pro-onnx`, loaded as TDT with no code changes (the extra `fv_insert` block is inside the encoder graph). Local dirs: `models/fluid-speech-pro-int8-onnx` (verbatim) and `models/fluid-speech-pro-clean-int8-onnx` (clean mode: symlinks that rename the `*.clean.int8.onnx` graphs to the standard names and share the verbatim `.onnx.data` files). Benchmark (CPU, 4 threads, WER %, committee / datascience / smoke): v3 INT8 greedy 15.7 / 12.6 / 3.7, beam 13.2 / 11.7 / 22.2; Fluid verbatim greedy 11.2 / 9.8 / 3.7, beam 10.4 / 9.5 / 3.7; Fluid clean greedy 5.7 / 5.9 / 0.0 (references are edited text). Fluid is about 25% slower (RTFx 5.5 vs 7.2 greedy); beam halves speed for 0.3-0.8 points, so greedy is the stamped default. Exporting from the `.nemo` file would need `fluid_speech.attach()` (strict load); `export_parakeet_tdt.py` does not do this and would silently drop `fv_insert` |
| EOU | `encoder.onnx`, `decoder_joint.onnx`, `tokenizer.json` |
| Nemotron | `encoder.onnx`, `encoder.onnx.data`, `decoder_joint.onnx`, `tokenizer.model` |
| Unified | Same layout as Nemotron |
| Multitalker | `encoder*.onnx`, `decoder_joint*.onnx`, `tokenizer.model` + Sortformer ONNX |
| Cohere Transcribe 2 (`cohere-transcribe-2.0`, `-2.0-nano`; replaced `-03-2026`) | `encoder.int8.onnx(.data)`, `decoder.int8.onnx(.data)`, `tokenizer.json` (or fp32 `encoder.onnx` / `decoder.onnx`). Local dirs: `models/cohere-transcribe-2.0-int8` (not published) and `models/cohere-transcribe-2.0-nano-int8` (published as `investguy/cohere-transcribe-2.0-nano-int8-onnx`). Tests read them via `PARAKEET_COHERE_DIR` / `PARAKEET_COHERE_NANO_DIR` |
| Sortformer | `diar_streaming_sortformer_4spk-v2*.onnx` or 8spk exports with `num_speakers` metadata |
| Nemotron-3-Diarization | `nemotron3_diar_<preset>[_int8].onnx` (single file, metadata stamped by the export script; `.nemo` + `config.json` kept alongside for re-export) |
| Ark ASR | `runtime_manifest.json`, `audio_encoder_whisper_int8.onnx`, `audio_encoder_adapter_int8.onnx`, `embedding_fp32.onnx(.data)`, `llm_kv_cpu_fp32_int8.onnx`, `tokenizer.json`, `preprocessor_config.json` (root or under `model/`) |

---

## 7. Agent Workflow Checklist

When modifying this fork:

1. **Ask: can this be upstream?** If yes, design it generically from the start (no `/home/v2/...` paths, no single-model hacks).
2. Identify the **model family** and whether the change is Rust inference, export params, or both.
3. Choose the **smallest surface area**: script-only > optional config field > new feature flag > public API change.
4. If streaming constants change, update **both** the export script header table and Rust `const` values.
5. Gate new optional backends behind **Cargo features** matching existing EP patterns.
6. Keep `src/lib.rs` re-exports aligned with public API docs in `README.md`.
7. Run `cargo build --all-features` locally if touching feature-gated modules.
8. Structure commits for clean upstream PRs: one logical change per commit, no model binaries.

**Red flags before committing:**

- Diff touches unrelated modules "while we're here"
- Default behavior changes for all users instead of opt-in config
- New constants duplicate export metadata instead of reading `config.json` / ONNX props
- Example or script assumes a specific machine layout or secret env var
