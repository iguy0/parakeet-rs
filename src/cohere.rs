//! Cohere Transcribe 2 ASR engine.
//!
//! Loads `CohereLabs/cohere-transcribe-2.0` (2B) and
//! `CohereLabs/cohere-transcribe-2.0-nano` (450M), which replace
//! `cohere-transcribe-03-2026`. RoPE FastConformer encoder + lightweight
//! Transformer decoder. Takes raw 16 kHz mono f32 audio, returns transcribed
//! text. 14 languages, set explicitly or detected by the model, and verbatim or
//! clean transcripts.
//!
//! Export either checkpoint to INT8 ONNX with
//! `scripts/export_cohere_transcribe2.py`:
//!
//! ```sh
//! python scripts/export_cohere_transcribe2.py \
//!     --model CohereLabs/cohere-transcribe-2.0 \
//!     --output-dir ./cohere-transcribe-2.0-int8
//! ```
//!
//! The model's word timestamp heads are not exported yet.

use crate::audio::{FeatureCache, extract_features_with_cache};
use crate::config::PreprocessorConfig;
use crate::error::{Error, Result};
use crate::execution::ModelConfig as ExecutionConfig;
use crate::model_cohere::{CohereModel, CrossCache, N_MELS, PastCache};
use ndarray::Axis;
use std::collections::HashMap;
use std::path::Path;
use tokenizers::Tokenizer;

// The decoder prompt, as `CohereAsrV2Processor` builds it:
//
//   [▁, <|startofcontext|>, <|startoftranscript|>, <|pnc|>,
//    <|verbatim|>/<|clean|>, <|language|>/<|unklang|>]
//
// `▁` (SentencePiece word boundary) is the model's `decoder_start_token_id`.
// `<|unklang|>` asks the model to detect the language itself.
const TOKEN_WORD_BOUNDARY: &str = "\u{2581}";
const TOKEN_STARTOFCONTEXT: &str = "<|startofcontext|>";
const TOKEN_STARTOFTRANSCRIPT: &str = "<|startoftranscript|>";
const TOKEN_PNC: &str = "<|pnc|>";
const TOKEN_VERBATIM: &str = "<|verbatim|>";
const TOKEN_CLEAN: &str = "<|clean|>";
const TOKEN_UNKLANG: &str = "<|unklang|>";
const TOKEN_ENDOFTEXT: &str = "<|endoftext|>";

/// Language code that lets the model detect the spoken language.
const AUTO_LANGUAGE: &str = "auto";

/// Hard upper bound on output tokens (`max_position_embeddings` is 4096,
/// less the prompt).
const MAX_DECODE_TOKENS_LIMIT: usize = 4090;

/// Default maximum output tokens per window, the checkpoint's
/// `generation_config.max_length`.
const DEFAULT_MAX_DECODE_TOKENS: usize = 512;

/// Longest window the vendor processor feeds the model (`max_audio_clip_s`).
/// Use [`CohereASR::transcribe_audio_long`] for longer audio.
const TRAINING_CHUNK_SECS: f32 = 35.0;

// The 14 languages the model is trained on. The tokenizer holds `<|xx|>`
// placeholders for many more.
const SUPPORTED_LANGUAGES: &[&str] = &[
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
];

/// How the transcript treats disfluencies.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CohereTranscriptMode {
    /// Keep fillers and repetitions, as spoken. The model's default.
    #[default]
    Verbatim,
    /// Leave out fillers and repetitions, which suits dictation.
    Clean,
}

struct DecoderTokens {
    decoder_start: i64,
    startofcontext: i64,
    sot: i64,
    pnc: i64,
    verbatim: i64,
    clean: i64,
    unklang: i64,
    eos: i64,
}

impl DecoderTokens {
    fn resolve(tokenizer: &Tokenizer) -> Result<Self> {
        Ok(Self {
            decoder_start: require_token(tokenizer, TOKEN_WORD_BOUNDARY)?,
            startofcontext: require_token(tokenizer, TOKEN_STARTOFCONTEXT)?,
            sot: require_token(tokenizer, TOKEN_STARTOFTRANSCRIPT)?,
            pnc: require_token(tokenizer, TOKEN_PNC)?,
            verbatim: require_token(tokenizer, TOKEN_VERBATIM)?,
            clean: require_token(tokenizer, TOKEN_CLEAN)?,
            unklang: require_token(tokenizer, TOKEN_UNKLANG)?,
            eos: require_token(tokenizer, TOKEN_ENDOFTEXT)?,
        })
    }
}

/// Values on here are mirror from `preprocessor_config.json` in the upstream HF export. they are baked
/// into the encoder's ONNX graph (feature_size=128, hop=160, etc.) and
/// are not user tunable, so we hardcode them rather than requiring the
/// file on disk. If they share onnx script, we could consider something just like we did for the sorftformer.
fn cohere_preprocessor_config() -> PreprocessorConfig {
    PreprocessorConfig {
        feature_extractor_type: "CohereAsrFeatureExtractor".to_string(),
        feature_size: N_MELS,
        hop_length: 160,
        n_fft: 512,
        padding_side: "right".to_string(),
        padding_value: 0.0,
        preemphasis: 0.97,
        processor_class: "CohereAsrProcessor".to_string(),
        return_attention_mask: true,
        sampling_rate: 16000,
        win_length: 400,
    }
}

/// Cohere Transcribe 2 ASR engine.
pub struct CohereASR {
    model: CohereModel,
    tokenizer: Tokenizer,
    /// Mel/STFT parameters (hardcoded — see [`cohere_preprocessor_config`]).
    preprocessor: PreprocessorConfig,
    /// Pre-built mel filterbank + FFT plan ->> reused across every transcribe call.
    feature_cache: FeatureCache,
    /// Map of supported ISO 639-1 language code -> language token id.
    lang_tokens: HashMap<String, i64>,
    tokens: DecoderTokens,
    /// Maximum number of tokens to generate per `transcribe_audio` call.
    /// Defaults to [`DEFAULT_MAX_DECODE_TOKENS`] (512). Capped at
    /// [`MAX_DECODE_TOKENS_LIMIT`].
    max_decode_tokens: usize,
    /// Window length used by [`Self::transcribe_audio_long`].
    /// Defaults to [`TRAINING_CHUNK_SECS`].
    max_chunk_secs: f32,
}

impl CohereASR {
    /// Load a Cohere Transcribe 2 model (2B or nano) from a directory.
    ///
    /// The directory must contain (graphs flat or under `onnx/`), as written by
    /// `scripts/export_cohere_transcribe2.py`:
    /// - `encoder.int8.onnx` or `encoder.onnx` (+ `.data`)
    /// - `decoder.int8.onnx` or `decoder.onnx` (+ `.data`)
    /// - `tokenizer.json`
    pub fn from_pretrained<P: AsRef<Path>>(
        model_dir: P,
        exec_config: Option<ExecutionConfig>,
    ) -> Result<Self> {
        let model_dir = model_dir.as_ref();
        let exec = exec_config.unwrap_or_default();

        let model = CohereModel::from_pretrained(model_dir, exec)?;

        let tokenizer_path = model_dir.join("tokenizer.json");
        if !tokenizer_path.exists() {
            return Err(Error::Config(format!(
                "Missing tokenizer.json in {}",
                model_dir.display()
            )));
        }
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| Error::Tokenizer(format!("Failed to load tokenizer.json: {e}")))?;

        let preprocessor = cohere_preprocessor_config();
        let feature_cache = FeatureCache::from_config(&preprocessor);
        let tokens = DecoderTokens::resolve(&tokenizer)?;

        let mut lang_tokens = HashMap::with_capacity(SUPPORTED_LANGUAGES.len());
        for code in SUPPORTED_LANGUAGES {
            let lit = format!("<|{code}|>");
            if let Some(id) = tokenizer.token_to_id(&lit) {
                lang_tokens.insert((*code).to_string(), id as i64);
            }
        }
        if lang_tokens.is_empty() {
            return Err(Error::Tokenizer(
                "No supported language tokens found in tokenizer.json".into(),
            ));
        }

        Ok(Self {
            model,
            tokenizer,
            preprocessor,
            feature_cache,
            lang_tokens,
            tokens,
            max_decode_tokens: DEFAULT_MAX_DECODE_TOKENS,
            max_chunk_secs: TRAINING_CHUNK_SECS,
        })
    }

    /// Longest window (in seconds) the vendor processor feeds the model.
    /// [`Self::transcribe_audio_long`] splits longer audio.
    pub fn training_chunk_secs(&self) -> f32 {
        TRAINING_CHUNK_SECS
    }

    /// Window length, in seconds, used by [`Self::transcribe_audio_long`].
    pub fn max_chunk_secs(&self) -> f32 {
        self.max_chunk_secs
    }

    /// Set the window length used by [`Self::transcribe_audio_long`].
    ///
    /// The default is [`Self::training_chunk_secs`] (35). Values that are
    /// not finite or not positive make `transcribe_audio_long` return
    /// [`Error::Config`].
    pub fn set_max_chunk_secs(&mut self, secs: f32) {
        self.max_chunk_secs = secs;
    }

    /// Current maximum number of tokens the decoder will emit per call.
    pub fn max_decode_tokens(&self) -> usize {
        self.max_decode_tokens
    }

    /// Set the maximum number of tokens the decoder will emit per call.
    /// Values above the model's hard limit are clamped.
    pub fn set_max_decode_tokens(&mut self, max: usize) {
        self.max_decode_tokens = max.clamp(1, MAX_DECODE_TOKENS_LIMIT);
    }

    /// Transcribe raw 16 kHz mono f32 audio samples in one window.
    ///
    /// `language` is an ISO 639-1 code (e.g. `"en"`, `"fr"`, `"de"`, `"ja"`),
    /// or `"auto"` to let the model detect it. Pass the code when you know it
    /// and the clip is under about 4 s. The output is always punctuated.
    ///
    /// # Long-form audio
    ///
    /// Audio past 35 s ([`Self::training_chunk_secs`]) is not guaranteed to
    /// transcribe correctly. Use [`Self::transcribe_audio_long`] for it.
    pub fn transcribe_audio(
        &mut self,
        audio: &[f32],
        language: &str,
        mode: CohereTranscriptMode,
    ) -> Result<String> {
        let lang_token = if language == AUTO_LANGUAGE {
            self.tokens.unklang
        } else {
            self.lang_tokens.get(language).copied().ok_or_else(|| {
                Error::Config(format!(
                    "Unsupported language '{}'. Supported: {:?} or '{AUTO_LANGUAGE}'",
                    language,
                    self.supported_languages()
                ))
            })?
        };
        // Per-feature normalisation needs at least two mel frames.
        if audio.len() < 2 * self.preprocessor.hop_length {
            return Ok(String::new());
        }

        // 1. Mel features: [T, N_MELS] after preemphasis + STFT + log-mel +
        //    per-feature normalisation, plus a batch axis.
        //
        // `as_standard_layout().to_owned()` is required because `insert_axis`
        // on a view may produce non-standard strides, but ort::TensorRef
        // needs C-contiguous memory.
        let mel_2d = extract_features_with_cache(
            audio.to_vec(),
            self.preprocessor.sampling_rate as u32,
            1,
            &self.preprocessor,
            &self.feature_cache,
        )?;
        let mel_3d = mel_2d.insert_axis(Axis(0)).as_standard_layout().to_owned();

        // 2. Encoder
        let cross = self.model.run_encoder(&mel_3d)?;

        // 3. Decoder prompt
        let t = &self.tokens;
        let mode_token = match mode {
            CohereTranscriptMode::Verbatim => t.verbatim,
            CohereTranscriptMode::Clean => t.clean,
        };
        let prompt = [
            t.decoder_start,
            t.startofcontext,
            t.sot,
            t.pnc,
            mode_token,
            lang_token,
        ];

        // 4. Greedy decode loop
        let token_ids = self.decode_greedy(&prompt, &cross)?;

        // 5. Detokenise (skip special tokens)
        let text = self
            .tokenizer
            .decode(
                &token_ids.iter().map(|&i| i as u32).collect::<Vec<_>>(),
                true,
            )
            .map_err(|e| Error::Tokenizer(format!("Failed to decode tokens: {e}")))?;

        Ok(text.trim().to_string())
    }

    /// Transcribe audio that may be longer than [`Self::max_chunk_secs`].
    ///
    /// Each window is at most `max_chunk_secs` (default 35). The cut is the
    /// quietest 100 ms frame in the last 5 s of the window. Chunk texts are
    /// joined with `""` for `ja` and `zh` (or, with `"auto"`, for text mostly
    /// in Chinese characters or kana), and with a single space otherwise.
    pub fn transcribe_audio_long(
        &mut self,
        audio: &[f32],
        language: &str,
        mode: CohereTranscriptMode,
    ) -> Result<String> {
        if audio.is_empty() {
            return Ok(String::new());
        }
        let sample_rate = self.preprocessor.sampling_rate as u32;
        let max_samples = chunk_sample_limit(self.max_chunk_secs, sample_rate)?;
        let ranges = chunk_ranges(audio, max_samples, sample_rate);
        let mut parts = Vec::with_capacity(ranges.len());
        for (start, end) in ranges {
            let text = self.transcribe_audio(&audio[start..end], language, mode)?;
            if !text.is_empty() {
                parts.push(text);
            }
        }
        Ok(join_chunk_texts(language, &parts))
    }

    /// Greedy autoregressive decode: the prompt first, then one token at a
    /// time against the growing self-attention cache.
    fn decode_greedy(&mut self, prompt: &[i64], cross: &CrossCache) -> Result<Vec<i64>> {
        let mut output_tokens: Vec<i64> = Vec::new();
        let (mut next_token, mut past) =
            self.model
                .run_decoder_step(prompt, PastCache::default(), cross)?;

        while next_token != self.tokens.eos {
            output_tokens.push(next_token);
            if let Some(excess) = find_decoder_loop(&output_tokens) {
                output_tokens.truncate(output_tokens.len() - excess);
                break;
            }
            if output_tokens.len() >= self.max_decode_tokens {
                break;
            }
            (next_token, past) = self.model.run_decoder_step(&[next_token], past, cross)?;
        }

        Ok(output_tokens)
    }

    /// Sorted list of supported ISO 639-1 language codes.
    pub fn supported_languages(&self) -> Vec<String> {
        let mut langs: Vec<String> = self.lang_tokens.keys().cloned().collect();
        langs.sort();
        langs
    }
}

/// Look up a special token id by literal, returning a clear error if it's
/// not present in the tokenizer vocabulary.
fn require_token(tokenizer: &Tokenizer, literal: &str) -> Result<i64> {
    tokenizer
        .token_to_id(literal)
        .map(|id| id as i64)
        .ok_or_else(|| Error::Tokenizer(format!("Tokenizer is missing required token {literal}")))
}

/// Detect a stuck decoder: the output ends in the same block of tokens three or
/// more times over at least [`LOOP_MIN_TOKENS`] tokens. Returns how many
/// trailing tokens to drop to keep one copy of the block.
///
/// A phrase said twice is left alone, since verbatim transcripts keep real
/// repetitions.
fn find_decoder_loop(tokens: &[i64]) -> Option<usize> {
    let n = tokens.len();
    for period in 1..=n / 3 {
        let repeats = LOOP_MIN_TOKENS.div_ceil(period).max(3);
        let span = repeats * period;
        if span <= n && (n - span + period..n).all(|i| tokens[i] == tokens[i - period]) {
            return Some(span - period);
        }
    }
    None
}

const LOOP_MIN_TOKENS: usize = 24;

fn chunk_sample_limit(max_chunk_secs: f32, sample_rate: u32) -> Result<usize> {
    if !max_chunk_secs.is_finite() || max_chunk_secs <= 0.0 || sample_rate == 0 {
        return Err(Error::Config(format!(
            "max_chunk_secs must be a positive finite number, got {max_chunk_secs}"
        )));
    }
    let samples = (max_chunk_secs * sample_rate as f32).round() as usize;
    if samples == 0 {
        return Err(Error::Config(
            "max_chunk_secs covers 0 samples at the configured sample rate".into(),
        ));
    }
    Ok(samples)
}

/// Half-open sample ranges covering `audio`. Every range is non-empty and
/// at most `max_samples` long. Cuts inside a window use the quietest 100 ms
/// frame in the last 5 s.
fn chunk_ranges(audio: &[f32], max_samples: usize, sample_rate: u32) -> Vec<(usize, usize)> {
    if audio.is_empty() || max_samples == 0 {
        return Vec::new();
    }
    let mut ranges = Vec::new();
    let mut offset = 0;
    while offset < audio.len() {
        let remaining = &audio[offset..];
        let mut end = crate::audio::split_at_quiet_point(remaining, max_samples, sample_rate);
        if end == 0 || end > remaining.len() {
            end = max_samples.min(remaining.len());
        }
        ranges.push((offset, offset + end));
        offset += end;
    }
    ranges
}

fn is_chinese_or_japanese(c: char) -> bool {
    matches!(c, '\u{3040}'..='\u{30ff}' | '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}')
}

fn chunk_separator(language: &str, parts: &[String]) -> &'static str {
    match language {
        "ja" | "zh" => "",
        AUTO_LANGUAGE => {
            let letters = parts
                .iter()
                .flat_map(|p| p.chars())
                .filter(|c| c.is_alphabetic());
            let (cjk, total) = letters.fold((0usize, 0usize), |(cjk, total), c| {
                (cjk + usize::from(is_chinese_or_japanese(c)), total + 1)
            });
            if 2 * cjk > total { "" } else { " " }
        }
        _ => " ",
    }
}

fn join_chunk_texts(language: &str, parts: &[String]) -> String {
    parts
        .iter()
        .filter(|part| !part.is_empty())
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join(chunk_separator(language, parts))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_supported_languages_count() {
        // Cohere Transcribe 2 is trained on 14 languages
        assert_eq!(SUPPORTED_LANGUAGES.len(), 14);
    }

    #[test]
    fn decoder_loop_needs_three_copies() {
        let phrase: Vec<i64> = (1..=10).collect();
        // A phrase said twice is real speech.
        assert_eq!(find_decoder_loop(&phrase.repeat(2)), None);
        // Three copies of a 10-token phrase: keep one.
        assert_eq!(find_decoder_loop(&phrase.repeat(3)), Some(20));
        // A short block needs enough copies to cover LOOP_MIN_TOKENS.
        assert_eq!(find_decoder_loop(&[7; 23]), None);
        assert_eq!(find_decoder_loop(&[7; 24]), Some(23));
        assert_eq!(find_decoder_loop(&[]), None);
    }

    #[test]
    fn split_chunks_cover_all_samples() {
        let sample_rate = 16_000u32;
        let max_samples = 40_000usize;
        let total = 100_000usize;
        let audio = vec![0.2f32; total];
        let ranges = chunk_ranges(&audio, max_samples, sample_rate);
        assert!(!ranges.is_empty());
        assert_eq!(ranges[0].0, 0);
        assert_eq!(ranges.last().unwrap().1, total);
        let mut cursor = 0usize;
        for (start, end) in &ranges {
            assert_eq!(*start, cursor);
            assert!(*end > *start, "empty chunk");
            assert!(end - start <= max_samples);
            cursor = *end;
        }
        let (last_start, last_end) = *ranges.last().unwrap();
        assert!(last_end > last_start);

        let short = vec![0.1f32; 100];
        let one = chunk_ranges(&short, max_samples, sample_rate);
        assert_eq!(one, vec![(0, 100)]);
        assert!(chunk_ranges(&[], max_samples, sample_rate).is_empty());
    }

    #[test]
    fn join_policy_cjk_vs_latin() {
        let parts = vec!["hello".to_string(), "world".to_string()];
        assert_eq!(join_chunk_texts("ja", &parts), "helloworld");
        assert_eq!(join_chunk_texts("zh", &parts), "helloworld");
        assert_eq!(join_chunk_texts("en", &parts), "hello world");
        assert_eq!(join_chunk_texts("auto", &parts), "hello world");
        let cjk = vec!["こんにちは".to_string(), "世界".to_string()];
        assert_eq!(join_chunk_texts("auto", &cjk), "こんにちは世界");
        assert_eq!(
            join_chunk_texts("en", &["a".to_string(), String::new(), "b".to_string()]),
            "a b"
        );
    }
}
