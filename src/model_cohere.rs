//! ONNX sessions for Cohere Transcribe 2, as produced by
//! `scripts/export_cohere_transcribe2.py`.
//!
//! The encoder turns log-mel features into the cross-attention keys and values;
//! the decoder takes those plus its own self-attention cache. Both caches stay
//! ONNX Runtime values from one run to the next, so no step copies them.

use crate::error::{Error, Result};
use crate::execution::ModelConfig as ExecutionConfig;
use ndarray::{Array2, Array3, Array4};
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, TensorRef, ValueType};
use std::borrow::Cow;
use std::path::{Path, PathBuf};

pub(crate) const N_MELS: usize = 128;

/// Graph filenames in order of preference, flat or under `onnx/`.
pub(crate) const ENCODER_CANDIDATES: &[&str] = &[
    "encoder.int8.onnx",
    "onnx/encoder.int8.onnx",
    "encoder.onnx",
    "onnx/encoder.onnx",
];
pub(crate) const DECODER_CANDIDATES: &[&str] = &[
    "decoder.int8.onnx",
    "onnx/decoder.int8.onnx",
    "decoder.onnx",
    "onnx/decoder.onnx",
];

/// `{prefix}.{i}.{key|value}` for `n_layers` layers, the order the graphs use.
fn cache_names(prefix: &str, n_layers: usize) -> Vec<String> {
    (0..n_layers)
        .flat_map(|i| ["key", "value"].map(|kind| format!("{prefix}.{i}.{kind}")))
        .collect()
}

/// Cross-attention keys and values for one encoded clip.
pub(crate) struct CrossCache(Vec<DynValue>);

/// Self-attention keys and values. Empty before the prompt has been run.
#[derive(Default)]
pub(crate) struct PastCache(Vec<DynValue>);

pub(crate) struct CohereModel {
    encoder: Session,
    decoder: Session,
    cross_names: Vec<String>,
    past_names: Vec<String>,
    present_names: Vec<String>,
    num_kv_heads: usize,
    head_dim: usize,
}

impl CohereModel {
    pub(crate) fn from_pretrained<P: AsRef<Path>>(
        model_dir: P,
        exec_config: ExecutionConfig,
    ) -> Result<Self> {
        let model_dir = model_dir.as_ref();
        let encoder_path = find_file(model_dir, ENCODER_CANDIDATES)?;
        let decoder_path = find_file(model_dir, DECODER_CANDIDATES)?;
        let encoder = exec_config.build_session(&encoder_path)?;
        let decoder = exec_config.build_session(&decoder_path)?;

        let num_layers = decoder
            .inputs()
            .iter()
            .filter(|i| i.name().starts_with("past.") && i.name().ends_with(".key"))
            .count();
        let (num_kv_heads, head_dim) = decoder
            .inputs()
            .iter()
            .find(|i| i.name() == "past.0.key")
            .and_then(|i| match i.dtype() {
                ValueType::Tensor { shape, .. } if shape.len() == 4 => Some((shape[1], shape[3])),
                _ => None,
            })
            .filter(|&(heads, dim)| heads > 0 && dim > 0)
            .ok_or_else(|| {
                Error::Model(format!(
                    "{} is not a Cohere Transcribe 2 decoder (no 4-D past.0.key input); \
                     export it with scripts/export_cohere_transcribe2.py",
                    decoder_path.display()
                ))
            })?;

        Ok(Self {
            encoder,
            decoder,
            cross_names: cache_names("cross", num_layers),
            past_names: cache_names("past", num_layers),
            present_names: cache_names("present", num_layers),
            num_kv_heads: num_kv_heads as usize,
            head_dim: head_dim as usize,
        })
    }

    /// Run the encoder on log-mel features with shape `[1, T, N_MELS]`.
    pub(crate) fn run_encoder(&mut self, input_features: &Array3<f32>) -> Result<CrossCache> {
        let features = TensorRef::<f32>::from_array_view(input_features.view())?;
        let mut outputs = self
            .encoder
            .run(ort::inputs!("input_features" => features))?;
        let cross = self
            .cross_names
            .iter()
            .map(|name| take(&mut outputs, name))
            .collect::<Result<Vec<_>>>()?;
        Ok(CrossCache(cross))
    }

    /// Run the decoder on `tokens` (the prompt, then one token at a time).
    /// Returns the most likely next token and the extended cache.
    pub(crate) fn run_decoder_step(
        &mut self,
        tokens: &[i64],
        past: PastCache,
        cross: &CrossCache,
    ) -> Result<(i64, PastCache)> {
        let input_ids = Array2::from_shape_vec((1, tokens.len()), tokens.to_vec())
            .map_err(|e| Error::Model(format!("input_ids shape error: {e}")))?;
        let empty = Array4::<f32>::zeros((1, self.num_kv_heads, 0, self.head_dim));

        let mut feeds: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
            Vec::with_capacity(1 + self.past_names.len() + self.cross_names.len());
        feeds.push((
            Cow::Borrowed("input_ids"),
            TensorRef::<i64>::from_array_view(input_ids.view())?.into(),
        ));
        for (i, name) in self.past_names.iter().enumerate() {
            let value: SessionInputValue<'_> = match past.0.get(i) {
                Some(value) => value.into(),
                None => TensorRef::<f32>::from_array_view(empty.view())?.into(),
            };
            feeds.push((Cow::Borrowed(name.as_str()), value));
        }
        for (name, value) in self.cross_names.iter().zip(&cross.0) {
            feeds.push((Cow::Borrowed(name.as_str()), value.into()));
        }

        let mut outputs = self.decoder.run(feeds)?;
        let (_, logits) = outputs["logits"]
            .try_extract_tensor::<f32>()
            .map_err(|e| Error::Model(format!("Failed to extract logits: {e}")))?;
        let next = crate::tensor_utils::argmax_f32(logits).0 as i64;
        let present = self
            .present_names
            .iter()
            .map(|name| take(&mut outputs, name))
            .collect::<Result<Vec<_>>>()?;
        Ok((next, PastCache(present)))
    }
}

fn take(outputs: &mut ort::session::SessionOutputs, name: &str) -> Result<DynValue> {
    outputs
        .remove(name)
        .ok_or_else(|| Error::Model(format!("Missing model output {name}")))
}

fn find_file(dir: &Path, candidates: &[&str]) -> Result<PathBuf> {
    candidates
        .iter()
        .map(|name| dir.join(name))
        .find(|path| path.is_file())
        .ok_or_else(|| Error::Config(format!("None of {candidates:?} found in {}", dir.display())))
}

#[cfg(test)]
mod tests {
    use super::cache_names;

    #[test]
    fn cache_names_follow_graph_order() {
        assert_eq!(
            cache_names("past", 2),
            ["past.0.key", "past.0.value", "past.1.key", "past.1.value"]
        );
        assert!(cache_names("cross", 0).is_empty());
    }
}
