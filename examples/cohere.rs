/*
Cohere Transcribe 2 — offline multilingual transcription with
CohereLabs/cohere-transcribe-2.0 (2B) or -2.0-nano (450M).

Download the nano INT8 ONNX from
https://huggingface.co/investguy/cohere-transcribe-2.0-nano-int8-onnx
or export either checkpoint:
  python scripts/export_cohere_transcribe2.py \
    --model CohereLabs/cohere-transcribe-2.0 --output-dir ./cohere

Usage:
  cargo run --release --example cohere --features cohere -- \
    <model_dir> <audio.wav> [lang|auto] [verbatim|clean]

Examples:
  cargo run --release --example cohere --features cohere -- ./cohere audio.wav
  cargo run --release --example cohere --features cohere -- ./cohere audio.wav auto
  cargo run --release --example cohere --features cohere -- ./cohere audio.wav en clean

Languages: ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh
*/

#[cfg(feature = "cohere")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use parakeet_rs::{CohereASR, CohereTranscriptMode};
    use std::env;
    use std::time::Instant;

    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "Usage: {} <model_dir> <audio.wav> [lang|auto] [verbatim|clean]",
            args[0]
        );
        std::process::exit(1);
    }

    let model_dir = &args[1];
    let audio_path = &args[2];
    let language = args.get(3).map(String::as_str).unwrap_or("en");
    let mode = match args.get(4).map(String::as_str) {
        None | Some("verbatim") => CohereTranscriptMode::Verbatim,
        Some("clean") => CohereTranscriptMode::Clean,
        Some(other) => return Err(format!("Unknown transcript mode '{other}'").into()),
    };

    let mut reader = hound::WavReader::open(audio_path)?;
    let spec = reader.spec();
    if spec.sample_rate != 16000 {
        return Err(format!("Expected 16kHz audio, got {}Hz", spec.sample_rate).into());
    }

    let mut audio: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<Vec<_>, _>>()?,
        hound::SampleFormat::Int => reader
            .samples::<i16>()
            .map(|s| s.map(|v| v as f32 / 32768.0))
            .collect::<Result<Vec<_>, _>>()?,
    };
    if spec.channels > 1 {
        audio = audio
            .chunks(spec.channels as usize)
            .map(|c| c.iter().sum::<f32>() / spec.channels as f32)
            .collect();
    }

    let duration_secs = audio.len() as f32 / 16000.0;
    println!(
        "Audio: {:.2}s, language={}, mode={:?}",
        duration_secs, language, mode
    );

    println!("Loading Cohere model...");
    let load_start = Instant::now();
    // The library default is 4 intra-op threads; these models gain about 1.6x
    // from 8 and much less beyond that.
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(8));
    let config = parakeet_rs::ExecutionConfig::new().with_intra_threads(threads);
    let mut model = CohereASR::from_pretrained(model_dir, Some(config))?;
    println!("Loaded in {:.2}s", load_start.elapsed().as_secs_f32());

    let start = Instant::now();
    let text = model.transcribe_audio_long(&audio, language, mode)?;
    let elapsed = start.elapsed().as_secs_f32();

    println!("\n{}", text);
    println!(
        "\nTranscribed in {:.2}s (RTF {:.2}x)",
        elapsed,
        duration_secs / elapsed
    );

    Ok(())
}

#[cfg(not(feature = "cohere"))]
fn main() {
    eprintln!("Rebuild with --features cohere to run this example.");
    std::process::exit(1);
}
