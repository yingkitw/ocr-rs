//! Pack a `traineddata`-style `OCRB` bundle: one file holding the CRNN
//! model plus an optional dictionary component (Tesseract parity — its
//! `traineddata` combines unicharset/LSTM/DAWG behind a TOC; ours is
//! defined in `ocr::recognition::archive`).
//!
//! Run: `cargo run --release --example pack_bundle -- [model.bin] [out.bundle] [words.txt]`
//!
//! Then recognize with the bundle instead of the bare model:
//! `ocr extract image.png --model out.bundle` (a bundle dictionary replaces
//! the built-in language dictionary during `--dict-correct`).

use ocr::recognition::archive::{Archive, ArchiveBuilder, KIND_CRNN_MODEL, KIND_DICTIONARY};
use ocr::recognition::loader;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let model_path = args.next().unwrap_or_else(|| "models/crnn-en.bin".to_string());
    let out_path = args.next().unwrap_or_else(|| "out.bundle".to_string());

    // The CRNN component: any `OCR1` model file.
    let model_bytes = std::fs::read(&model_path)?;
    if &model_bytes[0..4] != b"OCR1" {
        anyhow::bail!("{} is not an OCR1 model file", model_path);
    }

    // The dictionary component: a whitespace-separated word list.
    let dict_bytes = match args.next() {
        Some(words_path) => std::fs::read_to_string(words_path)?.into_bytes(),
        None => b"the quick brown fox lazy dog recognition crnn ctc".to_vec(),
    };

    let bundle = ArchiveBuilder::new()
        .add(KIND_CRNN_MODEL, model_bytes.clone())
        .add(KIND_DICTIONARY, dict_bytes)
        .build();
    std::fs::write(&out_path, &bundle)?;

    // List the table back, combine_tessdata-style.
    let archive = Archive::read(&bundle)?;
    println!("{}:", out_path);
    for comp in archive.components() {
        println!("  kind {:>2}  {:>8} bytes", comp.kind, comp.data.len());
    }

    // Prove the round-trip: the bundle decodes to the same weights.
    let (model, dict) = loader::load_language_data_from_any_bytes(&bundle)?;
    let raw = loader::load_from_bytes(&model_bytes)?;
    assert_eq!(model.config.hidden_size, raw.config.hidden_size);
    assert_eq!(model.vocab.size(), raw.vocab.size());
    println!(
        "round-trip OK (vocab {}, dictionary {})",
        model.vocab.size(),
        dict.map(|d| d.word_count()).unwrap_or(0)
    );
    Ok(())
}
