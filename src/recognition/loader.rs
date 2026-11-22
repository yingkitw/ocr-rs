//! Model loading from binary blobs (file or embedded bytes).
//!
//! Bundled models live in `models/*.bin` and are embedded at compile time via
//! `include_bytes!`. To replace a bundled model, drop a new file with the same
//! name in `models/` and rebuild.

use crate::lang::dictionary::Dictionary;
use crate::recognition::archive;
use crate::recognition::crnn::CrnnModel;
use crate::recognition::model_format;
use crate::utils::{OcrError, Result};

/// Extract the CRNN model and optional dictionary from raw bytes
/// (either an `OCRB` bundle or a bare `OCR1` model, dispatched on magic).
/// `None` dictionary = no dictionary component present (bare models, or a
/// bundle without one) — callers fall back to the built-in language lists.
pub fn load_language_data_from_any_bytes(
    bytes: &[u8],
) -> Result<(CrnnModel, Option<Dictionary>)> {
    if bytes.len() >= 4 && &bytes[0..4] == archive::MAGIC {
        let bundle = archive::Archive::read(bytes)?;
        let model = bundle.crnn_model_bytes().ok_or_else(|| {
            OcrError::Configuration("bundle contains no CRNN model component".into())
        })?;
        let dictionary = if bundle.component(archive::KIND_DICTIONARY).is_some() {
            Some(bundle.to_dictionary())
        } else {
            None
        };
        Ok((load_from_bytes(model)?, dictionary))
    } else {
        Ok((load_from_bytes(bytes)?, None))
    }
}

/// `load_language_data_from_any_bytes` for a file path.
pub fn load_language_data_from_any_path(
    path: &std::path::Path,
) -> Result<(CrnnModel, Option<Dictionary>)> {
    let bytes = std::fs::read(path).map_err(|e| {
        OcrError::Configuration(format!("failed to read model at {path:?}: {e}"))
    })?;
    load_language_data_from_any_bytes(&bytes)
}

/// Load a CRNN model from raw bytes (the binary format defined in
/// `model_format`).
pub fn load_from_bytes(bytes: &[u8]) -> Result<CrnnModel> {
    model_format::read_model(bytes)
}

/// Load a CRNN model from a file path.
pub fn load_from_path(path: &std::path::Path) -> Result<CrnnModel> {
    let bytes = std::fs::read(path).map_err(|e| {
        OcrError::Configuration(format!("failed to read model at {path:?}: {e}"))
    })?;
    load_from_bytes(&bytes)
}

/// The bundled English/Latin CRNN model.
///
/// This is the v0.2.0 trained model, embedded at compile time from
/// `models/crnn-en.bin`. To regenerate it, run
/// `cargo run --release --example train_pure_rust -- --output models/crnn-en.bin`
/// and rebuild the crate. (`ocr train` writes checkpoints to a checkpoint
/// directory; it does not write the bundle directly.)
pub const BUNDLED_MODEL_BYTES: &[u8] = include_bytes!("../../models/crnn-en.bin");

/// Load the bundled English/Latin model.
pub fn load_bundled() -> Result<CrnnModel> {
    load_from_bytes(BUNDLED_MODEL_BYTES)
}
