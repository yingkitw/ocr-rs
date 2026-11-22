use std::path::PathBuf;

use anyhow::{anyhow, Result};
use tracing::info;

use super::helpers::write_output;

/// Detect and decode all QR codes in an image.
///
/// Runs on the raw grayscale pixels (no preprocessing/binarization) — `rqrr`
/// binarizes adaptively itself. Output is a JSON array; an image without QR
/// codes prints `[]`.
pub async fn handle_qr(image_path: PathBuf, output: Option<PathBuf>) -> Result<()> {
    info!("Detecting QR codes in: {:?}", image_path);

    let image_data = tokio::fs::read(&image_path).await?;
    let gray = ::image::load_from_memory(&image_data)
        .map_err(|e| anyhow!("failed to decode image: {}", e))?
        .to_luma8();
    let (width, height) = gray.dimensions();

    let codes = ocr::core::qr::detect(gray.as_raw(), width, height);

    let json = serde_json::to_string_pretty(&codes)?;
    write_output(&json, output)
}
