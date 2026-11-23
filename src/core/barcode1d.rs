//! 1D barcode detection and decoding over raw grayscale pixels.
//!
//! Requires the `barcode` feature. Decoding is delegated to `rxing` — a
//! pure-Rust ZXing port — built with `default-features = false` and only the
//! `oned` decoders enabled, so it operates on a plain `[u8]` luminance buffer
//! and pulls no extra version of the `image` crate.
//!
//! Detection runs on the *raw* grayscale pixels (0 = black, 255 = white),
//! like the QR path (`core::qr`) — `rxing` performs its own hybrid
//! binarization internally and is calibrated for undistorted camera-style
//! captures.
//!
//! Only 1D symbologies are enabled: EAN-13/8, UPC-A/E, Code-39/93/128,
//! Codabar and ITF. The QR reader built into `rxing` is deliberately left
//! uncompiled — QR detection stays with `core::qr`/`rqrr` (see MEMORY §20).

use crate::core::text::BoundingBox;
use rxing::{
    common::HybridBinarizer,
    multi::{GenericMultipleBarcodeReader, MultipleBarcodeReader},
    BarcodeFormat, BinaryBitmap, DecodeHints, Luma8LuminanceSource, MultiUseMultiFormatReader,
};
use serde::{Deserialize, Serialize};

/// The 1D symbologies this detector decodes (documented invoice/receipt set).
pub const SUPPORTED_1D_FORMATS: [BarcodeFormat; 9] = [
    BarcodeFormat::EAN_13,
    BarcodeFormat::EAN_8,
    BarcodeFormat::UPC_A,
    BarcodeFormat::UPC_E,
    BarcodeFormat::CODE_39,
    BarcodeFormat::CODE_93,
    BarcodeFormat::CODE_128,
    BarcodeFormat::CODABAR,
    BarcodeFormat::ITF,
];

/// A 1D barcode detected in an image.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Barcode1D {
    /// Decoded payload as UTF-8 (digits for EAN/UPC incl. check digit,
    /// ASCII for Code-39/93/128).
    pub content: String,
    /// Symbology name as reported by `rxing` (`"ean 13"`, `"code 128"`, …).
    pub format: String,
    /// Bounding box in image coordinates (top-left origin). 1D readers
    /// report the scan line through the symbol, not its full height — the
    /// box is that line expanded by a 2 px band.
    pub bbox: BoundingBox,
}

/// Detect and decode all 1D barcodes in a raw grayscale buffer.
///
/// Returns detections in reading order (top-to-bottom, left-to-right).
/// Unlocatable/undecodable candidates are silently skipped — false
/// positives on graphics-heavy pages must not abort the scan.
///
/// ```no_run
/// # use ocr::core::barcode1d;
/// let gray = vec![255u8; 100 * 100];
/// let codes = barcode1d::detect(&gray, 100, 100);
/// assert!(codes.is_empty());
/// ```
pub fn detect(gray: &[u8], width: u32, height: u32) -> Vec<Barcode1D> {
    if gray.len() < (width as usize) * (height as usize) || width == 0 || height == 0 {
        return Vec::new();
    }

    let Ok(source) = Luma8LuminanceSource::new(gray.to_vec(), width, height) else {
        return Vec::new();
    };
    let mut bitmap = BinaryBitmap::new(HybridBinarizer::new(source));

    let hints = DecodeHints {
        PossibleFormats: Some(SUPPORTED_1D_FORMATS.into()),
        // Match the rxing helper setup (`helpers::detect_*`): try harder on the
        // multi scan so rotated/sparse codes are still found.
        TryHarder: Some(true),
        ..Default::default()
    };

    let mut scanner = GenericMultipleBarcodeReader::new(MultiUseMultiFormatReader::default());
    let Ok(results) = scanner.decode_multiple_with_hints(&mut bitmap, &hints) else {
        return Vec::new();
    };

    let mut out: Vec<Barcode1D> = results
        .iter()
        .filter_map(|r| {
            let bbox = bounds_from_points(r.getPoints(), width, height)?;
            Some(Barcode1D {
                content: r.getText().to_string(),
                format: r.getBarcodeFormat().to_string(),
                bbox,
            })
        })
        .collect();
    out.sort_by_key(|a| (a.bbox.top, a.bbox.left));
    out
}

/// Convert the detected corner points into an axis-aligned `BoundingBox`,
/// clamped to the image.
///
/// 1D readers report the two scan-line **endpoints** (same y, different x) —
/// the symbol's height is not encoded in the result. The box is therefore the
/// endpoints expanded by a 2 px band on every side, which still meaningfully
/// bounds the symbol (rules out wild localizations) without pretending to
/// know its thickness. Returns `None` for empty point sets.
fn bounds_from_points(points: &[rxing::Point], width: u32, height: u32) -> Option<BoundingBox> {
    if points.is_empty() {
        return None;
    }
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for p in points {
        min_x = min_x.min(p.x);
        min_y = min_y.min(p.y);
        max_x = max_x.max(p.x);
        max_y = max_y.max(p.y);
    }

    // Expand to a 2 px band (1D endpoints have zero thickness by construction).
    const BAND: f32 = 2.0;
    let clamp = |v: f32, hi: u32| v.round().clamp(0.0, hi as f32) as u32;
    Some(BoundingBox::new(
        clamp(min_x - BAND, width.saturating_sub(1)),
        clamp(min_y - BAND, height.saturating_sub(1)),
        clamp(max_x + BAND, width.saturating_sub(1)),
        clamp(max_y + BAND, height.saturating_sub(1)),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_detect_empty_image_returns_empty() {
        let gray = vec![255u8; 120 * 120];
        assert!(detect(&gray, 120, 120).is_empty());
    }

    #[test]
    fn test_detect_rejects_short_buffer() {
        assert!(detect(&[255u8], 100, 100).is_empty());
    }

    #[test]
    fn test_supported_formats_are_all_1d() {
        for f in SUPPORTED_1D_FORMATS {
            assert!(!matches!(f, BarcodeFormat::QR_CODE));
        }
    }
}
