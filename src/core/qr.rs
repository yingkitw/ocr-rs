//! QR code detection and decoding over raw grayscale pixels.
//!
//! Requires the `barcode` feature. The only dependency is `rqrr` with
//! `default-features = false` — its core works on a plain `[u8]` luminance
//! buffer, so no extra version of the `image` crate is pulled in.
//!
//! Detection runs on the *raw* grayscale pixels (0 = black, 255 = white),
//! like the layout API — not on preprocessed or binarized output, because
//! `rqrr` performs its own adaptive binarization and is calibrated for
//! undistorted camera-style captures.

use crate::core::text::BoundingBox;
use serde::{Deserialize, Serialize};

/// A QR code detected in an image.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QrCode {
    /// Decoded payload as UTF-8.
    pub content: String,
    /// QR symbol version (1–40). Version 1 is a 21×21 module symbol.
    pub version: u32,
    /// Error-correction level indicator as encoded in the format info
    /// (0=H, 1=L, 2=M, 3=Q).
    pub ecc_level: u16,
    /// Mask pattern applied to the symbol, 0–7.
    pub mask: u16,
    /// Bounding box in image coordinates (top-left origin).
    pub bbox: BoundingBox,
}

/// Detect and decode all QR codes in a raw grayscale buffer.
///
/// Returns detections in reading order (top-to-bottom, left-to-right).
/// Grids whose payload fails to decode (e.g. false positives on
/// printer-style graphics) are silently skipped.
///
/// ```no_run
/// # use ocr::core::qr;
/// let gray = vec![255u8; 100 * 100];
/// let codes = qr::detect(&gray, 100, 100);
/// assert!(codes.is_empty());
/// ```
pub fn detect(gray: &[u8], width: u32, height: u32) -> Vec<QrCode> {
    if gray.len() < (width as usize) * (height as usize) {
        return Vec::new();
    }

    let mut prepared = rqrr::PreparedImage::prepare_from_greyscale(
        width as usize,
        height as usize,
        |x, y| gray[y * width as usize + x],
    );

    let mut out = Vec::new();
    for grid in prepared.detect_grids() {
        let Ok((meta, content)) = grid.decode() else {
            continue;
        };
        let Some(bbox) = bounds_from_corners(&grid.bounds, width, height) else {
            continue;
        };
        out.push(QrCode {
            content,
            version: meta.version.0 as u32,
            ecc_level: meta.ecc_level,
            mask: meta.mask,
            bbox,
        });
    }
    out.sort_by(|a, b| {
        (a.bbox.top, a.bbox.left).cmp(&(b.bbox.top, b.bbox.left))
    });
    out
}

/// Convert the four detected corners (top-left, top-right, bottom-right,
/// bottom-left) into an axis-aligned `BoundingBox`, clamped to the image.
/// Returns `None` for degenerate/empty boxes.
fn bounds_from_corners(bounds: &[rqrr::Point; 4], width: u32, height: u32) -> Option<BoundingBox> {
    let xs: Vec<i32> = bounds.iter().map(|p| p.x).collect();
    let ys: Vec<i32> = bounds.iter().map(|p| p.y).collect();
    let min_x = *xs.iter().min()?;
    let min_y = *ys.iter().min()?;
    let max_x = *xs.iter().max()?;
    let max_y = *ys.iter().max()?;
    if min_x >= max_x || min_y >= max_y {
        return None;
    }

    let clamp = |v: i32, hi: u32| v.clamp(0, hi as i32) as u32;
    Some(BoundingBox::new(
        clamp(min_x, width.saturating_sub(1)),
        clamp(min_y, height.saturating_sub(1)),
        clamp(max_x, width.saturating_sub(1)),
        clamp(max_y, height.saturating_sub(1)),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_detect_empty_image_returns_empty() {
        let gray = vec![255u8; 120 * 120];
        let codes = detect(&gray, 120, 120);
        assert!(codes.is_empty());
    }

    #[test]
    fn test_detect_rejects_short_buffer() {
        let codes = detect(&[255u8], 100, 100);
        assert!(codes.is_empty());
    }
}
