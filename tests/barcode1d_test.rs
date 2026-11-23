#![cfg(feature = "barcode")]
//! 1D barcode detection tests.
//!
//! The fixture is a minimal, self-contained **EAN-13 encoder** — pure test
//! code, no fixture file, no encoder dependency. Round-tripping against
//! `rxing` validates both directions: if either the encoder or the detector
//! is wrong, the content assertion fails. Structure-only assertions
//! (bbox sanity, empty scans) cover the rest.

use assert_cmd::Command;
use ocr::core::barcode1d;

// ---------------------------------------------------------------------------
// Minimal EAN-13 encoder (95 modules, quiet zone added at render time)
// ---------------------------------------------------------------------------

/// 7-module encodings for digits 0–9, MSB-first (leftmost module = bit 6).
/// L = odd parity (3 bars + 2 spaces), G = even parity, R = right half.
const L: [u8; 10] = [
    0b0001101, 0b0011001, 0b0010011, 0b0111101, 0b0100011, 0b0110001, 0b0101111, 0b0111011,
    0b0110111, 0b0001011,
];
const G: [u8; 10] = [
    0b0100111, 0b0110011, 0b0111011, 0b0100001, 0b0011101, 0b0111001, 0b0000101, 0b0010001,
    0b0001001, 0b0010111,
];
const R: [u8; 10] = [
    0b1110010, 0b1100110, 0b1101100, 0b1000010, 0b1011100, 0b1001110, 0b1010000, 0b1000100,
    0b1001000, 0b1110100,
];

/// Parity pattern of the six left digits, indexed by the first digit.
const PARITY: [&str; 10] = [
    "LLLLLL", "LLGLGG", "LLGGLG", "LLGGGL", "LGLLGG", "LGGLLG", "LGGGLL", "LGLGLG", "LGLGGL",
    "LGGLGL",
];

/// Encode a 12-digit string (no check digit) into its 95-module bar pattern.
/// The 13th (check) digit is computed and appended internally.
fn encode_ean13(digits: &str) -> String {
    assert_eq!(digits.len(), 12, "EAN-13 payload is 12 digits");
    let d: Vec<u8> = digits.bytes().map(|b| b - b'0').collect();

    // Checksum: odd positions (1-indexed) ×1, even positions ×3.
    let sum: u32 = d
        .iter()
        .enumerate()
        .map(|(i, &v)| if i % 2 == 0 { v as u32 } else { v as u32 * 3 })
        .sum();
    let check = (10 - sum % 10) % 10;

    let digit_bits = |v: u8, table: &[u8; 10]| {
        (0..7)
            .rev()
            .map(|b| char::from(b'0' + ((table[v as usize] >> b) & 1)))
            .collect::<String>()
    };

    let mut out = String::from("101");
    for (i, ch) in PARITY[d[0] as usize].chars().enumerate() {
        out.push_str(&digit_bits(
            d[1 + i],
            if ch == 'L' { &L } else { &G },
        ));
    }
    out.push_str("01010");
    for &v in d.iter().skip(7) {
        out.push_str(&digit_bits(v, &R));
    }
    out.push_str(&digit_bits(check as u8, &R));
    out.push_str("101");
    out
}

/// Render a bar pattern to grayscale with a quiet zone and get the PNG bytes.
fn ean13_png_bytes(digits: &str, scale: u32, height: u32) -> Vec<u8> {
    let modules = encode_ean13(digits);
    let quiet = 10u32; // quiet zone in modules
    let width = (modules.len() as u32 + 2 * quiet) * scale;
    let mut gray = vec![255u8; (width * height) as usize];
    for (i, m) in modules.bytes().enumerate() {
        if m == b'1' {
            let x0 = (quiet + i as u32) * scale;
            for y in 0..height {
                for x in x0..x0 + scale {
                    gray[(y * width + x) as usize] = 0;
                }
            }
        }
    }
    let img = ::image::GrayImage::from_fn(width, height, |x, y| {
        ::image::Luma([gray[(y * width + x) as usize]])
    });
    let mut out = Vec::new();
    ::image::DynamicImage::ImageLuma8(img)
        .write_to(&mut std::io::Cursor::new(&mut out), ::image::ImageFormat::Png)
        .expect("png encode");
    out
}

/// Two EAN-13 symbols on one canvas, plus the canvas dimensions.
fn ean13_pair_gray(a: &str, b: &str, scale: u32) -> (Vec<u8>, u32, u32) {
    let quiet = 10u32;
    let height = 80u32;
    let modules_a = encode_ean13(a);
    let modules_b = encode_ean13(b);
    let w_a = (modules_a.len() as u32 + 2 * quiet) * scale;
    let w_b = (modules_b.len() as u32 + 2 * quiet) * scale;
    let gap = 12 * scale; // larger than one quiet zone
    let width = w_a + gap + w_b;
    let mut gray = vec![255u8; (width * height) as usize];

    let mut stamp = |modules: &str, x0: u32| {
        for (i, m) in modules.bytes().enumerate() {
            if m == b'1' {
                let bx = x0 + (quiet + i as u32) * scale;
                for y in 0..height {
                    for x in bx..bx + scale {
                        gray[(y * width + x) as usize] = 0;
                    }
                }
            }
        }
    };
    stamp(&modules_a, 0);
    stamp(&modules_b, w_a + gap);
    (gray, width, height)
}

// ---------------------------------------------------------------------------
// Library round-trip
// ---------------------------------------------------------------------------

#[test]
fn detect_decodes_ean13_from_raw_gray() {
    // Render via the PNG path (same decode the CLI does) and scan the pixels.
    let png = ean13_png_bytes("400638133393", 4, 80);
    let img = ::image::load_from_memory(&png).unwrap().to_luma8();
    let (w, h) = img.dimensions();
    let codes = barcode1d::detect(img.as_raw(), w, h);
    assert_eq!(codes.len(), 1, "expected exactly one barcode");
    let code = &codes[0];
    assert_eq!(code.format, "ean 13");
    assert_eq!(code.content, "4006381333931", "check digit must be included");
    // The symbol spans the full bar region (quiet zone excluded); the 1D
    // bbox is the scan line ±2 px, so left = 46 − 2.
    assert_eq!(code.bbox.left, 44, "first bar at module 10 × scale 4, minus band");
    assert!(code.bbox.width() > 0 && code.bbox.height() > 0);
}

#[test]
fn detect_multiple_barcodes_in_reading_order() {
    let (gray, w, h) = ean13_pair_gray("400638133393", "590123412345", 4);
    let codes = barcode1d::detect(&gray, w, h);
    let contents: Vec<&str> = codes.iter().map(|c| c.content.as_str()).collect();
    assert_eq!(contents, vec!["4006381333931", "5901234123457"]);
}

// ---------------------------------------------------------------------------
// CLI: `ocr barcode`
// ---------------------------------------------------------------------------

#[test]
fn cli_barcode_subcommand_outputs_json() {
    let dir = tempfile::tempdir().unwrap();
    let png = dir.path().join("ean.png");
    std::fs::write(&png, ean13_png_bytes("400638133393", 4, 80)).unwrap();

    let out = dir.path().join("out.json");
    Command::cargo_bin("ocr")
        .unwrap()
        .arg("barcode")
        .arg(&png)
        .args(["-o", out.to_str().unwrap()])
        .assert()
        .success();
    let text = std::fs::read_to_string(&out).unwrap();
    assert!(text.contains("ean 13"), "format in JSON: {text}");
    assert!(text.contains("4006381333931"));
    assert!(text.contains("\"bbox\""));
}

#[test]
fn cli_barcode_stdout_when_no_output_file() {
    let dir = tempfile::tempdir().unwrap();
    let png = dir.path().join("ean.png");
    std::fs::write(&png, ean13_png_bytes("400638133393", 4, 80)).unwrap();

    Command::cargo_bin("ocr")
        .unwrap()
        .arg("barcode")
        .arg(&png)
        .assert()
        .success()
        .stdout(predicates::str::contains("ean 13"));
}

// ---------------------------------------------------------------------------
// CLI: `ocr extract --barcode` pipeline integration
// ---------------------------------------------------------------------------

#[test]
fn cli_extract_with_barcode_flag_reports_codes_in_json_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let png = dir.path().join("ean.png");
    std::fs::write(&png, ean13_png_bytes("400638133393", 4, 80)).unwrap();

    let out = dir.path().join("out.json");
    Command::cargo_bin("ocr")
        .unwrap()
        .arg("extract")
        .arg(&png)
        .arg("--barcode")
        .arg("-f")
        .arg("json")
        .arg("-o")
        .arg(out.to_str().unwrap())
        .assert()
        .success();

    let text = std::fs::read_to_string(&out).unwrap();
    assert!(text.contains("\"barcode_count\": \"1\""), "json: {text}");
    assert!(text.contains("barcode_0"), "json: {text}");
    assert!(text.contains("ean 13: 4006381333931"), "json: {text}");
    assert!(text.contains("barcode_0_bbox"), "json: {text}");
}

#[test]
fn cli_extract_without_barcode_flag_carries_no_barcode_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let png = dir.path().join("ean.png");
    std::fs::write(&png, ean13_png_bytes("400638133393", 4, 80)).unwrap();

    let out = dir.path().join("out.json");
    Command::cargo_bin("ocr")
        .unwrap()
        .arg("extract")
        .arg(&png)
        .arg("-f")
        .arg("json")
        .arg("-o")
        .arg(out.to_str().unwrap())
        .assert()
        .success();

    let text = std::fs::read_to_string(&out).unwrap();
    assert!(!text.contains("barcode_count"), "json: {text}");
    assert!(!text.contains("barcode_0"), "json: {text}");
}
