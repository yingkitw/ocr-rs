#![cfg(feature = "barcode")]
//! QR-code detection tests.
//!
//! The fixture is a minimal, self-contained QR **Version 1** (ECC level L,
//! mask 0, byte mode) encoder — pure test code, no fixture file, no encoder
//! dependency. Round-tripping against `rqrr` validates both directions:
//! if either the encoder or the detector is wrong, the content assertion
//! fails. Structure-only assertions (bbox area, empty-scan) cover the rest.

use assert_cmd::Command;
use ocr::core::qr;

// ---------------------------------------------------------------------------
// Minimal QR v1-L encoder (byte mode, mask 0)
// ---------------------------------------------------------------------------

/// MSB-first bit writer.
struct BitWriter {
    bits: Vec<bool>,
}

impl BitWriter {
    fn push(&mut self, value: u32, n: u32) {
        for i in (0..n).rev() {
            self.bits.push(((value >> i) & 1) == 1);
        }
    }
    fn to_bytes(&self) -> Vec<u8> {
        let mut bits = self.bits.clone();
        while !bits.len().is_multiple_of(8) {
            bits.push(false);
        }
        bits.chunks(8)
            .map(|c| c.iter().fold(0u8, |acc, &b| (acc << 1) | b as u8))
            .collect()
    }
}

/// GF(256) with the QR primitive polynomial 0x11d.
struct Gf {
    exp: Vec<u16>,
    log: Vec<u16>,
}

impl Gf {
    fn new() -> Self {
        let mut exp = vec![0u16; 512];
        let mut log = vec![0u16; 256];
        let mut x: u16 = 1;
        for i in 0..255 {
            exp[i] = x;
            log[x as usize] = i as u16;
            x <<= 1;
            if x & 0x100 != 0 {
                x ^= 0x11d;
            }
        }
        for i in 255..512 {
            exp[i] = exp[i - 255];
        }
        Gf { exp, log }
    }
    fn mul(&self, a: u8, b: u8) -> u8 {
        if a == 0 || b == 0 {
            return 0;
        }
        self.exp[self.log[a as usize] as usize + self.log[b as usize] as usize] as u8
    }
}

/// Reed–Solomon ECC codewords (v1-L: 7 codewords over 19 data codewords).
fn rs_ecc(data: &[u8], n_ecc: usize) -> Vec<u8> {
    let gf = Gf::new();
    // Generator coefficients, highest power first: prod_{i<n_ecc} (x + α^i).
    // (`gen` is a reserved keyword since edition 2024, hence `divisor`.)
    let mut divisor: Vec<u8> = vec![1];
    for i in 0..n_ecc {
        let root = gf.exp[i] as u8;
        let mut next = vec![0u8; divisor.len() + 1];
        for (j, &c) in divisor.iter().enumerate() {
            next[j] ^= c;
            next[j + 1] ^= gf.mul(c, root);
        }
        divisor = next;
    }
    // Remainder of data·x^{n_ecc} ÷ divisor.
    let mut rem = vec![0u8; n_ecc];
    for &b in data {
        let factor = b ^ rem[0];
        rem.remove(0);
        rem.push(0);
        for (i, &g) in divisor.iter().skip(1).enumerate() {
            rem[i] ^= gf.mul(g, factor);
        }
    }
    rem
}

/// Data codewords (19 bytes for v1-L): byte mode + count + payload + terminator + pads.
fn data_codewords(text: &str) -> Vec<u8> {
    let bytes = text.as_bytes();
    assert!(bytes.len() <= 17, "v1-L byte capacity is 17");
    let mut bits = BitWriter { bits: Vec::new() };
    bits.push(0b0100, 4); // byte mode
    bits.push(bytes.len() as u32, 8); // char count
    for &b in bytes {
        bits.push(b as u32, 8);
    }
    bits.push(0, 4); // terminator
    while !bits.bits.len().is_multiple_of(8) {
        bits.push(0, 1);
    }
    let mut data = bits.to_bytes();
    let mut pad = 0;
    while data.len() < 19 {
        data.push(if pad % 2 == 0 { 0xEC } else { 0x11 });
        pad += 1;
    }
    data
}

/// Format information: 15 bits (5-bit data, BCH-corrected, masked), L + mask 0.
fn format_bits() -> u16 {
    let data = 0b01_000u16; // ecc level L (0b01) | mask 0 (0b000)
    let mut rem = data;
    for _ in 0..10 {
        rem = (rem << 1) ^ (((rem >> 9) & 1) * 0x537);
    }
    ((data << 10) | (rem & 0x3FF)) ^ 0x5412
}

/// Draw the QR symbol (21×21 boolean modules). Function patterns first,
/// then data codewords zigzag, then mask 0 over non-function modules.
fn draw_v1(text: &str) -> Vec<Vec<bool>> {
    let size = 21usize;
    let data = data_codewords(text);
    let mut words = data.clone();
    words.extend(rs_ecc(&data, 7));
    assert_eq!(words.len(), 26);

    let mut modules = vec![vec![false; size]; size];
    let mut is_function = vec![vec![false; size]; size];

    let mut set = |x: usize, y: usize, dark: bool, mark_fn: bool| {
        modules[y][x] = dark;
        if mark_fn {
            is_function[y][x] = true;
        }
    };

    // Timing patterns — drawn BEFORE the finder blobs so the finders'
    // 9×9 fills take precedence at the crossings (the spec's finder ring
    // must not be overwritten by the alternating timing modules).
    for i in 0..size {
        set(i, 6, i % 2 == 0, true);
        set(6, i, i % 2 == 0, true);
    }

    // Finders + separators: 9×9 blobs around the three corners (Chebyshev
    // distance: dark at 0,1,3 / light at 2,4).
    let centers = [(3, 3), (size - 4, 3), (3, size - 4)];
    for (cx, cy) in centers {
        for dy in -4i32..=4 {
            for dx in -4i32..=4 {
                let x = cx as i32 + dx;
                let y = cy as i32 + dy;
                if (0..size as i32).contains(&x) && (0..size as i32).contains(&y) {
                    let dist = dx.abs().max(dy.abs());
                    set(x as usize, y as usize, dist != 2 && dist != 4, true);
                }
            }
        }
    }

    // Dark module.
    set(8, size - 8, true, true);

    // Format info (two copies, bit i = LSB i of the masked 15-bit value).
    let fbits = format_bits();
    for i in 0..=5 {
        set(8, i, (fbits >> i) & 1 == 1, true);
    }
    for (i, (x, y)) in [(8usize, 7usize), (8, 8), (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8)]
        .iter()
        .enumerate()
    {
        set(*x, *y, (fbits >> (i + 6)) & 1 == 1, true);
    }
    for i in 0..8 {
        set(size - 1 - i, 8, (fbits >> i) & 1 == 1, true);
    }
    for i in 8..15 {
        set(8, size - 15 + i, (fbits >> i) & 1 == 1, true);
    }

    // Data codewords in the zigzag pattern (skip function modules).
    let mut bit_idx = 0usize;
    let mut right = size as i32 - 1;
    while right >= 1 {
        let mut r = right;
        if r == 6 {
            r = 5;
        }
        for vert in 0..size {
            for j in 0..2usize {
                let x = (r - j as i32) as usize;
                let upward = ((r + 1) & 2) == 0;
                let y = if upward { size - 1 - vert } else { vert };
                if !is_function[y][x] && bit_idx < words.len() * 8 {
                    let word = words[bit_idx >> 3];
                    let dark = (word >> (7 - (bit_idx & 7))) & 1 == 1;
                    modules[y][x] = dark;
                    bit_idx += 1;
                }
            }
        }
        right -= 2;
    }
    assert_eq!(bit_idx, words.len() * 8, "all codeword bits must fit");

    // Mask 0 over all non-function modules (invert iff (x+y) even).
    for y in 0..size {
        for x in 0..size {
            if !is_function[y][x] && (x + y) % 2 == 0 {
                modules[y][x] = !modules[y][x];
            }
        }
    }
    modules
}

/// Render the symbol to a grayscale buffer (0 = black, 255 = white) with a
/// 4-module quiet zone at `scale` pixels per module.
fn render_gray(symbol: &[Vec<bool>], scale: usize, quiet: usize) -> (Vec<u8>, u32, u32) {
    let n = symbol.len();
    let total = (n + 2 * quiet) * scale;
    let mut gray = vec![255u8; total * total];
    for (y, row) in symbol.iter().enumerate() {
        for (x, &dark) in row.iter().enumerate() {
            if dark {
                let x0 = (x + quiet) * scale;
                let y0 = (y + quiet) * scale;
                for py in y0..y0 + scale {
                    for px in x0..x0 + scale {
                        gray[py * total + px] = 0;
                    }
                }
            }
        }
    }
    (gray, total as u32, total as u32)
}

/// Encode `text` into a QR v1-L PNG in memory (`image` crate is a direct dep).
fn qr_png_bytes(text: &str) -> Vec<u8> {
    let (gray, w, h) = render_gray(&draw_v1(text), 8, 4);
    let img = ::image::GrayImage::from_fn(w, h, |x, y| {
        ::image::Luma([gray[(y as usize) * w as usize + x as usize]])
    });
    let mut out = Vec::new();
    ::image::DynamicImage::ImageLuma8(img)
        .write_to(&mut std::io::Cursor::new(&mut out), ::image::ImageFormat::Png)
        .expect("png encode");
    out
}

// ---------------------------------------------------------------------------
// Library round-trip
// ---------------------------------------------------------------------------

#[test]
fn detect_decodes_v1_l_qr_from_raw_gray() {
    let text = "HELLO OCR 123";
    let (gray, w, h) = render_gray(&draw_v1(text), 8, 4);
    let codes = qr::detect(&gray, w, h);
    assert_eq!(codes.len(), 1, "expected exactly one QR code");
    let code = &codes[0];
    assert_eq!(code.content, text);
    assert_eq!(code.version, 1);
    assert_eq!(code.mask, 0);
    assert_eq!(code.ecc_level, 1, "raw format-info indicator for level L");

    // bbox must enclose the 21×21 symbol with the 4-module quiet zone
    // (rqrr's corner estimate may overshoot by ~1 module — allow that)
    let m = 4u32 * 8; // quiet zone in pixels
    let s = 21u32 * 8; // symbol in pixels
    assert!(code.bbox.left + 2 >= m, "left edge too small: {}", code.bbox.left);
    assert!(
        code.bbox.right <= m + s + 8 && code.bbox.bottom <= m + s + 8,
        "bbox overshoots the symbol: {:?}",
        code.bbox
    );
    assert!(code.bbox.width() > 0 && code.bbox.height() > 0);
}

#[test]
fn detect_returns_empty_for_qrless_image() {
    let codes = qr::detect(&[255u8; 200 * 200], 200, 200);
    assert!(codes.is_empty());
}

#[test]
fn detect_multiple_qr_codes_reported_in_reading_order() {
    // Two v1 symbols side by side; reading order = top-to-bottom, left-to-right.
    let (a, aw, h) = render_gray(&draw_v1("ONE"), 8, 4);
    let (b, bw, _) = render_gray(&draw_v1("TWO"), 8, 4);
    let (aw, bw) = (aw as usize, bw as usize);
    let gap = 8 * 8; // gap between the two quiet zones
    let pitch = aw + gap + bw;
    let mut gray = vec![255u8; pitch * h as usize];
    for y in 0..h as usize {
        gray[y * pitch..y * pitch + aw].copy_from_slice(&a[y * aw..(y + 1) * aw]);
        gray[y * pitch + aw + gap..y * pitch + pitch].copy_from_slice(&b[y * bw..(y + 1) * bw]);
    }
    let codes = qr::detect(&gray, pitch as u32, h);
    let contents: Vec<&str> = codes.iter().map(|c| c.content.as_str()).collect();
    assert_eq!(contents, vec!["ONE", "TWO"]);
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[test]
fn cli_qr_subcommand_outputs_json() {
    let dir = tempfile::tempdir().unwrap();
    let png = dir.path().join("qr.png");
    std::fs::write(&png, qr_png_bytes("HELLO OCR 123")).unwrap();

    let out = dir.path().join("out.json");
    Command::cargo_bin("ocr")
        .unwrap()
        .arg("qr")
        .arg(&png)
        .arg("-o")
        .arg(&out)
        .assert()
        .success();

    let json = std::fs::read_to_string(&out).unwrap();
    let codes: Vec<qr::QrCode> = serde_json::from_str(&json).expect("valid JSON report");
    assert_eq!(codes.len(), 1);
    assert_eq!(codes[0].content, "HELLO OCR 123");
}

#[test]
fn cli_qr_subcommand_prints_json_to_stdout() {
    let dir = tempfile::tempdir().unwrap();
    let png = dir.path().join("qr.png");
    std::fs::write(&png, qr_png_bytes("STDOUT")).unwrap();

    Command::cargo_bin("ocr")
        .unwrap()
        .arg("qr")
        .arg(&png)
        .assert()
        .stdout(predicates::str::contains("STDOUT"));
}

#[test]
fn cli_qr_subcommand_reports_empty_array_without_codes() {
    let dir = tempfile::tempdir().unwrap();
    let png = dir.path().join("blank.png");
    // plain white 200×200
    let img = ::image::GrayImage::from_pixel(200, 200, ::image::Luma([255]));
    img.save(&png).unwrap();

    let out = Command::cargo_bin("ocr")
        .unwrap()
        .arg("qr")
        .arg(&png)
        .output()
        .unwrap();
    assert!(out.status.success());
    let s = String::from_utf8(out.stdout).unwrap();
    assert!(s.trim().contains("[]"), "expected empty JSON array, got: {s}");
}

// ---------------------------------------------------------------------------
// `ocr extract --qr` pipeline integration
// ---------------------------------------------------------------------------

#[test]
fn cli_extract_with_qr_flag_reports_qr_in_json_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let png = dir.path().join("qr.png");
    std::fs::write(&png, qr_png_bytes("HELLO OCR 123")).unwrap();

    let out = Command::cargo_bin("ocr")
        .unwrap()
        .arg("extract")
        .arg(&png)
        .arg("--qr")
        .arg("-f")
        .arg("json")
        .output()
        .unwrap();
    assert!(out.status.success());
    let s = String::from_utf8(out.stdout).unwrap();
    assert!(s.contains("\"qr_0\""), "qr_0 metadata key missing: {s}");
    assert!(s.contains("HELLO OCR 123"), "decoded content missing: {s}");
    // metadata values are strings (HashMap<String, String>)
    assert!(s.contains("\"qr_count\": \"1\""), "qr_count missing: {s}");
    assert!(s.contains("\"qr_0_bbox\""), "bbox metadata missing: {s}");
}

#[test]
fn cli_extract_without_qr_flag_carries_no_qr_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let png = dir.path().join("qr.png");
    std::fs::write(&png, qr_png_bytes("HELLO OCR 123")).unwrap();

    let out = Command::cargo_bin("ocr")
        .unwrap()
        .arg("extract")
        .arg(&png)
        .arg("-f")
        .arg("json")
        .output()
        .unwrap();
    assert!(out.status.success());
    let s = String::from_utf8(out.stdout).unwrap();
    assert!(!s.contains("qr_0"), "no QR metadata expected without --qr");
}
