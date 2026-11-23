use clap::{Parser, Subcommand};
use std::path::PathBuf;

pub mod commands;

#[derive(Parser)]
#[command(name = "ocr")]
#[command(about = "A pure Rust CLI OCR tool for printed text extraction")]
#[command(version)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand)]
pub enum Commands {
    /// Recognize text from an image file
    Extract {
        /// Path to the image file, or `-` to read from stdin
        #[arg(value_name = "IMAGE_PATH")]
        image_path: PathBuf,

        /// Output file path (optional, prints to stdout if not specified)
        #[arg(short, long, value_name = "FILE")]
        output: Option<PathBuf>,

        /// Language code: en, zh, ja, ko, fr, de, es, … `a+b` for multi-language fallback, or `auto` to detect from text
        #[arg(short, long, default_value = "en")]
        lang: String,

        /// Preprocess image for better OCR results
        #[arg(long)]
        preprocess: bool,

        /// Output format: text, json, hocr, tsv, csv, alto, box, markdown, structured-json, rag, page, pdf (requires --features pdf)
        #[arg(short, long, default_value = "text")]
        format: String,

        /// Page segmentation mode (Tesseract --psm): 0-13 or a name
        /// (osd_only, auto_osd, auto_only, auto, single_column,
        /// single_block_vert_text, single_block, single_line, single_word,
        /// circle_word, single_char, sparse_text, sparse_text_osd, raw_line)
        #[arg(long, default_value = "3")]
        psm: String,

        /// Restrict recognition to these characters only (Tesseract
        /// tessedit_char_whitelist), e.g. --whitelist 0123456789
        #[arg(long)]
        whitelist: Option<String>,

        /// Reject these characters from the output (Tesseract
        /// tessedit_char_blacklist), e.g. --blacklist "|~"
        #[arg(long)]
        blacklist: Option<String>,

        /// Word-list file merged into the language dictionary (Tesseract
        /// user_words_file): one word per line. Reaches dictionary
        /// correction, rescorer bonus and word-acceptance gates.
        #[arg(long, value_name = "FILE")]
        user_words: Option<String>,

        /// Pattern file of acceptable word shapes (Tesseract
        /// user_patterns_file): one pattern per line. Classes: \c lower,
        /// \C upper, \d digit, \p punct, \a alpha, \* any run.
        #[arg(long, value_name = "FILE")]
        user_patterns: Option<String>,

        /// Confidence threshold (0.0 to 1.0)
        #[arg(long, default_value = "0.5")]
        confidence: f32,

        /// Recognition engine: pattern, lstm, template
        #[arg(long, default_value = "pattern")]
        engine: String,

        /// Enable dictionary-based post-correction
        #[arg(long)]
        dict_correct: bool,

        /// Compute device: cpu, gpu, auto (default: auto)
        #[arg(long, default_value = "auto")]
        device: String,

        /// Enable orientation and script detection (OSD)
        #[arg(long)]
        osd: bool,

        /// Input image resolution in DPI (default: 300; affects super-resolution and layout heuristics)
        #[arg(long, default_value = "300")]
        dpi: u32,

        /// Page binarization method for layout analysis (Tesseract
        /// thresholding_method): 0-3 or a name (otsu, leptonica, sauvola,
        /// niblack). Sauvola/Niblack hold up better on uneven backgrounds.
        #[arg(long, default_value = "otsu")]
        threshold_method: String,

        /// Recognition model: an OCR1 model file or an OCRB bundle
        /// (Tesseract traineddata-style: model + optional dictionary in one
        /// file). Overrides the bundled model.
        #[arg(long, value_name = "FILE")]
        model: Option<PathBuf>,

        /// Also detect and decode QR codes into the JSON `metadata` object
        /// (requires building with `--features barcode`)
        #[arg(long)]
        qr: bool,

        /// Also detect and decode 1D barcodes into the JSON `metadata` object
        /// (requires building with `--features barcode`)
        #[arg(long)]
        barcode: bool,
    },

    /// Batch process multiple images from a directory
    Batch {
        /// Input directory containing images
        #[arg(short, long, value_name = "DIR")]
        input_dir: PathBuf,

        /// Output directory for results
        #[arg(short, long, value_name = "DIR")]
        output_dir: PathBuf,

        /// Language code: en, zh, ja, ko, … `a+b` for multi-language fallback, or `auto` to detect from text
        #[arg(short, long, default_value = "en")]
        lang: String,

        /// Confidence threshold (0.0 to 1.0)
        #[arg(long, default_value = "0.5")]
        confidence: f32,

        /// Maximum concurrent images
        #[arg(long, default_value = "4")]
        max_concurrent: usize,

        /// Recognition engine: pattern, lstm, template
        #[arg(long, default_value = "pattern")]
        engine: String,

        /// Enable dictionary-based post-correction
        #[arg(long)]
        dict_correct: bool,

        /// Compute device: cpu, gpu, auto (default: auto)
        #[arg(long, default_value = "auto")]
        device: String,

        /// Page binarization method for layout analysis (Tesseract
        /// thresholding_method): 0-3 or a name (otsu, leptonica, sauvola,
        /// niblack)
        #[arg(long, default_value = "otsu")]
        threshold_method: String,

        /// Recognition model: an OCR1 model file or an OCRB bundle
        /// (Tesseract traineddata-style: model + optional dictionary in one
        /// file). Overrides the bundled model.
        #[arg(long, value_name = "FILE")]
        model: Option<PathBuf>,
    },

    /// Analyze image layout
    Layout {
        /// Path to the image file
        #[arg(value_name = "IMAGE_PATH")]
        image_path: PathBuf,

        /// Output file for layout JSON (optional, prints to stdout if not specified)
        #[arg(short, long, value_name = "FILE")]
        output: Option<PathBuf>,
    },

    /// List supported languages
    ListLanguages,

    /// Check system requirements
    Check,

    /// Display engine information
    Info,

    /// Validate a configuration file
    Validate {
        /// Configuration file to validate
        #[arg(value_name = "FILE")]
        config_file: PathBuf,
    },

    /// Train a recognition model on synthetic data
    Train {
        /// Number of training epochs
        #[arg(short, long, default_value_t = 10)]
        epochs: usize,

        /// Batch size per training step
        #[arg(short, long, default_value_t = 8)]
        batch_size: usize,

        /// Learning rate
        #[arg(short, long, default_value = "0.001")]
        learning_rate: f32,

        /// Recognition engine to train: lstm
        #[arg(long, default_value = "lstm")]
        engine: String,

        /// Directory to save model checkpoints
        #[arg(short, long, value_name = "DIR")]
        checkpoint_dir: Option<PathBuf>,

        /// Distortion level: clean, mild, heavy
        #[arg(long, default_value = "mild")]
        distortion: String,
    },

    /// Benchmark per-script recognition accuracy on synthetic data
    Benchmark {
        /// Number of synthetic samples per script
        #[arg(short, long, default_value_t = 10)]
        samples: usize,

        /// Distortion level: clean, mild, heavy
        #[arg(long, default_value = "clean")]
        distortion: String,

        /// Evaluate a trained checkpoint (raw OCR1 model or OCRB bundle)
        /// instead of the random-weight baseline
        #[arg(long, value_name = "FILE")]
        model: Option<PathBuf>,
    },

    /// Generate a Tesseract-style .box file from an image (training makebox)
    Makebox {
        /// Path to the image file
        #[arg(value_name = "IMAGE_PATH")]
        image_path: PathBuf,

        /// Output base path (writes `<base>.box`; default: image path without extension)
        #[arg(short, long, value_name = "PATH")]
        output: Option<PathBuf>,

        /// Language code: en, zh, … `a+b` for fallback, or `auto`
        #[arg(short, long, default_value = "en")]
        lang: String,

        /// Recognition engine: pattern, lstm, template
        #[arg(long, default_value = "pattern")]
        engine: String,

        /// Preprocess image before recognition
        #[arg(long)]
        preprocess: bool,
    },

    /// Detect and decode QR codes in an image
    #[cfg(feature = "barcode")]
    Qr {
        /// Path to the image file
        #[arg(value_name = "IMAGE_PATH")]
        image_path: PathBuf,

        /// Output file for the QR report JSON (optional, prints to stdout if not specified)
        #[arg(short, long, value_name = "FILE")]
        output: Option<PathBuf>,
    },

    /// Detect and decode 1D barcodes (EAN/UPC/Code-39/93/128, Codabar, ITF) in an image
    #[cfg(feature = "barcode")]
    Barcode {
        /// Path to the image file
        #[arg(value_name = "IMAGE_PATH")]
        image_path: PathBuf,

        /// Output file for the barcode report JSON (optional, prints to stdout if not specified)
        #[arg(short, long, value_name = "FILE")]
        output: Option<PathBuf>,
    },

    /// Start HTTP API server for OCR
    #[cfg(feature = "web-api")]
    Serve {
        /// Host to bind to
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        /// Port to listen on
        #[arg(long, default_value_t = 8080)]
        port: u16,

        /// Maximum upload size in MB
        #[arg(long, default_value_t = 20)]
        max_upload_size: usize,
    },
}

pub fn parse() -> Cli {
    Cli::parse()
}
