//! Configuration structures for OCR

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Main OCR configuration
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct OcrConfig {
    /// Recognition configuration
    pub recognition: RecognitionConfig,
    /// Image processing configuration
    pub image_processing: ImageProcessingConfig,
    /// Layout analysis configuration
    pub layout_analysis: LayoutAnalysisConfig,
    /// Language configuration
    pub language: LanguageConfig,
    /// Performance configuration
    pub performance: PerformanceConfig,
    /// Debug configuration
    pub debug: DebugConfig,
}

/// Recognition configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecognitionConfig {
    /// Recognition engine
    pub engine: RecognitionEngine,
    /// Language code
    pub language: String,
    /// Confidence threshold
    pub confidence_threshold: f32,
    /// Character whitelist
    pub character_whitelist: Option<Vec<char>>,
    /// Character blacklist
    pub character_blacklist: Option<Vec<char>>,
    /// User dictionary file (Tesseract `user_words_file`): one word per
    /// line (whitespace-separated also accepted), merged into the
    /// language dictionary before rescoring/correction.
    pub user_words_file: Option<String>,
    /// Path to a recognition model: either a raw `OCR1` model file or an
    /// `OCRB` multi-component bundle (Tesseract `traineddata`-style; the
    /// bundle may also carry a dictionary component that replaces the
    /// built-in language dictionary). See `recognition::archive`.
    pub model_path: Option<String>,
    /// User patterns file (Tesseract `user_patterns_file`): one pattern
    /// per line; a word matching any pattern counts as dictionary-valid
    /// for the `is_word_valid` gates (confusion correction, word
    /// acceptance). Pattern syntax: `\c` lowercase, `\C` uppercase,
    /// `\d` digit, `\p` punctuation, `\a` alphabetic, `\*` any run.
    pub user_patterns_file: Option<String>,
    /// Enable dictionary correction
    pub enable_dictionary_correction: bool,
    /// Enable language model
    pub enable_language_model: bool,
    /// Enable font attribute detection (bold, italic, monospace)
    pub enable_font_attribute_detection: bool,
    /// Rebuild plain text from line geometry (paragraph gaps, indent, wide spaces)
    pub preserve_layout_text: bool,
    /// Latin O/0, l/1/I, … swaps gated on dictionary hits (WebOCR-style)
    pub enable_confusion_correction: bool,
    /// Additional parameters
    pub parameters: HashMap<String, String>,
}

impl Default for RecognitionConfig {
    fn default() -> Self {
        Self {
            engine: RecognitionEngine::LSTM,
            language: "en".to_string(),
            confidence_threshold: 0.5,
            character_whitelist: None,
            character_blacklist: None,
            user_words_file: None,
            model_path: None,
            user_patterns_file: None,
            // Opt-in, matching the CLI's `--dict-correct` default: the
            // bundled dictionaries are small common-word lists, and a
            // distance-≤2 substitution applied to every non-dictionary
            // word provably mangles correct output ("quick" → "quite",
            // "42" → "we"). Library users who want it set the flag.
            enable_dictionary_correction: false,
            enable_language_model: true,
            enable_font_attribute_detection: true,
            preserve_layout_text: true,
            enable_confusion_correction: true,
            parameters: HashMap::new(),
        }
    }
}

/// Recognition engine enumeration
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RecognitionEngine {
    /// LSTM-based recognition (CRNN + CTC; the default engine)
    LSTM,
    /// Template matching against system-font-rendered glyphs (WebOCR
    /// port). No model file: the library builds from platform fonts at
    /// engine start; Latin charset.
    Template,
}

/// Image processing configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageProcessingConfig {
    /// Enable image preprocessing
    pub enable_preprocessing: bool,
    /// Enable image enhancement
    pub enable_enhancement: bool,
    /// Enable noise reduction
    pub enable_noise_reduction: bool,
    /// Enable contrast enhancement
    pub enable_contrast_enhancement: bool,
    /// Enable sharpening
    pub enable_sharpening: bool,
    /// Enable deskewing
    pub enable_deskewing: bool,
    /// Enable perspective (quadrilateral) document dewarp
    pub enable_perspective_dewarp: bool,
    /// Enable curved-line baseline rectification on text regions
    pub enable_curve_rectification: bool,
    /// Enable super-resolution upscaling for tiny / low-DPI text
    pub enable_super_resolution: bool,
    /// Target DPI for super-resolution upscaling
    pub target_dpi: u32,
    /// Assess image quality and auto-fix blur/low-contrast before OCR
    pub enable_quality_gate: bool,
    /// Enable binarization
    pub enable_binarization: bool,
    /// Binarization threshold
    pub binarization_threshold: f32,
    /// Binarization method
    pub binarization_method: BinarizationMethod,
    /// Additional parameters
    pub parameters: HashMap<String, String>,
}

impl Default for ImageProcessingConfig {
    fn default() -> Self {
        Self {
            enable_preprocessing: true,
            enable_enhancement: true,
            enable_noise_reduction: true,
            enable_contrast_enhancement: true,
            enable_sharpening: false,
            enable_deskewing: true,
            enable_perspective_dewarp: true,
            enable_curve_rectification: true,
            enable_super_resolution: true,
            target_dpi: 300,
            enable_quality_gate: true,
            enable_binarization: true,
            binarization_threshold: 0.5,
            binarization_method: BinarizationMethod::Otsu,
            parameters: HashMap::new(),
        }
    }
}

/// Binarization method enumeration
///
/// Mirrors Tesseract's `thresholding_method` (`thresholding_method=0/1/2`;
/// Niblack is an extra this crate's thresholder already implements). The
/// method is used wherever the pipeline binarizes the page: layout text/
/// image/table region detection and the quality gate's character-height
/// estimation. The CRNN path never binarizes (it consumes grayscale).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BinarizationMethod {
    /// Tesseract's legacy Otsu thresholding (`thresholding_method=0`, default)
    Otsu,
    /// Standard Otsu thresholding (`thresholding_method=1`)
    LeptonicaOtsu,
    /// Sauvola adaptive thresholding (`thresholding_method=2`) — best for
    /// uneven backgrounds / degraded scans
    Sauvola,
    /// Niblack adaptive thresholding
    Niblack,
}

impl Default for BinarizationMethod {
    fn default() -> Self {
        Self::Otsu
    }
}

impl BinarizationMethod {
    /// Tesseract-compatible parsing: accepts the numeric form (`"0"`–`"3"`)
    /// and the symbolic names, case-insensitively.
    pub fn parse(s: &str) -> Result<Self, String> {
        let lowered = s.trim().to_lowercase();
        let method = match lowered.as_str() {
            "0" | "otsu" | "auto" => BinarizationMethod::Otsu,
            "1" | "leptonica" | "leptonica_otsu" | "leptonica-otsu" => {
                BinarizationMethod::LeptonicaOtsu
            }
            "2" | "sauvola" => BinarizationMethod::Sauvola,
            "3" | "niblack" => BinarizationMethod::Niblack,
            other => {
                return Err(format!(
                    "Invalid binarization method '{other}': use 0-3 or a name like \
                     otsu, leptonica, sauvola, niblack"
                ))
            }
        };
        Ok(method)
    }

    /// Canonical CLI spelling (for error messages).
    pub fn valid_values() -> &'static str {
        "otsu, leptonica, sauvola, niblack (or 0-3)"
    }
}

/// Layout analysis configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayoutAnalysisConfig {
    /// Enable layout analysis
    pub enable_layout_analysis: bool,
    /// Enable text region detection
    pub enable_text_region_detection: bool,
    /// Enable image region detection
    pub enable_image_region_detection: bool,
    /// Enable table detection
    pub enable_table_detection: bool,
    /// Enable reading order detection
    pub enable_reading_order_detection: bool,
    /// Enable orientation detection
    pub enable_orientation_detection: bool,
    /// Enable vertical text detection (CJK)
    pub enable_vertical_text_detection: bool,
    /// Enable multi-angle text detection (finds text at e.g. 23°, not only axis-aligned)
    pub enable_arbitrary_angle_detection: bool,
    /// Page segmentation mode (Tesseract PSM)
    pub page_seg_mode: PageSegMode,
    /// Minimum text region size
    pub min_text_region_size: (u32, u32),
    /// Maximum text region size
    pub max_text_region_size: (u32, u32),
    /// Additional parameters
    pub parameters: HashMap<String, String>,
}

impl Default for LayoutAnalysisConfig {
    fn default() -> Self {
        Self {
            enable_layout_analysis: true,
            enable_text_region_detection: true,
            enable_image_region_detection: true,
            enable_table_detection: true,
            enable_reading_order_detection: true,
            enable_orientation_detection: true,
            enable_vertical_text_detection: true,
            // Opt-in: multi-angle CCL is ~7× costlier; enable for scene text / rotated lines
            enable_arbitrary_angle_detection: false,
            page_seg_mode: PageSegMode::Auto,
            min_text_region_size: (10, 10),
            max_text_region_size: (10000, 10000),
            parameters: HashMap::new(),
        }
    }
}

/// Page segmentation mode (Tesseract --psm equivalent)
///
/// Controls how the page is segmented into text regions before recognition.
///
/// The variants are ordered by decreasing layout-analysis work, mirroring
/// Tesseract's `PageSegMode` enum (`publictypes.h:157-178`); Tesseract's
/// predicate helpers (`PSM_COL_FIND_ENABLED` etc.) rely on that ordering, and
/// ours does the same — keep new modes in the right place.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PageSegMode {
    /// PSM 0: Orientation and script detection only (no text output)
    OsdOnly,
    /// PSM 1: Automatic page segmentation with orientation correction (OSD)
    AutoOsd,
    /// PSM 2: Automatic page segmentation, layout only (no recognition)
    AutoOnly,
    /// PSM 3: Fully automatic page segmentation (default)
    Auto,
    /// PSM 4: Assume a single column of text of variable sizes
    SingleColumn,
    /// PSM 5: Assume a single uniform block of vertically aligned text
    SingleBlockVertText,
    /// PSM 6: Assume a single uniform block of text
    SingleBlock,
    /// PSM 7: Treat the image as a single text line
    SingleLine,
    /// PSM 8: Treat the image as a single word
    SingleWord,
    /// PSM 9: Treat the image as a single word in a circle
    CircleWord,
    /// PSM 10: Treat the image as a single character
    SingleChar,
    /// PSM 11: Sparse text — find as much text as possible with no ordering
    SparseText,
    /// PSM 12: Sparse text with orientation and script detection
    SparseTextWithOsd,
    /// PSM 13: Raw line — treat the image as a single text line, bypassing
    /// Tesseract-specific row heuristics (same pipeline as PSM 7 here)
    SingleLineRaw,
}

impl PageSegMode {
    /// Tesseract-compatible PSM parsing: accepts the numeric form (`"0"`–`"13"`)
    /// and the symbolic names used by `stringToPSM` in Tesseract's CLI
    /// (`src/tesseract.cpp:331-364`), case-insensitively.
    pub fn parse_psm(s: &str) -> Result<Self, String> {
        let lowered = s.trim().to_lowercase();
        let mode = match lowered.as_str() {
            "0" | "osd_only" | "osd" => PageSegMode::OsdOnly,
            "1" | "auto_osd" => PageSegMode::AutoOsd,
            "2" | "auto_only" => PageSegMode::AutoOnly,
            "3" | "auto" => PageSegMode::Auto,
            "4" | "single_column" => PageSegMode::SingleColumn,
            "5" | "single_block_vert_text" => PageSegMode::SingleBlockVertText,
            "6" | "single_block" | "block" => PageSegMode::SingleBlock,
            "7" | "single_line" | "line" => PageSegMode::SingleLine,
            "8" | "single_word" | "word" => PageSegMode::SingleWord,
            "9" | "circle_word" => PageSegMode::CircleWord,
            "10" | "single_char" | "char" => PageSegMode::SingleChar,
            "11" | "sparse_text" | "sparse" => PageSegMode::SparseText,
            "12" | "sparse_text_osd" => PageSegMode::SparseTextWithOsd,
            "13" | "raw_line" => PageSegMode::SingleLineRaw,
            other => {
                return Err(format!(
                    "Invalid PSM '{}': use 0-13 or a name like auto, single_block, \
                     single_line, single_word, circle_word, single_char, sparse_text, \
                     raw_line, osd_only (see TESSERACT_PARITY.md §2)",
                    other
                ))
            }
        };
        Ok(mode)
    }

    /// Numeric PSM value (Tesseract `--psm` numbering).
    pub fn psm_number(&self) -> u8 {
        match self {
            PageSegMode::OsdOnly => 0,
            PageSegMode::AutoOsd => 1,
            PageSegMode::AutoOnly => 2,
            PageSegMode::Auto => 3,
            PageSegMode::SingleColumn => 4,
            PageSegMode::SingleBlockVertText => 5,
            PageSegMode::SingleBlock => 6,
            PageSegMode::SingleLine => 7,
            PageSegMode::SingleWord => 8,
            PageSegMode::CircleWord => 9,
            PageSegMode::SingleChar => 10,
            PageSegMode::SparseText => 11,
            PageSegMode::SparseTextWithOsd => 12,
            PageSegMode::SingleLineRaw => 13,
        }
    }
}

/// Language configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LanguageConfig {
    /// Primary language
    pub primary_language: String,
    /// Secondary languages
    pub secondary_languages: Vec<String>,
    /// Enable language detection
    pub enable_language_detection: bool,
    /// Language detection confidence threshold
    pub language_detection_threshold: f32,
    /// Character set
    pub character_set: CharacterSet,
    /// Text direction
    pub text_direction: TextDirection,
    /// Additional parameters
    pub parameters: HashMap<String, String>,
}

impl Default for LanguageConfig {
    fn default() -> Self {
        Self {
            primary_language: "en".to_string(),
            secondary_languages: Vec::new(),
            enable_language_detection: true,
            language_detection_threshold: 0.7,
            character_set: CharacterSet::Unicode,
            text_direction: TextDirection::LeftToRight,
            parameters: HashMap::new(),
        }
    }
}

/// Character set enumeration
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CharacterSet {
    /// ASCII character set
    Ascii,
    /// Latin-1 character set
    Latin1,
    /// Unicode character set
    Unicode,
    /// Custom character set
    Custom,
}

/// Text direction enumeration
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TextDirection {
    /// Left to right
    LeftToRight,
    /// Right to left
    RightToLeft,
    /// Top to bottom
    TopToBottom,
    /// Bottom to top
    BottomToTop,
}

/// Performance configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerformanceConfig {
    /// Maximum number of threads
    pub max_threads: usize,
    /// Enable SIMD optimizations
    pub enable_simd: bool,
    /// Enable GPU acceleration
    pub enable_gpu: bool,
    /// Memory limit in MB
    pub memory_limit_mb: usize,
    /// Cache size in MB
    pub cache_size_mb: usize,
    /// Enable parallel processing
    pub enable_parallel_processing: bool,
    /// Compute device: cpu, gpu, auto
    pub device: String,
    /// Additional parameters
    pub parameters: HashMap<String, String>,
}

impl Default for PerformanceConfig {
    fn default() -> Self {
        Self {
            max_threads: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1),
            enable_simd: true,
            enable_gpu: false,
            memory_limit_mb: 1024,
            cache_size_mb: 256,
            enable_parallel_processing: true,
            device: "auto".to_string(),
            parameters: HashMap::new(),
        }
    }
}

/// Debug configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DebugConfig {
    /// Enable debug logging
    pub enable_debug_logging: bool,
    /// Enable performance profiling
    pub enable_profiling: bool,
    /// Enable intermediate image saving
    pub enable_intermediate_saving: bool,
    /// Debug output directory
    pub debug_output_dir: Option<String>,
    /// Log level
    pub log_level: LogLevel,
    /// Additional parameters
    pub parameters: HashMap<String, String>,
}

impl Default for DebugConfig {
    fn default() -> Self {
        Self {
            enable_debug_logging: false,
            enable_profiling: false,
            enable_intermediate_saving: false,
            debug_output_dir: None,
            log_level: LogLevel::Info,
            parameters: HashMap::new(),
        }
    }
}

/// Log level enumeration
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LogLevel {
    /// Error level
    Error,
    /// Warning level
    Warning,
    /// Info level
    Info,
    /// Debug level
    Debug,
    /// Trace level
    Trace,
}

impl OcrConfig {
    /// Create a new OCR configuration
    pub fn new() -> Self {
        Self::default()
    }

    /// Load configuration from file
    pub fn from_file<P: AsRef<std::path::Path>>(path: P) -> Result<Self> {
        let content = std::fs::read_to_string(path)?;
        let config: Self = serde_json::from_str(&content)?;
        Ok(config)
    }

    /// Save configuration to file
    pub fn to_file<P: AsRef<std::path::Path>>(&self, path: P) -> Result<()> {
        let content = serde_json::to_string_pretty(self)?;
        std::fs::write(path, content)?;
        Ok(())
    }

    /// Validate configuration
    pub fn validate(&self) -> Result<()> {
        // Validate recognition config
        if self.recognition.confidence_threshold < 0.0
            || self.recognition.confidence_threshold > 1.0
        {
            return Err(anyhow::anyhow!(
                "Confidence threshold must be between 0.0 and 1.0"
            ));
        }

        // Validate image processing config
        if self.image_processing.binarization_threshold < 0.0
            || self.image_processing.binarization_threshold > 1.0
        {
            return Err(anyhow::anyhow!(
                "Binarization threshold must be between 0.0 and 1.0"
            ));
        }

        // Validate layout analysis config
        if self.layout_analysis.min_text_region_size.0
            >= self.layout_analysis.max_text_region_size.0
            || self.layout_analysis.min_text_region_size.1
                >= self.layout_analysis.max_text_region_size.1
        {
            return Err(anyhow::anyhow!(
                "Minimum text region size must be smaller than maximum"
            ));
        }

        // Validate language config
        if self.language.language_detection_threshold < 0.0
            || self.language.language_detection_threshold > 1.0
        {
            return Err(anyhow::anyhow!(
                "Language detection threshold must be between 0.0 and 1.0"
            ));
        }

        // Validate performance config
        if self.performance.max_threads == 0 {
            return Err(anyhow::anyhow!("Maximum threads must be greater than 0"));
        }

        if self.performance.memory_limit_mb == 0 {
            return Err(anyhow::anyhow!("Memory limit must be greater than 0"));
        }

        Ok(())
    }

    /// Get a configuration parameter
    pub fn get_parameter(&self, key: &str) -> Option<&String> {
        // Check recognition parameters
        if let Some(value) = self.recognition.parameters.get(key) {
            return Some(value);
        }

        // Check image processing parameters
        if let Some(value) = self.image_processing.parameters.get(key) {
            return Some(value);
        }

        // Check layout analysis parameters
        if let Some(value) = self.layout_analysis.parameters.get(key) {
            return Some(value);
        }

        // Check language parameters
        if let Some(value) = self.language.parameters.get(key) {
            return Some(value);
        }

        // Check performance parameters
        if let Some(value) = self.performance.parameters.get(key) {
            return Some(value);
        }

        // Check debug parameters
        if let Some(value) = self.debug.parameters.get(key) {
            return Some(value);
        }

        None
    }

    /// Set a configuration parameter
    pub fn set_parameter(&mut self, key: &str, value: String) {
        // Set in recognition parameters by default
        self.recognition.parameters.insert(key.to_string(), value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_psm_numeric() {
        assert_eq!(PageSegMode::parse_psm("0"), Ok(PageSegMode::OsdOnly));
        assert_eq!(PageSegMode::parse_psm("1"), Ok(PageSegMode::AutoOsd));
        assert_eq!(PageSegMode::parse_psm("2"), Ok(PageSegMode::AutoOnly));
        assert_eq!(PageSegMode::parse_psm("3"), Ok(PageSegMode::Auto));
        assert_eq!(PageSegMode::parse_psm("4"), Ok(PageSegMode::SingleColumn));
        assert_eq!(
            PageSegMode::parse_psm("5"),
            Ok(PageSegMode::SingleBlockVertText)
        );
        assert_eq!(PageSegMode::parse_psm("6"), Ok(PageSegMode::SingleBlock));
        assert_eq!(PageSegMode::parse_psm("7"), Ok(PageSegMode::SingleLine));
        assert_eq!(PageSegMode::parse_psm("8"), Ok(PageSegMode::SingleWord));
        assert_eq!(PageSegMode::parse_psm("9"), Ok(PageSegMode::CircleWord));
        assert_eq!(PageSegMode::parse_psm("10"), Ok(PageSegMode::SingleChar));
        assert_eq!(PageSegMode::parse_psm("11"), Ok(PageSegMode::SparseText));
        assert_eq!(
            PageSegMode::parse_psm("12"),
            Ok(PageSegMode::SparseTextWithOsd)
        );
        assert_eq!(PageSegMode::parse_psm("13"), Ok(PageSegMode::SingleLineRaw));
    }

    #[test]
    fn test_parse_psm_symbolic_tesseract_names() {
        // Tesseract's stringToPSM names (src/tesseract.cpp:331-364)
        assert_eq!(PageSegMode::parse_psm("osd_only"), Ok(PageSegMode::OsdOnly));
        assert_eq!(PageSegMode::parse_psm("auto_osd"), Ok(PageSegMode::AutoOsd));
        assert_eq!(
            PageSegMode::parse_psm("auto_only"),
            Ok(PageSegMode::AutoOnly)
        );
        assert_eq!(PageSegMode::parse_psm("auto"), Ok(PageSegMode::Auto));
        assert_eq!(
            PageSegMode::parse_psm("single_column"),
            Ok(PageSegMode::SingleColumn)
        );
        assert_eq!(
            PageSegMode::parse_psm("single_block_vert_text"),
            Ok(PageSegMode::SingleBlockVertText)
        );
        assert_eq!(
            PageSegMode::parse_psm("single_block"),
            Ok(PageSegMode::SingleBlock)
        );
        assert_eq!(
            PageSegMode::parse_psm("single_line"),
            Ok(PageSegMode::SingleLine)
        );
        assert_eq!(
            PageSegMode::parse_psm("single_word"),
            Ok(PageSegMode::SingleWord)
        );
        assert_eq!(
            PageSegMode::parse_psm("circle_word"),
            Ok(PageSegMode::CircleWord)
        );
        assert_eq!(
            PageSegMode::parse_psm("single_char"),
            Ok(PageSegMode::SingleChar)
        );
        assert_eq!(
            PageSegMode::parse_psm("sparse_text"),
            Ok(PageSegMode::SparseText)
        );
        assert_eq!(
            PageSegMode::parse_psm("sparse_text_osd"),
            Ok(PageSegMode::SparseTextWithOsd)
        );
        assert_eq!(
            PageSegMode::parse_psm("raw_line"),
            Ok(PageSegMode::SingleLineRaw)
        );
    }

    #[test]
    fn test_parse_psm_case_and_whitespace_insensitive() {
        assert_eq!(
            PageSegMode::parse_psm("  Sparse_Text  "),
            Ok(PageSegMode::SparseText)
        );
        assert_eq!(PageSegMode::parse_psm("AUTO"), Ok(PageSegMode::Auto));
    }

    #[test]
    fn test_parse_psm_invalid() {
        assert!(PageSegMode::parse_psm("14").is_err());
        assert!(PageSegMode::parse_psm("bogus").is_err());
        assert!(PageSegMode::parse_psm("").is_err());
        assert!(PageSegMode::parse_psm("-1").is_err());
    }

    #[test]
    fn test_psm_number_round_trip() {
        for n in 0u8..=13 {
            let mode = PageSegMode::parse_psm(&n.to_string()).expect("valid psm");
            assert_eq!(mode.psm_number(), n);
        }
    }

    // ---- BinarizationMethod (Tesseract thresholding_method parity) ----

    #[test]
    fn test_parse_binarization_numeric() {
        // Mirrors Tesseract's thresholding_method numbering.
        assert_eq!(BinarizationMethod::parse("0"), Ok(BinarizationMethod::Otsu));
        assert_eq!(
            BinarizationMethod::parse("1"),
            Ok(BinarizationMethod::LeptonicaOtsu)
        );
        assert_eq!(
            BinarizationMethod::parse("2"),
            Ok(BinarizationMethod::Sauvola)
        );
        assert_eq!(
            BinarizationMethod::parse("3"),
            Ok(BinarizationMethod::Niblack)
        );
    }

    #[test]
    fn test_parse_binarization_symbolic() {
        assert_eq!(
            BinarizationMethod::parse("otsu"),
            Ok(BinarizationMethod::Otsu)
        );
        assert_eq!(
            BinarizationMethod::parse("SAUVOLA"),
            Ok(BinarizationMethod::Sauvola)
        );
        assert_eq!(
            BinarizationMethod::parse("leptonica-otsu"),
            Ok(BinarizationMethod::LeptonicaOtsu)
        );
        assert_eq!(
            BinarizationMethod::parse(" niblack "),
            Ok(BinarizationMethod::Niblack)
        );
        // `auto` is accepted as an alias for the default (Otsu), matching the
        // `--psm auto` style.
        assert_eq!(BinarizationMethod::parse("auto"), Ok(BinarizationMethod::Otsu));
    }

    #[test]
    fn test_parse_binarization_invalid() {
        assert!(BinarizationMethod::parse("4").is_err());
        assert!(BinarizationMethod::parse("adaptive").is_err());
        assert!(BinarizationMethod::parse("").is_err());
        assert!(BinarizationMethod::parse("-1").is_err());
    }

    #[test]
    fn test_binarization_default_is_otsu() {
        // Tesseract's default thresholding_method is 0 (legacy Otsu); the
        // CLI default must agree so existing invocations don't change output.
        assert_eq!(
            OcrConfig::default().image_processing.binarization_method,
            BinarizationMethod::Otsu
        );
        assert_eq!(BinarizationMethod::default(), BinarizationMethod::Otsu);
    }
}
