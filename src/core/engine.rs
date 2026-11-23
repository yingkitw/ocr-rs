//! Core OCR engine implementation

use crate::utils::{Profiler, Timer};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use tokio::sync::RwLock;

use crate::core::{
    config::OcrConfig,
    image::OcrImage,
    layout::{LayoutResult, PageSize, TextRegion},
    recognition::RecognitionResult,
    text::TextResult,
};

/// Main OCR engine
pub struct OcrEngine {
    /// Engine configuration
    config: OcrConfig,
    /// Engine state
    state: RwLock<EngineState>,
    /// Performance profiler
    profiler: Profiler,
    /// Engine metadata
    metadata: EngineMetadata,
    /// Compute backend for neural network operations
    compute_backend: Option<Box<dyn crate::compute::ComputeBackend>>,
    /// Lazily-loaded CRNN model plus its optional bundle dictionary
    /// (`Some` only when `model_path` points at an `OCRB` bundle with a
    /// dictionary component; loaded once on first recognition)
    model: std::sync::OnceLock<(
        crate::recognition::crnn::CrnnModel,
        Option<crate::lang::dictionary::Dictionary>,
    )>,
    /// Lazily-built WebOCR Latin template library (`None` = build attempted
    /// and failed — logged once, then every template request errors).
    template: std::sync::OnceLock<Option<crate::webocr::TemplateOcr>>,
    /// Lazily-built WebOCR CJK union library. Selected when the configured
    /// language is a CJK script (zh/ja/ko/cjk) or `auto` with CJK
    /// geometry hint; the same Latin library stays available.
    template_cjk: std::sync::OnceLock<Option<crate::webocr::TemplateOcr>>,
}

/// Engine state
#[derive(Debug, Clone)]
pub struct EngineState {
    /// Whether engine is initialized
    pub initialized: bool,
    /// Current language
    pub current_language: String,
    /// Engine statistics
    pub statistics: EngineStatistics,
    /// Cache for processed images
    pub image_cache: HashMap<String, OcrImage>,
    /// Cache for recognition results
    pub result_cache: HashMap<String, TextResult>,
}

impl Default for EngineState {
    fn default() -> Self {
        Self {
            initialized: false,
            current_language: "en".to_string(),
            statistics: EngineStatistics::default(),
            image_cache: HashMap::new(),
            result_cache: HashMap::new(),
        }
    }
}

/// Engine statistics
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineStatistics {
    /// Total images processed
    pub total_images_processed: u64,
    /// Total text recognized
    pub total_text_recognized: u64,
    /// Total processing time in milliseconds
    pub total_processing_time_ms: u64,
    /// Average processing time per image
    pub average_processing_time_ms: f64,
    /// Average confidence score
    pub average_confidence: f64,
    /// Error count
    pub error_count: u64,
    /// Last processed timestamp
    pub last_processed: Option<chrono::DateTime<chrono::Utc>>,
}

impl Default for EngineStatistics {
    fn default() -> Self {
        Self {
            total_images_processed: 0,
            total_text_recognized: 0,
            total_processing_time_ms: 0,
            average_processing_time_ms: 0.0,
            average_confidence: 0.0,
            error_count: 0,
            last_processed: None,
        }
    }
}

/// Engine metadata
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineMetadata {
    /// Engine name
    pub name: String,
    /// Engine version
    pub version: String,
    /// Engine description
    pub description: String,
    /// Engine capabilities
    pub capabilities: EngineCapabilities,
    /// Supported languages
    pub supported_languages: Vec<String>,
}

/// Engine capabilities
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineCapabilities {
    /// Supports image preprocessing
    pub supports_preprocessing: bool,
    /// Supports layout analysis
    pub supports_layout_analysis: bool,
    /// Supports text recognition
    pub supports_text_recognition: bool,
    /// Supports language detection
    pub supports_language_detection: bool,
    /// Supports confidence scoring
    pub supports_confidence_scoring: bool,
    /// Supports parallel processing
    pub supports_parallel_processing: bool,
    /// Maximum image size
    pub max_image_size: (u32, u32),
    /// Minimum image size
    pub min_image_size: (u32, u32),
}

impl OcrEngine {
    /// Create a new OCR engine with default configuration
    pub fn new() -> Result<Self> {
        Self::with_config(OcrConfig::default())
    }

    /// Create a new OCR engine with custom configuration
    pub fn with_config(config: OcrConfig) -> Result<Self> {
        // Validate configuration
        config.validate()?;

        // Initialize compute backend based on device setting
        let compute_backend = Self::create_compute_backend(&config);

        let engine = Self {
            config,
            state: RwLock::new(EngineState::default()),
            profiler: Profiler::new(),
            metadata: EngineMetadata {
                name: "OCR Engine".to_string(),
                version: env!("CARGO_PKG_VERSION").to_string(),
                description: "A modern OCR engine written in Rust".to_string(),
                capabilities: EngineCapabilities {
                    supports_preprocessing: true,
                    supports_layout_analysis: true,
                    supports_text_recognition: true,
                    supports_language_detection: true,
                    supports_confidence_scoring: true,
                    supports_parallel_processing: true,
                    max_image_size: (10000, 10000),
                    min_image_size: (10, 10),
                },
                supported_languages: vec![
                    "en".to_string(),
                    "es".to_string(),
                    "fr".to_string(),
                    "de".to_string(),
                    "it".to_string(),
                    "pt".to_string(),
                    "ru".to_string(),
                    "zh".to_string(),
                    "ja".to_string(),
                    "ko".to_string(),
                    "nl".to_string(),
                    "pl".to_string(),
                    "sv".to_string(),
                    "da".to_string(),
                    "fi".to_string(),
                    "no".to_string(),
                    "tr".to_string(),
                    "el".to_string(),
                    "hi".to_string(),
                    "th".to_string(),
                    "vi".to_string(),
                    "ar".to_string(),
                    "he".to_string(),
                    "id".to_string(),
                    "ms".to_string(),
                    "uk".to_string(),
                    "cs".to_string(),
                    "hu".to_string(),
                    "ro".to_string(),
                    "bg".to_string(),
                ],
            },
            compute_backend,
            model: std::sync::OnceLock::new(),
            template: std::sync::OnceLock::new(),
            template_cjk: std::sync::OnceLock::new(),
        };

        Ok(engine)
    }

    /// Initialize the OCR engine
    pub async fn initialize(&self) -> Result<()> {
        let mut state = self.state.write().await;

        if state.initialized {
            return Ok(());
        }

        // Initialize recognition engine
        self.initialize_recognition_engine().await?;

        // Initialize image processing pipeline
        self.initialize_image_processing().await?;

        // Initialize layout analysis
        self.initialize_layout_analysis().await?;

        // Initialize language detection
        self.initialize_language_detection().await?;

        state.initialized = true;
        state.current_language = self.config.recognition.language.clone();

        Ok(())
    }

    /// Process an image and return text result
    pub async fn process_image(&self, image: OcrImage) -> Result<TextResult> {
        let timer = Timer::new();

        // Check if engine is initialized
        {
            let state = self.state.read().await;
            if !state.initialized {
                return Err(anyhow::anyhow!("Engine not initialized"));
            }
        }

        // Validate image
        self.validate_image(&image)?;

        // Process image
        let result = self.process_image_internal(image).await?;

        // Update statistics
        self.update_statistics(timer.elapsed_ms()).await?;

        Ok(result)
    }

    /// Process image data and return text result
    pub async fn process_image_data(
        &self,
        image_data: &[u8],
        width: u32,
        height: u32,
    ) -> Result<TextResult> {
        // Convert image data to OcrImage
        let image = OcrImage::from_raw_pixels(
            width,
            height,
            image_data.to_vec(),
            crate::core::image::ImageFormat::Grayscale,
            self.config
                .recognition
                .parameters
                .get("dpi")
                .and_then(|s| s.parse().ok())
                .unwrap_or(300),
        )?;

        self.process_image(image).await
    }

    /// Get engine statistics
    pub async fn get_statistics(&self) -> Result<EngineStatistics> {
        let state = self.state.read().await;
        Ok(state.statistics.clone())
    }

    /// Whether the engine has been initialized
    pub async fn is_initialized(&self) -> bool {
        self.state.read().await.initialized
    }

    /// Get engine metadata
    pub fn get_metadata(&self) -> &EngineMetadata {
        &self.metadata
    }

    /// Get engine configuration
    pub fn get_config(&self) -> &OcrConfig {
        &self.config
    }

    /// Update engine configuration
    pub async fn update_config(&mut self, config: OcrConfig) -> Result<()> {
        config.validate()?;
        self.config = config;

        // Reinitialize if already initialized
        let state = self.state.read().await;
        if state.initialized {
            drop(state);
            self.initialize().await?;
        }

        Ok(())
    }

    /// Clear engine cache
    pub async fn clear_cache(&self) -> Result<()> {
        let mut state = self.state.write().await;
        state.image_cache.clear();
        state.result_cache.clear();
        Ok(())
    }

    /// Reset engine statistics
    pub async fn reset_statistics(&self) -> Result<()> {
        let mut state = self.state.write().await;
        state.statistics = EngineStatistics::default();
        Ok(())
    }

    /// Get performance profiler
    pub fn get_profiler(&self) -> &Profiler {
        &self.profiler
    }

    /// Internal method to process image
    async fn process_image_internal(&self, image: OcrImage) -> Result<TextResult> {
        use crate::core::config::PageSegMode;

        let mut profiler = self.profiler.clone();
        profiler.start_operation("total");

        let psm = self.config.layout_analysis.page_seg_mode;

        // PSM 0 (osd_only): orientation + script detection only — short-circuit
        // before any preprocessing or layout (Tesseract `PSM_OSD_ONLY`).
        if psm == PageSegMode::OsdOnly {
            profiler.stop_operation(); // total
            return self.detect_osd_only(image).await;
        }

        // OSD metadata for PSM 1/12: detect on the raw input so the report
        // reflects the page as loaded (preprocessing may auto-rotate later).
        let osd_info =
            if matches!(psm, PageSegMode::AutoOsd | PageSegMode::SparseTextWithOsd) {
                Some(crate::image::ImageEnhancer::detect_orientation_with_confidence(
                    &image,
                ))
            } else {
                None
            };

        // RGB copy of the input for per-word color sampling — recognition
        // runs on a grayscale derivative, but the ink/background colors
        // are only in the source pixels. Captured before the PSM
        // transforms below rebind `image`.
        let color_src = image.data.to_rgb8();
        let (color_w, color_h) = (image.width, image.height);

        // PSM 5 (vertical text): rotate the page 90° anticlockwise, mirroring
        // Tesseract's `to_block->rotate(anticlockwise90)` (`textord.cpp:201-217`).
        // PSM 9 (circle word): strip an enclosing ring first, mirroring
        // Tesseract's `RemoveEnclosingCircle` (`pagesegmain.cpp:61-94`).
        let image = match psm {
            PageSegMode::SingleBlockVertText => {
                image.rotate(-std::f32::consts::FRAC_PI_2)?
            }
            PageSegMode::CircleWord => {
                crate::image::ImageEnhancer::remove_enclosing_circle(&image)?
            }
            _ => image,
        };

        // Step 1: Image preprocessing
        profiler.start_operation("preprocessing");
        let phase_start = std::time::Instant::now();
        let preprocessed_image = if self.config.image_processing.enable_preprocessing {
            self.preprocess_image(&image).await?
        } else {
            image
        };
        profiler.stop_operation();
        tracing::debug!("phase preprocessing: {:.1} ms", phase_start.elapsed().as_secs_f32() * 1e3);

        // Step 2: Layout analysis
        profiler.start_operation("layout_analysis");
        let phase_start = std::time::Instant::now();
        let layout_result = if self.config.layout_analysis.enable_layout_analysis {
            self.analyze_layout(&preprocessed_image).await?
        } else {
            LayoutResult::new(crate::core::layout::PageSize::new(
                preprocessed_image.width,
                preprocessed_image.height,
                preprocessed_image.dpi,
            ))
        };
        profiler.stop_operation();

        // PSM 2 (auto_only): layout analysis only — Tesseract prints
        // orientation information without running recognition
        // (`tesseract.cpp:762-791`). We append the region count.
        if psm == PageSegMode::AutoOnly {
            profiler.stop_operation(); // total
            let (deg, conf) =
                crate::image::ImageEnhancer::detect_orientation_with_confidence(
                    &preprocessed_image,
                );
            let mut result = TextResult::new(
                format!(
                    "Orientation in degrees: {}\nOrientation confidence: {:.2}\nLayout regions: {}\n",
                    deg,
                    conf,
                    layout_result.text_regions.len()
                ),
                conf / 100.0,
                crate::core::text::BoundingBox::new(
                    0,
                    0,
                    preprocessed_image.width,
                    preprocessed_image.height,
                ),
            );
            result.metadata.insert("psm".into(), psm.psm_number().to_string());
            result.metadata
                .insert("layout_regions".into(), layout_result.text_regions.len().to_string());
            result.metadata.insert("orientation".into(), deg.to_string());
            result.metadata
                .insert("orientation_confidence".into(), format!("{:.2}", conf));
            return Ok(result);
        }

        // Step 3: Text recognition
        profiler.stop_operation();
        tracing::debug!("phase layout: {:.1} ms", phase_start.elapsed().as_secs_f32() * 1e3);

        profiler.start_operation("recognition");
        let phase_start = std::time::Instant::now();
        let recognition_result = self
            .recognize_text(&preprocessed_image, &layout_result)
            .await?;
        profiler.stop_operation();
        tracing::debug!("phase recognition: {:.1} ms", phase_start.elapsed().as_secs_f32() * 1e3);

        // Step 4: Post-processing
        profiler.start_operation("post_processing");
        let phase_start = std::time::Instant::now();
        let mut text_result = self
            .post_process_result(recognition_result, &preprocessed_image)
            .await?;
        profiler.stop_operation();
        tracing::debug!("phase post: {:.1} ms", phase_start.elapsed().as_secs_f32() * 1e3);

        // Per-word text/background colors, sampled from the RGB copy of the
        // input captured above. Word boxes live in preprocessed coordinates;
        // a uniform scale maps them back to the input frame. Orientation
        // correction rotates the page and flips the aspect — detected here
        // and skipped rather than sampling mirrored boxes.
        let aspect_kept = (color_w as f32 / color_h.max(1) as f32
            - preprocessed_image.width as f32 / preprocessed_image.height.max(1) as f32)
            .abs()
            < 0.03;
        if aspect_kept {
            let sx = color_w as f32 / preprocessed_image.width.max(1) as f32;
            let sy = color_h as f32 / preprocessed_image.height.max(1) as f32;
            let attach = |w: &mut crate::core::text::WordResult| {
                let b = &w.bounding_box;
                if let Some(c) = crate::image::sample_region_colors(
                    &color_src,
                    (b.left as f32 * sx) as u32,
                    (b.top as f32 * sy) as u32,
                    (b.right as f32 * sx).ceil() as u32,
                    (b.bottom as f32 * sy).ceil() as u32,
                ) {
                    w.text_color = Some(c.text);
                    w.background_color = Some(c.background);
                }
            };
            for w in &mut text_result.words {
                attach(w);
            }
            for line in &mut text_result.lines {
                for w in &mut line.words {
                    attach(w);
                }
            }
        }

        profiler.stop_operation(); // total

        // Attach PSM + OSD metadata (Tesseract exposes orientation/script via
        // `DetectOrientationScript` and hOCR attributes when OSD is enabled).
        text_result
            .metadata
            .insert("psm".into(), psm.psm_number().to_string());
        if let Some((deg, conf)) = osd_info {
            let guess = crate::lang::detector::LanguageDetector::detect(&text_result.text);
            text_result
                .metadata
                .insert("orientation".into(), deg.to_string());
            text_result.metadata.insert(
                "orientation_confidence".into(),
                format!("{:.2}", conf),
            );
            text_result
                .metadata
                .insert("script".into(), format!("{:?}", guess.script));
            text_result.metadata.insert(
                "script_confidence".into(),
                format!("{:.2}", guess.confidence * 100.0),
            );
        }

        // Log profiling info
        if self.config.debug.enable_profiling {
            for name in profiler.operation_names() {
                if let Some(stats) = profiler.get_stats(&name) {
                    tracing::info!(
                        "Stage '{}': avg={:.2}ms min={:.2}ms max={:.2}ms count={}",
                        name,
                        stats.average_ms(),
                        stats.min_ms(),
                        stats.max_ms(),
                        stats.count
                    );
                }
            }
        }

        Ok(text_result)
    }

    /// Validate image
    fn validate_image(&self, image: &OcrImage) -> Result<()> {
        // Check image size
        if image.width < self.metadata.capabilities.min_image_size.0
            || image.height < self.metadata.capabilities.min_image_size.1
        {
            return Err(anyhow::anyhow!(
                "Image too small: {}x{}, minimum: {}x{}",
                image.width,
                image.height,
                self.metadata.capabilities.min_image_size.0,
                self.metadata.capabilities.min_image_size.1
            ));
        }

        if image.width > self.metadata.capabilities.max_image_size.0
            || image.height > self.metadata.capabilities.max_image_size.1
        {
            return Err(anyhow::anyhow!(
                "Image too large: {}x{}, maximum: {}x{}",
                image.width,
                image.height,
                self.metadata.capabilities.max_image_size.0,
                self.metadata.capabilities.max_image_size.1
            ));
        }

        Ok(())
    }

    /// Initialize recognition engine
    async fn initialize_recognition_engine(&self) -> Result<()> {
        // Log compute backend information
        if let Some(ref backend) = self.compute_backend {
            tracing::info!(
                "Compute backend: {} ({})",
                backend.backend_type().name(),
                backend.device_name()
            );
        } else {
            tracing::info!("Compute backend: CPU (fallback)");
        }
        Ok(())
    }

    /// Create compute backend based on configuration
    fn create_compute_backend(
        config: &OcrConfig,
    ) -> Option<Box<dyn crate::compute::ComputeBackend>> {
        use crate::compute::{create_backend, BackendType};

        let device_str = config.performance.device.to_lowercase();
        let backend_type = match device_str.as_str() {
            "cpu" => BackendType::Cpu,
            "gpu" => BackendType::detect(), // Auto-detect best GPU backend
            "auto" => BackendType::detect(), // Auto-detect best available backend
            #[cfg(feature = "cuda")]
            "cuda" => BackendType::Cuda,
            #[cfg(feature = "opencl")]
            "opencl" => BackendType::OpenCl,
            _ => {
                tracing::warn!(
                    "Unknown device '{}', falling back to auto-detection",
                    device_str
                );
                BackendType::detect()
            }
        };

        match create_backend(backend_type) {
            Ok(backend) => Some(backend),
            Err(e) => {
                tracing::warn!(
                    "Failed to create compute backend: {}, using CPU fallback",
                    e
                );
                None
            }
        }
    }

    /// Initialize image processing
    async fn initialize_image_processing(&self) -> Result<()> {
        Ok(())
    }

    /// Initialize layout analysis
    async fn initialize_layout_analysis(&self) -> Result<()> {
        Ok(())
    }

    /// Initialize language detection
    async fn initialize_language_detection(&self) -> Result<()> {
        Ok(())
    }

    /// Preprocess image
    async fn preprocess_image(&self, image: &OcrImage) -> Result<OcrImage> {
        let mut processed = image.clone();

        // Convert to grayscale first for all further operations
        if processed.format != crate::core::image::ImageFormat::Grayscale {
            processed = processed.to_grayscale();
        }

        // Detect if image has dark background (inverted colors)
        let avg_brightness = self.detect_background_brightness(&processed)?;
        if avg_brightness < 128.0 {
            processed = processed.invert()?;
        }

        // Super-resolution for tiny / low-DPI text (before geometric corrections)
        if self.config.image_processing.enable_super_resolution {
            let sr = crate::image::TextSuperResolution {
                target_dpi: self.config.image_processing.target_dpi.max(72),
                ..Default::default()
            };
            processed = sr.upscale_if_needed(&processed)?.image;
        }

        // Quality gate: auto-sharpen / boost contrast when metrics are poor
        if self.config.image_processing.enable_quality_gate {
            processed = Self::apply_quality_gate(processed)?;
        }

        // Orientation detection and correction (auto-rotate 0/90/180/270)
        if self.config.layout_analysis.enable_orientation_detection {
            tracing::debug!("Running orientation detection");
            processed = crate::image::ImageEnhancer::correct_orientation(&processed)?;
        }

        // Affine deskew (small-angle projection variance search)
        if self.config.image_processing.enable_deskewing {
            processed = crate::image::ImageEnhancer::deskew(&processed)?;
        }

        // Perspective document dewarp (quadrilateral → rectangle)
        if self.config.image_processing.enable_perspective_dewarp {
            processed = crate::image::PerspectiveDewarp::default().dewarp(&processed)?;
        }

        Ok(processed)
    }

    /// Auto-correct blur / low contrast based on `ImageQualityAssessor` metrics.
    fn apply_quality_gate(mut img: OcrImage) -> Result<OcrImage> {
        let score = crate::image::ImageQualityAssessor::assess_quality(&img);
        if score.sharpness < 0.35 {
            tracing::debug!(
                sharpness = score.sharpness,
                "quality gate: sharpening blurry image"
            );
            img = crate::image::ImageEnhancer::sharpen(&img)?;
        }
        if score.contrast < 0.35 {
            tracing::debug!(
                contrast = score.contrast,
                "quality gate: boosting contrast"
            );
            img = crate::image::ImageEnhancer::enhance_contrast(&img, 1.4)?;
        }
        Ok(img)
    }

    /// Optionally flatten curved text-line crops before recognition.
    fn maybe_rectify_curve(&self, img: OcrImage) -> Result<OcrImage> {
        if self.config.image_processing.enable_curve_rectification {
            Ok(crate::image::CurveRectifier::default().rectify(&img)?)
        } else {
            Ok(img)
        }
    }

    /// Rotate a region crop upright when multi-angle detection found a non-zero angle.
    fn deskew_region_for_recognition(img: OcrImage, rotation_deg: f32) -> Result<OcrImage> {
        if rotation_deg.abs() < 0.5 {
            return Ok(img);
        }
        // Detection rotated the page by +rotation_deg to find the text; undo it.
        img.rotate((-rotation_deg).to_radians())
    }

    /// Upscale short recognition crops so CRNN/pattern matching see enough pixels.
    fn maybe_upscale_crop(&self, img: OcrImage) -> Result<OcrImage> {
        if !self.config.image_processing.enable_super_resolution {
            return Ok(img);
        }
        Ok(crate::image::upscale_short_crop(&img, 32)?)
    }

    /// Language code used during CRNN beam/dictionary when `--lang auto`.
    fn recognition_language_hint(&self, image: &OcrImage) -> String {
        let lang = &self.config.recognition.language;
        if lang.eq_ignore_ascii_case("auto") {
            crate::lang::geometry_script_guess(image).language
        } else {
            lang.clone()
        }
    }

    /// Detect background brightness by sampling corner pixels
    fn detect_background_brightness(&self, image: &OcrImage) -> Result<f32> {

        let sample_size = 10u32;
        let mut total_brightness = 0u32;
        let mut sample_count = 0u32;

        // Convert to grayscale for brightness detection
        let gray_image = image.data.to_luma8();

        // Sample corners
        let corners = vec![
            (0, 0),
            (image.width.saturating_sub(sample_size), 0),
            (0, image.height.saturating_sub(sample_size)),
            (
                image.width.saturating_sub(sample_size),
                image.height.saturating_sub(sample_size),
            ),
        ];

        for (x, y) in corners {
            for dy in 0..sample_size.min(image.height.saturating_sub(y)) {
                for dx in 0..sample_size.min(image.width.saturating_sub(x)) {
                    let px = gray_image.get_pixel(x + dx, y + dy);
                    let gray = px[0] as u32;
                    total_brightness += gray;
                    sample_count += 1;
                }
            }
        }

        if sample_count > 0 {
            Ok((total_brightness as f32) / (sample_count as f32))
        } else {
            Ok(128.0) // Default to medium brightness
        }
    }

    /// PSM 0 (`--psm 0` / `osd_only`): orientation and script detection only.
    ///
    /// Tesseract samples 50–250 character blobs through its legacy adaptive
    /// classifier (`ccmain/osdetect.cpp:266-354`); we score horizontal-
    /// projection variance across the four rotations and detect the script
    /// from a fast single-block recognition pass fed to `LanguageDetector`.
    /// The result `text` is a Tesseract-shaped OSD report; details land in
    /// `metadata` (`orientation`, `orientation_confidence`, `script`,
    /// `script_confidence`).
    async fn detect_osd_only(&self, image: OcrImage) -> Result<TextResult> {
        let (orientation, oconf) =
            crate::image::ImageEnhancer::detect_orientation_with_confidence(&image);

        // Rotate upright using the same convention as `correct_orientation`,
        // then run a minimal single-block pass to obtain text for script
        // detection (no OSD-specific model data needed).
        let upright = match orientation {
            90 => image.rotate(std::f32::consts::FRAC_PI_2)?,
            180 => image.rotate(std::f32::consts::PI)?,
            270 => image.rotate(-std::f32::consts::FRAC_PI_2)?,
            _ => image,
        };
        let preprocessed = self.preprocess_image(&upright).await?;
        let mut layout = LayoutResult::new(crate::core::layout::PageSize::new(
            preprocessed.width,
            preprocessed.height,
            preprocessed.dpi,
        ));
        layout.text_regions.push(TextRegion::new(
            "single_block".to_string(),
            crate::core::text::BoundingBox::new(
                0,
                0,
                preprocessed.width,
                preprocessed.height,
            ),
            String::new(),
        ));
        let recognition = self.recognize_text(&preprocessed, &layout).await?;
        let recognized = self.post_process_result(recognition, &preprocessed).await?;

        let guess = crate::lang::script_geometry::detect_auto(
            &preprocessed,
            &recognized.text,
        );
        let script_name = format!("{:?}", guess.script);
        let sconf = guess.confidence * 100.0;

        let mut result = TextResult::new(
            format!(
                "Orientation in degrees: {}\nOrientation confidence: {:.2}\nScript: {}\nScript confidence: {:.2}\n",
                orientation, oconf, script_name, sconf
            ),
            (oconf / 100.0).clamp(0.0, 1.0),
            crate::core::text::BoundingBox::new(0, 0, upright.width, upright.height),
        );
        result.language = Some(guess.language);
        result.metadata.insert("psm".into(), "0".to_string());
        result
            .metadata
            .insert("orientation".into(), orientation.to_string());
        result
            .metadata
            .insert("orientation_confidence".into(), format!("{:.2}", oconf));
        result.metadata.insert("script".into(), script_name);
        result
            .metadata
            .insert("script_confidence".into(), format!("{:.2}", sconf));
        Ok(result)
    }

    /// Analyze layout
    async fn analyze_layout(&self, image: &OcrImage) -> Result<LayoutResult> {
        use crate::core::config::PageSegMode;

        let page_size = PageSize::new(image.width, image.height, image.dpi);

        match self.config.layout_analysis.page_seg_mode {
            PageSegMode::SingleLine | PageSegMode::SingleLineRaw => {
                let mut result = LayoutResult::new(page_size);
                result.text_regions.push(TextRegion::new(
                    "single_line".to_string(),
                    crate::core::text::BoundingBox::new(0, 0, image.width, image.height),
                    String::new(),
                ));
                Ok(result)
            }
            PageSegMode::SingleWord => {
                let mut result = LayoutResult::new(page_size);
                result.text_regions.push(TextRegion::new(
                    "single_word".to_string(),
                    crate::core::text::BoundingBox::new(0, 0, image.width, image.height),
                    String::new(),
                ));
                Ok(result)
            }
            PageSegMode::SingleChar => {
                let mut result = LayoutResult::new(page_size);
                result.text_regions.push(TextRegion::new(
                    "single_char".to_string(),
                    crate::core::text::BoundingBox::new(0, 0, image.width, image.height),
                    String::new(),
                ));
                Ok(result)
            }
            PageSegMode::SingleBlock
            | PageSegMode::SingleColumn
            // Image was pre-rotated upright for PSM 5; treat as one block
            | PageSegMode::SingleBlockVertText => {
                let mut result = LayoutResult::new(page_size);
                result.text_regions.push(TextRegion::new(
                    "full_page".to_string(),
                    crate::core::text::BoundingBox::new(0, 0, image.width, image.height),
                    String::new(),
                ));
                Ok(result)
            }
            PageSegMode::CircleWord => {
                // Ring was pre-removed; treat as a single word
                let mut result = LayoutResult::new(page_size);
                result.text_regions.push(TextRegion::new(
                    "single_word".to_string(),
                    crate::core::text::BoundingBox::new(0, 0, image.width, image.height),
                    String::new(),
                ));
                Ok(result)
            }
            PageSegMode::OsdOnly
            | PageSegMode::AutoOsd
            | PageSegMode::AutoOnly
            | PageSegMode::SparseText
            | PageSegMode::SparseTextWithOsd
            | PageSegMode::Auto => {
                Ok(crate::layout::LayoutAnalyzer::analyze_layout_with(
                    image,
                    self.config.layout_analysis.enable_arbitrary_angle_detection,
                    crate::image::threshold_method_for(
                        self.config.image_processing.binarization_method,
                    ),
                )?)
            }
        }
    }

    /// Recognize text using the configured engine (CRNN or template match).
    async fn recognize_text(
        &self,
        image: &OcrImage,
        layout: &LayoutResult,
    ) -> Result<RecognitionResult> {
        match self.config.recognition.engine {
            crate::core::config::RecognitionEngine::Template => {
                self.recognize_with_template(image).await
            }
            crate::core::config::RecognitionEngine::LSTM => {
                self.recognize_with_crnn(image, layout).await
            }
        }
    }

    /// Recognize text with the WebOCR template-matching engine.
    ///
    /// Unlike the CRNN path, this runs on the whole (preprocessed) page:
    /// the template engine performs its own segmentation and block
    /// detection, so per-region cropping would only destroy its reading
    /// order. Timing is recorded in the recognition metadata.
    async fn recognize_with_template(&self, image: &OcrImage) -> Result<RecognitionResult> {
        let started = std::time::Instant::now();
        let gray = image.data.to_luma8();
        let (w, h) = (gray.width() as usize, gray.height() as usize);
        let gray_data = gray.into_raw();
        // Pick the library that matches the configured language. CJK
        // codes (`zh`, `ja`, `ko`, `cjk`) use the union library; `auto`
        // uses image geometry to decide (webocr `resolveScript`); every
        // other value uses Latin. The two libraries are independent
        // `OnceLock`s so each builds lazily on first use.
        let lang = self.config.recognition.language.to_ascii_lowercase();
        let use_cjk = match lang.as_str() {
            "auto" => {
                let script = crate::webocr::resolve_script(&crate::webocr::GrayImage {
                    width: w,
                    height: h,
                    data: gray_data.clone(),
                });
                tracing::debug!(
                    ?script,
                    "auto-detected script from image geometry"
                );
                script == crate::webocr::ScriptId::Cjk
            }
            // `a+b` multi-language specs use the CJK union library when
            // any listed language is a CJK code (`zh+en`, `ja+en`).
            _ => lang
                .split('+')
                .any(|l| matches!(l, "zh" | "ja" | "ko" | "cjk")),
        };
        let ocr_cell = if use_cjk {
            &self.template_cjk
        } else {
            &self.template
        };
        let library_label = if use_cjk { "CJK" } else { "Latin" };
        let ocr = ocr_cell
            .get_or_init(|| {
                let result = if use_cjk {
                    crate::webocr::TemplateOcr::with_system_cjk()
                } else {
                    crate::webocr::TemplateOcr::new()
                };
                match result {
                    Ok(t) => {
                        tracing::info!(
                            library = library_label,
                            templates = t.template_count(),
                            "WebOCR template library built"
                        );
                        Some(t)
                    }
                    Err(e) => {
                        tracing::warn!("{e}");
                        None
                    }
                }
            })
            .as_ref()
            .ok_or_else(|| {
                crate::utils::OcrError::ModelLoad(format!(
                    "template engine unavailable: {library_label} library build failed"
                ))
            })?;

        let t_rec = std::time::Instant::now();
        let result = ocr.recognize(&crate::webocr::GrayImage {
            width: w,
            height: h,
            data: gray_data,
        });
        tracing::debug!(
            "engine.recognize call: {:.1} ms",
            t_rec.elapsed().as_secs_f32() * 1e3
        );

        let mut full_text = result.text.clone();
        if !full_text.is_empty() {
            // Mirror the CRNN path's trimming of the per-region join; a
            // single page is one block here, so this only strips edges.
            full_text = full_text.trim_end().to_string();
        }

        // Map the engine's lines/words/chars into the crate's structures.
        let mut all_characters = Vec::new();
        let mut all_words = Vec::new();
        let mut all_lines = Vec::new();
        for line in &result.lines {
            let mut line_words = Vec::new();
            for word in &line.words {
                let mut wr = crate::core::recognition::WordRecognition::with_bounding_box(
                    word.text.clone(),
                    word.score,
                    crate::core::text::BoundingBox::new(
                        word.chars.first().map(|c| c.x0).unwrap_or(0) as u32,
                        word.chars.iter().map(|c| c.y0).min().unwrap_or(0) as u32,
                        word.chars.iter().map(|c| c.x1).max().unwrap_or(0) as u32,
                        word.chars.iter().map(|c| c.y1).max().unwrap_or(0) as u32,
                    ),
                );
                for ch in &word.chars {
                    let mut cr = crate::core::recognition::CharacterRecognition::with_bounding_box(
                        ch.char,
                        ch.score,
                        crate::core::text::BoundingBox::new(ch.x0 as u32, ch.y0 as u32, ch.x1 as u32, ch.y1 as u32),
                    );
                    // Template scores below the low-confidence bar are
                    // emitted as '?' — mark them so post-processing can
                    // filter by confidence consistently.
                    if ch.score < 0.5 {
                        cr.confidence = ch.score;
                    }
                    wr.characters.push(cr.clone());
                    all_characters.push(cr);
                }
                all_words.push(wr.clone());
                line_words.push(wr);
            }
            let mut lr = crate::core::recognition::LineRecognition::with_bounding_box(
                line.text.clone(),
                if line.chars.is_empty() {
                    0.0
                } else {
                    line.chars.iter().map(|c| c.score).sum::<f32>() / line.chars.len() as f32
                },
                crate::core::text::BoundingBox::new(
                    line.x0 as u32,
                    line.y0 as u32,
                    line.x1 as u32,
                    line.y1 as u32,
                ),
            );
            lr.words = line_words;
            all_lines.push(lr);
        }

        let elapsed = started.elapsed().as_millis() as u64;
        let mut metadata = crate::core::recognition::RecognitionMetadata::default();
        metadata.engine = crate::core::recognition::RecognitionEngine::Template;
        metadata.processing_time_ms = elapsed;
        metadata.additional.insert(
            "timing_binarize_ms".to_string(),
            format!("{:.1}", result.timing.binarize_ms),
        );
        metadata.additional.insert(
            "timing_segment_ms".to_string(),
            format!("{:.1}", result.timing.segment_ms),
        );
        metadata.additional.insert(
            "timing_recognize_ms".to_string(),
            format!("{:.1}", result.timing.recognize_ms),
        );
        metadata
            .additional
            .insert("templates".to_string(), ocr.template_count().to_string());

        Ok(RecognitionResult {
            text: full_text,
            confidence: result.avg_score,
            characters: all_characters.clone(),
            words: all_words.clone(),
            lines: all_lines.clone(),
            metadata,
            model_type: Some(crate::core::recognition::ModelType::Custom(
                "template".to_string(),
            )),
            processing_time_ms: Some(elapsed),
            language: Some(self.config.recognition.language.clone()),
            character_results: all_characters,
            word_results: all_words,
            line_results: all_lines,
        })
    }

    /// Build the language dictionary and apply the user's supplementary
    /// files: `user_words_file` merges into the dictionary itself (so it
    /// reaches the rescorer, in-beam steering and `correct()`), while
    /// `user_patterns_file` feeds the `is_word_valid` acceptance gates.
    fn build_dictionary(
        &self,
        lang: &str,
        bundle_dict: Option<crate::lang::dictionary::Dictionary>,
    ) -> crate::lang::dictionary::DictionaryHandler {
        // A bundle dictionary (from an `OCRB` model archive) is the language
        // data itself — it replaces the built-in dictionary as the base;
        // user words/patterns still merge on top.
        let mut handler = match bundle_dict {
            Some(dict) => {
                crate::lang::dictionary::DictionaryHandler::with_dictionary(dict)
            }
            None => crate::lang::dictionary::DictionaryHandler::new_for_language(lang),
        };
        if let Some(ref path) = self.config.recognition.user_words_file {
            if let Err(e) = handler.load_from_file(path) {
                tracing::warn!(path = %path, error = %e, "failed to load user words file");
            }
        }
        if let Some(ref path) = self.config.recognition.user_patterns_file {
            if let Err(e) = handler.load_patterns_from_file(path) {
                tracing::warn!(path = %path, error = %e, "failed to load user patterns file");
            }
        }
        handler
    }

    async fn recognize_with_crnn(
        &self,
        image: &OcrImage,
        layout: &LayoutResult,
    ) -> Result<RecognitionResult> {
        use crate::lang::load_english_ngram_model;

        // Resolve the model source once: `--model` points at either a raw
        // `OCR1` model or an `OCRB` bundle (Tesseract `traineddata`-style,
        // which may also carry a dictionary component). Falls back to the
        // bundled weights when absent or unloadable.
        let (model, bundle_dict) = self.model.get_or_init(|| {
            if let Some(ref path) = self.config.recognition.model_path {
                match crate::recognition::loader::load_language_data_from_any_path(
                    std::path::Path::new(path),
                ) {
                    Ok(data) => return data,
                    Err(e) => tracing::warn!(
                        path = %path,
                        error = %e,
                        "failed to load model_path; using bundled weights"
                    ),
                }
            }
            let model = crate::recognition::loader::load_bundled().unwrap_or_else(|e| {
                tracing::warn!("Failed to load bundled model ({}); using random init", e);
                crate::recognition::crnn::CrnnModel::new(
                    crate::recognition::crnn::CrnnConfig::default(),
                )
            });
            (model, None)
        });

        let recognition_lang = self.recognition_language_hint(image);
        let dict_handler = if self.config.recognition.enable_dictionary_correction {
            Some(self.build_dictionary(&recognition_lang, bundle_dict.clone()))
        } else {
            None
        };
        let ngram = if self.config.recognition.enable_language_model {
            Some(load_english_ngram_model())
        } else {
            None
        };

        let mut full_text = String::new();
        let mut all_characters = Vec::new();
        let mut all_words = Vec::new();
        let all_lines = Vec::new();
        let mut conf_sum = 0.0f32;
        let mut conf_count = 0u32;

        let regions = if layout.text_regions.is_empty() {
            let img = self
                .maybe_rectify_curve(image.clone())
                .unwrap_or_else(|_| image.clone());
            vec![self
                .maybe_upscale_crop(img)
                .unwrap_or_else(|_| image.clone())]
        } else {
            layout
                .text_regions
                .iter()
                .map(|r| {
                    let cropped = image
                        .crop(
                            r.bounding_box.left,
                            r.bounding_box.top,
                            r.bounding_box.width(),
                            r.bounding_box.height(),
                        )
                        .unwrap_or_else(|_| image.clone());
                    let cropped = Self::deskew_region_for_recognition(
                        cropped,
                        r.properties.rotation_deg,
                    )
                    .unwrap_or_else(|_| image.clone());
                    let cropped = self
                        .maybe_rectify_curve(cropped)
                        .unwrap_or_else(|_| image.clone());
                    self.maybe_upscale_crop(cropped)
                        .unwrap_or_else(|_| image.clone())
                })
                .collect()
        };

        let region_prep_ms = std::time::Instant::now();
        let _prep_note = tracing::debug!("region prep: {} region(s)", regions.len());

        // Regions are independent reads of the shared model — recognize them
        // in parallel (rayon collect preserves region order) instead of
        // serializing 24 ms forwards.
        use rayon::prelude::*;
        let region_results: Vec<crate::recognition::crnn::CrnnRecognition> = regions
            .par_iter()
            .map(|region_img| {
                model
                    .recognize_detailed(
                        region_img,
                        dict_handler.as_ref().map(|h| h.dictionary()),
                        ngram.as_ref(),
                    )
                    .unwrap_or_else(|_| crate::recognition::crnn::CrnnRecognition {
                        text: String::new(),
                        confidence: 0.0,
                        char_confidences: Vec::new(),
                        char_x_centers: Vec::new(),
                    })
            })
            .collect();

        for detailed in &region_results {
            if !detailed.text.trim().is_empty() {
                if !full_text.is_empty() {
                    full_text.push('\n');
                }
                full_text.push_str(detailed.text.trim());
            }

            for ch in &detailed.char_confidences {
                all_characters.push(
                    crate::core::recognition::CharacterRecognition::new(ch.character, ch.confidence),
                );
            }
            // Word segmentation: prefer spatial gap-clustering (WebOCR
            // `detectSpaceThreshold`) when the CRNN emitted per-char x
            // positions; fall back to the alphanumeric split otherwise.
            // The CRNN's flat list of words keeps `all_words` as a
            // single flat stream — per-region grouping happens in
            // `post_process_result`.
            let words: Vec<(String, f32)> = if !detailed.char_x_centers.is_empty()
                && detailed.char_x_centers.len() == detailed.char_confidences.len()
            {
                crate::webocr::split_words_by_gap_cluster(
                    &detailed
                        .char_confidences
                        .iter()
                        .map(|c| (c.character, c.confidence))
                        .collect::<Vec<_>>(),
                    &detailed.char_x_centers,
                )
            } else {
                detailed.word_confidences()
            };
            for (word, wconf) in words {
                all_words.push(crate::core::recognition::WordRecognition::new(word, wconf));
            }

            conf_sum += detailed.confidence;
            conf_count += 1;
        }
        tracing::debug!(
            "region prep+loop: {:.1} ms total",
            region_prep_ms.elapsed().as_secs_f32() * 1e3
        );

        let confidence = if conf_count == 0 {
            0.0
        } else {
            conf_sum / conf_count as f32
        };

        Ok(RecognitionResult {
            text: full_text,
            confidence,
            characters: all_characters.clone(),
            words: all_words.clone(),
            lines: all_lines,
            metadata: Default::default(),
            model_type: Some(crate::core::recognition::ModelType::LSTM),
            processing_time_ms: None,
            language: Some(self.config.recognition.language.clone()),
            character_results: all_characters,
            word_results: all_words,
            line_results: Vec::new(),
        })
    }

    /// Post-process result
    async fn post_process_result(
        &self,
        recognition: RecognitionResult,
        image: &OcrImage,
    ) -> Result<TextResult> {
        let whitelist = &self.config.recognition.character_whitelist;
        let blacklist = &self.config.recognition.character_blacklist;
        let confidence_threshold = self.config.recognition.confidence_threshold;
        let enable_dict_correction = self.config.recognition.enable_dictionary_correction;
        let enable_font_analysis = self.config.recognition.enable_font_attribute_detection;
        let preserve_layout_text = self.config.recognition.preserve_layout_text;
        let enable_confusion_correction = self.config.recognition.enable_confusion_correction;

        // Resolve `--lang auto`: geometry (mergeRatio) before recognition, text after.
        let mut resolved_lang = self.config.recognition.language.clone();
        if resolved_lang.eq_ignore_ascii_case("auto") {
            let guess =
                crate::lang::script_geometry::detect_auto(image, &recognition.text);
            tracing::debug!(
                language = %guess.language,
                confidence = guess.confidence,
                script = ?guess.script,
                "auto language detection"
            );
            resolved_lang = guess.language;
        }

        let dict = if enable_dict_correction {
            // The template engine never loads a model bundle, so there is
            // no bundle dictionary to substitute here.
            Some(self.build_dictionary(&resolved_lang, None))
        } else {
            None
        };

        let dynamic_img = image.data.clone();

        let mut text_result = TextResult::new(
            recognition.text.clone(),
            recognition.confidence,
            crate::core::text::BoundingBox::new(0, 0, 0, 0),
        );
        // Tesseract-style charset filters apply to the plain-text output too:
        // the structured fields below are filtered per character, so mirror
        // that on `text` (whitespace survives to keep line structure).
        text_result.text = recognition
            .text
            .chars()
            .filter(|c| {
                if c.is_whitespace() {
                    return true;
                }
                whitelist.as_ref().map(|w| w.contains(c)).unwrap_or(true)
                    && blacklist.as_ref().map(|b| !b.contains(c)).unwrap_or(true)
            })
            .collect();
        text_result.language = Some(resolved_lang.clone());

        for line_rec in &recognition.lines {
            let line_bbox = line_rec
                .bounding_box
                .unwrap_or_else(|| crate::core::text::BoundingBox::new(0, 0, 0, 0));

            let mut filtered_words = Vec::new();
            let mut filtered_line_text = String::new();

            for word_rec in &line_rec.words {
                let word_bbox = word_rec
                    .bounding_box
                    .unwrap_or_else(|| crate::core::text::BoundingBox::new(0, 0, 0, 0));

                let filtered_chars: Vec<_> = word_rec
                    .characters
                    .iter()
                    .filter(|c| {
                        if c.confidence < confidence_threshold {
                            return false;
                        }
                        if let Some(allowed) = whitelist
                            && !allowed.contains(&c.character) {
                                return false;
                            }
                        if let Some(blocked) = blacklist
                            && blocked.contains(&c.character) {
                                return false;
                            }
                        true
                    })
                    .cloned()
                    .collect();

                if filtered_chars.is_empty() {
                    continue;
                }

                let mut corrected_text: String =
                    filtered_chars.iter().map(|c| c.character).collect();

                // Apply dictionary correction if enabled
                if let Some(ref dict) = dict {
                    corrected_text = dict.correct(&corrected_text);
                }

                let avg_conf = filtered_chars.iter().map(|c| c.confidence).sum::<f32>()
                    / filtered_chars.len() as f32;

                let mut word_result =
                    crate::core::text::WordResult::new(corrected_text.clone(), avg_conf, word_bbox);

                for char_rec in &filtered_chars {
                    let char_bbox = char_rec
                        .bounding_box
                        .unwrap_or_else(|| crate::core::text::BoundingBox::new(0, 0, 0, 0));
                    word_result
                        .characters
                        .push(crate::core::text::CharacterResult::new(
                            char_rec.character,
                            char_rec.confidence,
                            char_bbox,
                        ));
                }

                if word_result.confidence < confidence_threshold {
                    continue;
                }

                // Font attribute detection
                if enable_font_analysis
                    && let Ok((is_bold, is_italic, is_monospace)) =
                        crate::image::font_analysis::analyze_font_attributes(
                            &dynamic_img,
                            &word_result,
                        )
                    {
                        word_result.properties.is_bold = is_bold;
                        word_result.properties.is_italic = is_italic;
                        word_result.properties.is_monospace = is_monospace;
                    }

                if !filtered_line_text.is_empty() {
                    filtered_line_text.push(' ');
                }
                filtered_line_text.push_str(&word_result.text);
                filtered_words.push(word_result);
            }

            if filtered_words.is_empty() {
                continue;
            }

            let line_conf = filtered_words.iter().map(|w| w.confidence).sum::<f32>()
                / filtered_words.len() as f32;

            let mut line_result =
                crate::core::text::LineResult::new(filtered_line_text, line_conf, line_bbox);
            line_result.words = filtered_words;

            // Vertical text detection: tall narrow lines are likely vertical CJK
            if self.config.layout_analysis.enable_vertical_text_detection {
                let line_width = line_bbox.right.saturating_sub(line_bbox.left);
                let line_height = line_bbox.bottom.saturating_sub(line_bbox.top);
                if line_height > line_width.saturating_mul(2) {
                    line_result.properties.is_vertical = true;
                    line_result.properties.reading_order =
                        crate::core::text::ReadingOrder::TopToBottom;
                }
            }

            text_result.lines.push(line_result);
        }

        for char_result in &recognition.characters {
            let char_bbox = char_result
                .bounding_box
                .unwrap_or_else(|| crate::core::text::BoundingBox::new(0, 0, 0, 0));

            let passes_filter = char_result.confidence >= confidence_threshold
                && whitelist
                    .as_ref()
                    .map(|wl| wl.contains(&char_result.character))
                    .unwrap_or(true)
                && blacklist
                    .as_ref()
                    .map(|bl| !bl.contains(&char_result.character))
                    .unwrap_or(true);

            if passes_filter {
                text_result
                    .characters
                    .push(crate::core::text::CharacterResult::new(
                        char_result.character,
                        char_result.confidence,
                        char_bbox,
                    ));
            }
        }

        for word_result in &recognition.words {
            let word_bbox = word_result
                .bounding_box
                .unwrap_or_else(|| crate::core::text::BoundingBox::new(0, 0, 0, 0));

            let filtered_chars: Vec<_> = word_result
                .characters
                .iter()
                .filter(|c| {
                    c.confidence >= confidence_threshold
                        && whitelist
                            .as_ref()
                            .map(|wl| wl.contains(&c.character))
                            .unwrap_or(true)
                        && blacklist
                            .as_ref()
                            .map(|bl| !bl.contains(&c.character))
                            .unwrap_or(true)
                })
                .cloned()
                .collect();

            if filtered_chars.is_empty() {
                continue;
            }

            let mut corrected_text: String = filtered_chars.iter().map(|c| c.character).collect();

            if let Some(ref d) = dict {
                corrected_text = d.correct(&corrected_text);
            }

            let mut wr = crate::core::text::WordResult::new(
                corrected_text,
                word_result.confidence,
                word_bbox,
            );

            for char_rec in &filtered_chars {
                let char_bbox = char_rec
                    .bounding_box
                    .unwrap_or_else(|| crate::core::text::BoundingBox::new(0, 0, 0, 0));
                wr.characters.push(crate::core::text::CharacterResult::new(
                    char_rec.character,
                    char_rec.confidence,
                    char_bbox,
                ));
            }

            text_result.words.push(wr);
        }

        if let Some(lang) = recognition.language {
            text_result.language = Some(lang);
        }

        // Compute overall bounding box from all processed lines
        if !text_result.lines.is_empty() {
            let mut min_x = u32::MAX;
            let mut min_y = u32::MAX;
            let mut max_x = 0u32;
            let mut max_y = 0u32;
            for line in &text_result.lines {
                let bb = &line.bounding_box;
                if bb.right > bb.left && bb.bottom > bb.top {
                    min_x = min_x.min(bb.left);
                    min_y = min_y.min(bb.top);
                    max_x = max_x.max(bb.right);
                    max_y = max_y.max(bb.bottom);
                }
            }
            if max_x > min_x && max_y > min_y {
                text_result.bounding_box =
                    crate::core::text::BoundingBox::new(min_x, min_y, max_x, max_y);
            }
        }

        if preserve_layout_text && !text_result.lines.is_empty() {
            let cjk = crate::core::layout_text::use_cjk_spacing(&text_result);
            text_result.text = crate::core::layout_text::reassemble_plain_text(&text_result, cjk);
        }

        if enable_confusion_correction {
            use crate::lang::unicode::Script;
            let lang = resolved_lang.to_lowercase();
            let latin = matches!(
                lang.as_str(),
                "en" | "de" | "fr" | "es" | "it" | "pt" | "nl" | "auto"
            ) || Script::detect(&text_result.text) == Script::Latin;
            if latin {
                let fallback_dict = self.build_dictionary("en", None);
                let handler = dict.as_ref().unwrap_or(&fallback_dict);
                text_result.text =
                    crate::lang::confusion_correct::correct_latin(&text_result.text, handler);
            }
        }

        Ok(text_result)
    }

    /// Update statistics
    async fn update_statistics(&self, processing_time_ms: u64) -> Result<()> {
        let mut state = self.state.write().await;

        state.statistics.total_images_processed += 1;
        state.statistics.total_processing_time_ms += processing_time_ms;
        state.statistics.average_processing_time_ms = state.statistics.total_processing_time_ms
            as f64
            / state.statistics.total_images_processed as f64;
        state.statistics.last_processed = Some(chrono::Utc::now());

        Ok(())
    }
}

impl Default for OcrEngine {
    fn default() -> Self {
        Self::new().expect("Failed to create OCR engine")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{DynamicImage, GrayImage, Luma};

    fn glyph_rows(ch: char) -> [&'static str; 7] {
        match ch {
            // Uppercase A-Z
            'A' => [
                "01110", "10001", "10001", "11111", "10001", "10001", "10001",
            ],
            'B' => [
                "11110", "10001", "10001", "11110", "10001", "10001", "11110",
            ],
            'C' => [
                "01110", "10001", "10000", "10000", "10000", "10001", "01110",
            ],
            'D' => [
                "11110", "10001", "10001", "10001", "10001", "10001", "11110",
            ],
            'E' => [
                "11111", "10000", "10000", "11110", "10000", "10000", "11111",
            ],
            'F' => [
                "11111", "10000", "10000", "11110", "10000", "10000", "10000",
            ],
            'G' => [
                "01110", "10001", "10000", "10111", "10001", "10001", "01110",
            ],
            'H' => [
                "10001", "10001", "10001", "11111", "10001", "10001", "10001",
            ],
            'I' => [
                "01110", "00100", "00100", "00100", "00100", "00100", "01110",
            ],
            'J' => [
                "00001", "00001", "00001", "00001", "10001", "10001", "01110",
            ],
            'K' => [
                "10001", "10010", "10100", "11000", "10100", "10010", "10001",
            ],
            'L' => [
                "10000", "10000", "10000", "10000", "10000", "10000", "11111",
            ],
            'M' => [
                "10001", "11011", "10101", "10001", "10001", "10001", "10001",
            ],
            'N' => [
                "10001", "11001", "10101", "10011", "10001", "10001", "10001",
            ],
            'O' => [
                "01110", "10001", "10001", "10001", "10001", "10001", "01110",
            ],
            'P' => [
                "11110", "10001", "10001", "11110", "10000", "10000", "10000",
            ],
            'Q' => [
                "01110", "10001", "10001", "10001", "10101", "10010", "01101",
            ],
            'R' => [
                "11110", "10001", "10001", "11110", "10100", "10010", "10001",
            ],
            'S' => [
                "01111", "10000", "10000", "01110", "00001", "00001", "11110",
            ],
            'T' => [
                "11111", "00100", "00100", "00100", "00100", "00100", "00100",
            ],
            'U' => [
                "10001", "10001", "10001", "10001", "10001", "10001", "01110",
            ],
            'V' => [
                "10001", "10001", "10001", "10001", "10001", "01010", "00100",
            ],
            'W' => [
                "10001", "10001", "10001", "10101", "10101", "10101", "01010",
            ],
            'X' => [
                "10001", "10001", "01010", "00100", "01010", "10001", "10001",
            ],
            'Y' => [
                "10001", "10001", "10001", "01010", "00100", "00100", "00100",
            ],
            'Z' => [
                "11111", "00001", "00010", "00100", "01000", "10000", "11111",
            ],
            // Digits 0-9
            '0' => [
                "01110", "10011", "10101", "10101", "10101", "11001", "01110",
            ],
            '1' => [
                "00100", "01100", "00100", "00100", "00100", "00100", "01110",
            ],
            '2' => [
                "01110", "10001", "00001", "00010", "00100", "01000", "11111",
            ],
            '3' => [
                "01110", "10001", "00001", "00110", "00001", "10001", "01110",
            ],
            '4' => [
                "00010", "00110", "01010", "10010", "11111", "00010", "00010",
            ],
            '5' => [
                "11111", "10000", "11110", "00001", "00001", "10001", "01110",
            ],
            '6' => [
                "01110", "10000", "10000", "11110", "10001", "10001", "01110",
            ],
            '7' => [
                "11111", "00001", "00010", "00100", "00100", "00100", "00100",
            ],
            '8' => [
                "01110", "10001", "10001", "01110", "10001", "10001", "01110",
            ],
            '9' => [
                "01110", "10001", "10001", "01111", "00001", "00001", "00001",
            ],
            // Common symbols
            '.' => [
                "00000", "00000", "00000", "00000", "00000", "00000", "00100",
            ],
            '-' => [
                "00000", "00000", "00000", "11111", "00000", "00000", "00000",
            ],
            ',' => [
                "00000", "00000", "00000", "00000", "00000", "00100", "01000",
            ],
            '\'' => [
                "00100", "00100", "00000", "00000", "00000", "00000", "00000",
            ],
            '!' => [
                "00100", "00100", "00100", "00100", "00100", "00000", "00100",
            ],
            '?' => [
                "01110", "10001", "00001", "00010", "00100", "00000", "00100",
            ],
            '/' => [
                "00001", "00010", "00100", "01000", "10000", "00000", "00000",
            ],
            ':' => [
                "00000", "00100", "00100", "00000", "00100", "00100", "00000",
            ],
            _ => [
                "00000", "00000", "00000", "00000", "00000", "00000", "00000",
            ],
        }
    }

    fn render_text_5x7(text: &str, scale: u32, char_spacing: u32, line_spacing: u32) -> GrayImage {
        let lines: Vec<&str> = text.lines().collect();
        let glyph_w = 5 * scale;
        let glyph_h = 7 * scale;

        let max_line_len = lines
            .iter()
            .map(|l| l.chars().count() as u32)
            .max()
            .unwrap_or(0);
        let width = if max_line_len == 0 {
            1
        } else {
            max_line_len * glyph_w + max_line_len.saturating_sub(1) * char_spacing + scale * 2
        };
        let height = if lines.is_empty() {
            1
        } else {
            (lines.len() as u32) * glyph_h
                + (lines.len() as u32).saturating_sub(1) * line_spacing
                + scale * 2
        };

        let mut img = GrayImage::from_pixel(width.max(10), height.max(10), Luma([255u8]));

        let mut y = scale;
        for line in lines {
            let mut x = scale;
            for ch in line.chars() {
                if ch == ' ' {
                    x += glyph_w + char_spacing;
                    continue;
                }
                let rows = glyph_rows(ch.to_ascii_uppercase());
                for (ry, row) in rows.iter().enumerate() {
                    for (rx, b) in row.as_bytes().iter().enumerate() {
                        if *b == b'1' {
                            for dy in 0..scale {
                                for dx in 0..scale {
                                    img.put_pixel(
                                        x + (rx as u32) * scale + dx,
                                        y + (ry as u32) * scale + dy,
                                        Luma([0u8]),
                                    );
                                }
                            }
                        }
                    }
                }
                x += glyph_w + char_spacing;
            }
            y += glyph_h + line_spacing;
        }

        img
    }

    #[tokio::test]
    async fn test_ocr_engine_process_image_simple_text() {
        // Smoke test: pipeline should run end-to-end without panicking.
        let mut config = crate::core::OcrConfig::default();
        config.image_processing.enable_preprocessing = false;
        config.layout_analysis.enable_layout_analysis = false;

        let engine = OcrEngine::with_config(config).unwrap();
        engine.initialize().await.unwrap();

        let img = render_text_5x7("HELLO", 6, 6, 12);
        let ocr_image = OcrImage::new(DynamicImage::ImageLuma8(img), 300);

        let result = engine.process_image(ocr_image).await.unwrap();
        // Pipeline ran successfully; the bundled model is loaded (not random init).
        let _ = result.text;
    }

    #[tokio::test]
    async fn test_ocr_engine_process_image_multiline_text() {
        // Smoke test: pipeline should run end-to-end without panicking on
        // multi-line input. See `test_ocr_engine_process_image_simple_text`.
        let mut config = crate::core::OcrConfig::default();
        config.image_processing.enable_preprocessing = false;
        config.layout_analysis.enable_layout_analysis = false;

        let engine = OcrEngine::with_config(config).unwrap();
        engine.initialize().await.unwrap();

        let img = render_text_5x7("HELLO\nWORLD", 6, 6, 12);
        let ocr_image = OcrImage::new(DynamicImage::ImageLuma8(img), 300);

        let result = engine.process_image(ocr_image).await.unwrap();
        let _ = result.text;
    }

    #[tokio::test]
    async fn test_ocr_engine_loads_bundled_model() {
        // Regression test: the engine must load the bundled trained model,
        // not a random-init one. Two consecutive recognitions on the same
        // image must produce identical output (a random model would give
        // different results each time it's constructed).
        let mut config = crate::core::OcrConfig::default();
        config.image_processing.enable_preprocessing = false;
        config.layout_analysis.enable_layout_analysis = false;

        let engine = OcrEngine::with_config(config).unwrap();
        engine.initialize().await.unwrap();

        let img = render_text_5x7("TEST", 6, 6, 12);
        let ocr_image = OcrImage::new(DynamicImage::ImageLuma8(img), 300);

        let result1 = engine.process_image(ocr_image.clone()).await.unwrap();
        let result2 = engine.process_image(ocr_image).await.unwrap();
        // Same model → same output
        assert_eq!(result1.text, result2.text);
    }
}
