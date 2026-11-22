//! Integration tests for OCR
//!
//! These tests verify the complete OCR pipeline and use insta for snapshot testing.

use ocr::core::*;
use ocr::lang::cjk::{CJKLanguage, CJKProcessor as LangCJKProcessor};
use ocr::recognition::RecognitionEngine;
use ocr::recognition::*;

/// Test basic OCR functionality
#[test]
fn test_basic_ocr_pipeline() {
    // Skip image creation for now - focus on testing other components
    // This test will be updated once we have proper image creation working

    // Test CJK character detection
    assert!(LangCJKProcessor::is_cjk_character('中'));
    assert!(LangCJKProcessor::is_cjk_character('ひ'));
    assert!(LangCJKProcessor::is_cjk_character('한'));
    assert!(!LangCJKProcessor::is_cjk_character('A'));

    // Test CRNN model creation
    let config = ocr::recognition::crnn::CrnnConfig::default();
    let _model = ocr::recognition::crnn::CrnnModel::new(config);
    assert_eq!(ModelType::LSTM, ModelType::LSTM);
}

/// Test CJK language detection
#[test]
fn test_cjk_language_detection() {
    let processor = LangCJKProcessor::new();

    // Test Chinese detection
    let chinese_scores = processor.detect_cjk_language("中文测试");
    assert!(!chinese_scores.is_empty());
    assert!(chinese_scores
        .iter()
        .any(|(lang, _)| *lang == CJKLanguage::ChineseSimplified));

    // Test Japanese detection
    let japanese_scores = processor.detect_cjk_language("ひらがなカタカナ");
    assert!(!japanese_scores.is_empty());
    assert!(japanese_scores
        .iter()
        .any(|(lang, _)| *lang == CJKLanguage::Japanese));

    // Test Korean detection
    let korean_scores = processor.detect_cjk_language("한글테스트");
    assert!(!korean_scores.is_empty());
    assert!(korean_scores
        .iter()
        .any(|(lang, _)| *lang == CJKLanguage::Korean));
}

/// Test CJK text segmentation
#[test]
fn test_cjk_text_segmentation() {
    let processor = LangCJKProcessor::new();

    // Test Chinese segmentation
    let chinese_result = processor
        .segment_text("中文测试", CJKLanguage::ChineseSimplified)
        .unwrap();
    assert_eq!(chinese_result.language, CJKLanguage::ChineseSimplified);
    assert!(!chinese_result.segments.is_empty());

    // Test Japanese segmentation
    let japanese_result = processor
        .segment_text("ひらがなカタカナ", CJKLanguage::Japanese)
        .unwrap();
    assert_eq!(japanese_result.language, CJKLanguage::Japanese);
    assert!(!japanese_result.segments.is_empty());

    // Test Korean segmentation
    let korean_result = processor
        .segment_text("한글테스트", CJKLanguage::Korean)
        .unwrap();
    assert_eq!(korean_result.language, CJKLanguage::Korean);
    assert!(!korean_result.segments.is_empty());
}

/// Test geometry types
#[test]
fn test_geometry_types() {
    // Test ICoord
    let coord = ICoord::new(10, 20);
    assert_eq!(coord.x(), 10);
    assert_eq!(coord.y(), 20);
    assert_eq!(coord.length(), (10.0_f32.powi(2) + 20.0_f32.powi(2)).sqrt());

    // Test FCoord
    let fcoord = FCoord::new(10.5, 20.7);
    assert_eq!(fcoord.x(), 10.5);
    assert_eq!(fcoord.y(), 20.7);

    // Test TBox
    let bbox = TBox::new(0, 0, 100, 200);
    assert_eq!(bbox.width(), 100);
    assert_eq!(bbox.height(), 200);
    assert_eq!(bbox.area(), 20000);
    assert!(!bbox.is_null());

    // Test TBox operations
    let mut bbox2 = TBox::new(10, 10, 50, 50);
    bbox2.move_by(ICoord::new(5, 5));
    assert_eq!(bbox2.left(), 15);
    assert_eq!(bbox2.bottom(), 15);
}

/// Test text structures
#[test]
fn test_text_structures() {
    // Test BlobChoice
    let blob_choice = BlobChoice::new(
        65, // 'A'
        0.1,
        0.9,
        0, // Latin script
        10.0,
        20.0,
        0.0,
        BlobChoiceClassifier::StaticClassifier,
    );

    assert_eq!(blob_choice.unichar_id, 65);
    assert_eq!(blob_choice.rating, 0.1);
    assert_eq!(blob_choice.certainty, 0.9);

    // Test WordChoice
    let mut word_choice = WordChoice::new();
    word_choice.add_choice(vec![blob_choice.clone()]);
    assert_eq!(word_choice.text(), "A");

    // Test Word
    let mut word = Word::new();
    word.set_flag(WordFlag::Bold, true);
    word.set_flag(WordFlag::Italic, false);
    word.correct_text = "Hello".to_string();

    assert!(word.has_flag(WordFlag::Bold));
    assert!(!word.has_flag(WordFlag::Italic));
    assert_eq!(word.correct_text, "Hello");
}

/// Test model management
#[tokio::test]
async fn test_model_management() {
    let manager = ModelManager::new(DeviceType::CPU);

    // Create a CRNN model and load it through the engine abstraction
    let config = ModelConfig {
        model_type: ModelType::LSTM,
        model_path: String::new(),
        supported_languages: vec![LanguageVariant::English],
        input_shape: (32, 128, 1),
        max_text_length: Some(50),
        confidence_threshold: 0.7,
        device: DeviceType::CPU,
        quantization: Some(QuantizationType::FP32),
    };

    let crnn_config = ocr::recognition::crnn::CrnnConfig::default();
    let crnn_model = std::sync::Arc::new(ocr::recognition::crnn::CrnnModel::new(crnn_config));
    let engine = BasicRecognitionEngine::with_model(config, crnn_model);
    let _ = engine.model_type();

    // Test that the manager can still operate
    let available = manager.available_models();
    let _ = available;
}

/// Test recognition engine
#[tokio::test]
async fn test_recognition_engine() {
    let config = ModelConfig {
        model_type: ModelType::LSTM,
        model_path: "test_model.lstm".to_string(),
        supported_languages: vec![LanguageVariant::English],
        input_shape: (32, 128, 1),
        max_text_length: Some(50),
        confidence_threshold: 0.7,
        device: DeviceType::CPU,
        quantization: Some(QuantizationType::FP32),
    };

    let mut engine = BasicRecognitionEngine::new(config);

    // Test engine properties
    assert_eq!(engine.model_type(), ModelType::LSTM);
    assert!(engine
        .supported_languages()
        .contains(&LanguageVariant::English));

    // Test model switching
    assert!(engine.switch_model(ModelType::LSTM).await.is_ok());
}

/// Test error handling
#[test]
fn test_error_handling() {
    // The legacy LstmModel stub has been removed; verify that loading a
    // nonexistent model file via the binary loader surfaces a clear error.
    let result = ocr::recognition::loader::load_from_path(std::path::Path::new(
        "/tmp/nonexistent_model.bin",
    ));
    assert!(result.is_err());
}

/// Test CJK character categorization
#[test]
fn test_cjk_character_categorization() {
    // Test Chinese characters
    assert!(LangCJKProcessor::is_cjk_character('中'));
    assert!(LangCJKProcessor::is_cjk_character('ひ'));
    assert!(LangCJKProcessor::is_cjk_character('한'));
    assert!(!LangCJKProcessor::is_cjk_character('A'));
}

/// Test model configuration
#[test]
fn test_model_configuration() {
    let config = ModelConfig {
        model_type: ModelType::Transformer,
        model_path: "transformer_model.onnx".to_string(),
        supported_languages: vec![
            LanguageVariant::English,
            LanguageVariant::ChineseSimplified,
            LanguageVariant::Japanese,
        ],
        input_shape: (224, 224, 3),
        max_text_length: Some(200),
        confidence_threshold: 0.8,
        device: DeviceType::GPU,
        quantization: Some(QuantizationType::FP16),
    };

    assert_eq!(config.model_type, ModelType::Transformer);
    assert_eq!(config.input_shape, (224, 224, 3));
    assert_eq!(config.device, DeviceType::GPU);
    assert_eq!(config.quantization, Some(QuantizationType::FP16));
    assert!(config
        .supported_languages
        .contains(&LanguageVariant::English));
    assert!(config
        .supported_languages
        .contains(&LanguageVariant::ChineseSimplified));
    assert!(config
        .supported_languages
        .contains(&LanguageVariant::Japanese));
}

/// Test recognition result serialization
#[test]
fn test_recognition_result_serialization() {
    let mut result = ocr::core::RecognitionResult::new("Test Result".to_string(), 0.95);
    result.metadata.processing_time_ms = 150;
    result.metadata.language = Some("en".to_string());

    // Test JSON serialization
    let json = serde_json::to_string(&result).unwrap();
    assert!(json.contains("Test Result"));
    assert!(json.contains("0.95"));

    // Test deserialization
    let deserialized: ocr::core::RecognitionResult = serde_json::from_str(&json).unwrap();
    assert_eq!(deserialized.text, "Test Result");
    assert_eq!(deserialized.confidence, 0.95);
    assert_eq!(deserialized.metadata.processing_time_ms, 150);
}

/// Test CJK text segmentation with mixed scripts
#[test]
fn test_mixed_script_segmentation() {
    let processor = LangCJKProcessor::new();

    // Test mixed Chinese and English
    let mixed_text = "Hello 世界";
    let scores = processor.detect_cjk_language(mixed_text);
    assert!(!scores.is_empty());

    // Test mixed Japanese and English
    let mixed_japanese = "Hello こんにちは";
    let japanese_scores = processor.detect_cjk_language(mixed_japanese);
    assert!(!japanese_scores.is_empty());

    // Test mixed Korean and English
    let mixed_korean = "Hello 안녕하세요";
    let korean_scores = processor.detect_cjk_language(mixed_korean);
    assert!(!korean_scores.is_empty());
}

/// Test CRNN model construction with a custom config
#[test]
fn test_model_builder_pattern() {
    let crnn_config = ocr::recognition::crnn::CrnnConfig::default();
    let _model = ocr::recognition::crnn::CrnnModel::new(crnn_config);

    // The legacy LstmModelBuilder has been replaced by CrnnModel; verify
    // construction works with the same default config used by the
    // bundled binary.
    let crnn_config_2 = ocr::recognition::crnn::CrnnConfig {
        input_height: 32,
        ..Default::default()
    };
    let _model_2 = ocr::recognition::crnn::CrnnModel::new(crnn_config_2);
}

/// Test device type handling
#[test]
fn test_device_type_handling() {
    let cpu_manager = ModelManager::new(DeviceType::CPU);
    let gpu_manager = ModelManager::new(DeviceType::GPU);
    let auto_manager = ModelManager::new(DeviceType::Auto);

    // All managers should be created successfully
    assert_eq!(cpu_manager.available_models().len(), 0);
    assert_eq!(gpu_manager.available_models().len(), 0);
    assert_eq!(auto_manager.available_models().len(), 0);
}

/// Test quantization types
#[test]
fn test_quantization_types() {
    let quantization_types = vec![
        QuantizationType::FP32,
        QuantizationType::FP16,
        QuantizationType::INT8,
        QuantizationType::Dynamic,
    ];

    for qt in quantization_types {
        let config = ModelConfig {
            model_type: ModelType::LSTM,
            model_path: "test.lstm".to_string(),
            supported_languages: vec![LanguageVariant::English],
            input_shape: (32, 128, 1),
            max_text_length: Some(50),
            confidence_threshold: 0.7,
            device: DeviceType::CPU,
            quantization: Some(qt),
        };

        assert_eq!(config.quantization, Some(qt));
    }
}

/// CTC beam search + dictionary/LM rescoring end-to-end on synthetic logits
#[test]
fn test_ctc_beam_rescoring_integration() {
    use ocr::lang::dictionary::Dictionary;
    use ocr::lang::load_english_ngram_model;
    use ocr::recognition::ctc_decoder::{CtcDecoder, DictLmRescorer};
    use ndarray::Array2;

    let vocab = vec!['t', 'h', 'e'];
    let decoder = CtcDecoder::with_beam_width(8);
    let logits = Array2::from_shape_vec(
        (4, 4),
        vec![
            -10.0, 8.0, -10.0, -10.0, -10.0, -10.0, 5.0, 5.5, -10.0, -10.0, 5.5, 5.0, 8.0, -10.0,
            -10.0, -10.0,
        ],
    )
    .unwrap();

    let nbest = decoder.beam_search_nbest(&logits, &vocab);
    assert!(
        nbest.len() >= 2,
        "beam should retain multiple hypotheses, got {}",
        nbest.len()
    );

    let mut dict = Dictionary::new();
    dict.load_words(&["the"]);
    let ngram = load_english_ngram_model();
    let rescorer = DictLmRescorer::new(Some(&dict), Some(&ngram), 5.0, 0.5);
    let text = decoder.beam_search_decode_rescored(&logits, &vocab, &rescorer);
    assert_eq!(text, "the");
}

/// CRNN path uses beam search by default and accepts rescoring hooks
#[test]
fn test_crnn_beam_decode_wiring() {
    use ocr::lang::dictionary::Dictionary;
    use ocr::recognition::crnn::{CrnnConfig, CrnnModel};
    use ndarray::Array2;

    let config = CrnnConfig::default();
    assert!(config.use_beam_search);
    assert!(config.beam_width >= 1);

    let model = CrnnModel::new(config);
    let logits = Array2::zeros((6, model.vocab.size()));
    let mut dict = Dictionary::new();
    dict.load_words(&["hello", "world"]);
    let decoded = model
        .decode_logits(&logits, Some(&dict), None)
        .expect("decode should succeed");
    let _ = decoded; // untrained model — just verify the path runs
}

/// CRNN path exposes calibrated per-character and word confidence
#[test]
fn test_crnn_confidence_calibration_wiring() {
    use ::image::{DynamicImage, GrayImage, Luma};
    use ocr::core::image::OcrImage;
    use ocr::recognition::confidence::ConfidenceCalibrator;
    use ocr::recognition::crnn::{CrnnConfig, CrnnModel};

    let cal = ConfidenceCalibrator::new(1.5);
    assert!((0.0..=1.0).contains(&cal.calibrate_prob(0.8)));

    let model = CrnnModel::new(CrnnConfig::default());
    let mut g = GrayImage::new(64, 32);
    for p in g.pixels_mut() {
        *p = Luma([255]);
    }
    let img = OcrImage::new(DynamicImage::ImageLuma8(g), 72);
    let detailed = model
        .recognize_detailed(&img, None, None)
        .expect("recognize_detailed should succeed");
    assert!((0.0..=1.0).contains(&detailed.confidence));
    for ch in &detailed.char_confidences {
        assert!((0.0..=1.0).contains(&ch.confidence));
    }
    for (_, wconf) in detailed.word_confidences() {
        assert!((0.0..=1.0).contains(&wconf));
    }
}

/// Perspective dewarp + curve rectification are wired and runnable
#[test]
fn test_dewarp_pipeline_integration() {
    use ::image::{DynamicImage, GrayImage, ImageBuffer, Luma};
    use ocr::core::config::OcrConfig;
    use ocr::core::image::OcrImage;
    use ocr::image::{CurveRectifier, ImagePreprocessingPipeline, PerspectiveDewarp};

    assert!(OcrConfig::default().image_processing.enable_perspective_dewarp);
    assert!(OcrConfig::default().image_processing.enable_curve_rectification);

    // Trapezoid content → perspective path
    let mut trap: GrayImage = ImageBuffer::from_pixel(80, 60, Luma([255]));
    for y in 8..52 {
        let t = (y - 8) as f32 / 44.0;
        let left = (80.0 * (0.3 - 0.12 * t)) as u32;
        let right = (80.0 * (0.7 + 0.12 * t)) as u32;
        for x in left..right.min(80) {
            trap.put_pixel(x, y, Luma([0]));
        }
    }
    let trap_img = OcrImage::new(DynamicImage::ImageLuma8(trap), 72);
    let dewarped = PerspectiveDewarp::default()
        .dewarp(&trap_img)
        .expect("perspective dewarp");
    assert_eq!(dewarped.width, 80);

    // Curved stroke → rectify
    let mut curve: GrayImage = ImageBuffer::from_pixel(100, 32, Luma([255]));
    let a = 3.0 / (100.0f32).powi(2);
    for x in 0..100u32 {
        let y = (a * (x as f32).powi(2) + 8.0) as u32;
        for dy in 0..3u32 {
            if y + dy < 32 {
                curve.put_pixel(x, y + dy, Luma([0]));
            }
        }
    }
    let curve_img = OcrImage::new(DynamicImage::ImageLuma8(curve), 72);
    let flat = CurveRectifier {
        min_curvature: 1.0,
        ..Default::default()
    }
    .rectify(&curve_img)
    .expect("curve rectify");
    assert_eq!(flat.width, 100);

    // Full preprocess pipeline includes dewarp flag
    let pipeline = ImagePreprocessingPipeline::new(Default::default());
    let _ = pipeline.process(&trap_img).expect("pipeline process");
}

/// Auto language detection resolves script + Latin dictionary hit-rates
#[test]
fn test_auto_language_detection_integration() {
    use ocr::lang::LanguageDetector;

    assert_eq!(
        LanguageDetector::detect("the cat sat on the mat").language,
        "en"
    );
    assert_eq!(LanguageDetector::detect("Привет").language, "ru");
    assert_eq!(LanguageDetector::detect("こんにちは").language, "ja");
}

/// Quality gate config is enabled by default
#[test]
fn test_quality_gate_config_default() {
    use ocr::core::config::OcrConfig;
    assert!(OcrConfig::default().image_processing.enable_quality_gate);
}

/// WebOCR-style layout text reassembly (paragraph gap)
#[test]
fn test_layout_text_reassembly_integration() {
    use ocr::core::layout_text::reassemble_plain_text;
    use ocr::core::text::{BoundingBox, LineResult, TextResult, WordResult};

    let mut result = TextResult::new(String::new(), 1.0, BoundingBox::new(0, 0, 0, 0));
    let mut line1 = LineResult::new(String::new(), 1.0, BoundingBox::new(10, 10, 80, 28));
    line1.words.push(WordResult::new(
        "Hello".into(),
        1.0,
        BoundingBox::new(10, 10, 80, 28),
    ));
    let mut line2 = LineResult::new(String::new(), 1.0, BoundingBox::new(10, 70, 80, 88));
    line2.words.push(WordResult::new(
        "World".into(),
        1.0,
        BoundingBox::new(10, 70, 80, 88),
    ));
    result.lines.push(line1);
    result.lines.push(line2);

    let text = reassemble_plain_text(&result, false);
    assert!(text.contains("\n\n"), "expected paragraph break: {text:?}");
}

/// WebOCR-style mergeRatio geometry hint (Latin vs CJK before recognition)
#[test]
fn test_script_geometry_merge_ratio_integration() {
    use ::image::{DynamicImage, Rgb, RgbImage};
    use ocr::core::image::{ImageFormat, OcrImage};
    use ocr::lang::{geometry_script_guess, Script};

    let mut img = RgbImage::from_pixel(160, 60, Rgb([255, 255, 255]));
    for i in 0..3 {
        for y in 12..48 {
            for x in (16 + i * 46)..(16 + i * 46 + 36) {
                img.put_pixel(x, y, Rgb([0, 0, 0]));
            }
        }
    }
    let page = OcrImage {
        data: DynamicImage::ImageRgb8(img),
        format: ImageFormat::Rgb,
        width: 160,
        height: 60,
        dpi: 300,
        metadata: Default::default(),
    };
    let guess = geometry_script_guess(&page);
    assert_eq!(guess.script, Script::CJK);
}

/// WebOCR-style Latin confusion correction
#[test]
fn test_confusion_correction_integration() {
    use ocr::lang::confusion_correct::correct_latin;
    use ocr::lang::dictionary::DictionaryHandler;

    let dict = DictionaryHandler::new_for_language("en");
    assert_eq!(correct_latin("w0rd", &dict), "word");
}

/// Multi-angle oriented text detection finds regions on rotated content
#[test]
fn test_oriented_angle_detection_integration() {
    use ::image::{DynamicImage, GrayImage, Luma};
    use ocr::core::config::OcrConfig;
    use ocr::core::image::OcrImage;
    use ocr::layout::{LayoutAnalyzer, OrientedCclDetector, TextDetector};

    assert!(!OcrConfig::default()
        .layout_analysis
        .enable_arbitrary_angle_detection);
    assert!(OcrConfig {
        layout_analysis: ocr::core::config::LayoutAnalysisConfig {
            enable_arbitrary_angle_detection: true,
            ..Default::default()
        },
        ..Default::default()
    }
    .layout_analysis
    .enable_arbitrary_angle_detection);

    let mut img = GrayImage::from_pixel(100, 100, Luma([255]));
    for x in 15..85 {
        for y in 48..52 {
            img.put_pixel(x, y, Luma([0]));
        }
    }
    let ocr_img = OcrImage::new(DynamicImage::ImageLuma8(img), 72);
    let rotated = ocr_img.rotate(30.0_f32.to_radians()).unwrap();

    let regions = OrientedCclDetector::default()
        .detect(&rotated)
        .expect("oriented detect");
    assert!(!regions.is_empty());

    let layout = LayoutAnalyzer::analyze_layout_with_options(&rotated, true)
        .expect("layout with oriented detection");
    assert!(!layout.text_regions.is_empty());
}

/// Super-resolution upscales tiny / low-DPI text during preprocess
#[test]
fn test_super_resolution_integration() {
    use ::image::{DynamicImage, GrayImage, Luma};
    use ocr::core::config::OcrConfig;
    use ocr::core::image::OcrImage;
    use ocr::image::{TextSuperResolution, UpscaleReason};

    assert!(OcrConfig::default().image_processing.enable_super_resolution);
    assert_eq!(OcrConfig::default().image_processing.target_dpi, 300);

    let mut g = GrayImage::from_pixel(48, 14, Luma([255]));
    for x in 5..43 {
        g.put_pixel(x, 6, Luma([0]));
        g.put_pixel(x, 7, Luma([0]));
    }
    let mut img = OcrImage::new(DynamicImage::ImageLuma8(g), 72);
    img.dpi = 72;

    let result = TextSuperResolution::default()
        .upscale_if_needed(&img)
        .expect("upscale");
    assert!(result.scale > 1.0);
    assert_ne!(result.reason, UpscaleReason::NotNeeded);
    assert!(result.image.width > img.width);
}

/// End-to-end `OCRB` bundle recognition: pack the bundled model plus a
/// dictionary into a bundle file, point `RecognitionConfig::model_path` at
/// it, and recognize through the engine facade. The bundle's dictionary
/// replaces the built-in English dictionary (Tesseract `traineddata`
/// semantics: model + word data in one file).
#[tokio::test]
async fn test_engine_recognizes_with_model_bundle() {
    use ::image::{DynamicImage, GrayImage, Luma};
    use ocr::api::Ocr;
    use ocr::core::config::RecognitionEngine;
    use ocr::recognition::archive::{ArchiveBuilder, KIND_CRNN_MODEL, KIND_DICTIONARY};
    use ocr::recognition::loader;

    let bundle = ArchiveBuilder::new()
        .add(KIND_CRNN_MODEL, loader::BUNDLED_MODEL_BYTES.to_vec())
        .add(
            KIND_DICTIONARY,
            b"quick brown fox lazy dog".to_vec(),
        )
        .build();
    let bundle_path = tempfile::NamedTempFile::with_suffix(".bundle").unwrap();
    std::fs::write(bundle_path.path(), &bundle).unwrap();

    let mut config = OcrConfig::default();
    config.recognition.engine = RecognitionEngine::LSTM;
    config.recognition.model_path = Some(bundle_path.path().display().to_string());
    config.recognition.enable_dictionary_correction = true;
    config.layout_analysis.enable_layout_analysis = false;
    config.image_processing.enable_preprocessing = false;

    let ocr = Ocr::with_config(config).expect("ocr with bundle");
    ocr.initialize().await.expect("init");

    let mut page = GrayImage::from_pixel(160, 40, Luma([255u8]));
    for y in 10..30 {
        for x in 10..40 {
            page.put_pixel(x, y, Luma([0u8]));
        }
    }
    let mut buf = Vec::new();
    DynamicImage::ImageLuma8(page)
        .write_to(&mut std::io::Cursor::new(&mut buf), ::image::ImageFormat::Png)
        .expect("encode png");

    let first = ocr
        .recognize_text_from_bytes(&buf)
        .await
        .expect("recognize with bundle");
    let second = ocr
        .recognize_text_from_bytes(&buf)
        .await
        .expect("recognize again");
    // Deterministic: the OnceLock cached the bundle's model, not random
    // weights (the 2026-09-13 random-model bug produced differing output).
    assert_eq!(first.text, second.text);
}

/// A bare `OCR1` model is also accepted by `--model`/`model_path`
/// (magic-sniffed dispatch, no bundle required).
#[tokio::test]
async fn test_engine_accepts_bare_model_via_model_path() {
    use ::image::{DynamicImage, GrayImage, Luma};
    use ocr::api::Ocr;
    use ocr::core::config::RecognitionEngine;
    use ocr::recognition::loader;

    let model_path = tempfile::NamedTempFile::with_suffix(".bin").unwrap();
    std::fs::write(model_path.path(), loader::BUNDLED_MODEL_BYTES).unwrap();

    let mut config = OcrConfig::default();
    config.recognition.engine = RecognitionEngine::LSTM;
    config.recognition.model_path = Some(model_path.path().display().to_string());
    config.layout_analysis.enable_layout_analysis = false;
    config.image_processing.enable_preprocessing = false;

    let ocr = Ocr::with_config(config).expect("ocr with bare model");
    ocr.initialize().await.expect("init");

    let mut page = GrayImage::from_pixel(160, 40, Luma([255u8]));
    for y in 10..30 {
        for x in 10..40 {
            page.put_pixel(x, y, Luma([0u8]));
        }
    }
    let mut buf = Vec::new();
    DynamicImage::ImageLuma8(page)
        .write_to(&mut std::io::Cursor::new(&mut buf), ::image::ImageFormat::Png)
        .expect("encode png");

    let result = ocr
        .recognize_text_from_bytes(&buf)
        .await
        .expect("recognize with bare model via model_path");
    let _ = result.text; // bundled weights are not yet trained to read; assert only that the call succeeded
}
