//! Property-based tests (lightweight formal methods) using `proptest`.
//!
//! Complements the Kani model-checking proofs in `src/kani_proofs.rs`:
//! - Kani proves laws **exhaustively** within small bounds;
//! - these properties cover **larger** inputs (up to 40-element union-finds,
//!   24×16 images, 12-frame CTC lattices) with automatic shrinking on failure.
//!
//! Run: `cargo test --test property_tests`.
//!
//! Oracles are independent re-implementations of the mathematical spec
//! (partition tracking for union-find, BFS flood fill for CCL, transcribed
//! CTC greedy semantics) — cross-validation against the production code.

use proptest::prelude::*;
use proptest::strategy::Just;

use ocr::core::image::OcrImage;
use ocr::layout::union_find_ccl::{connected_components_4connectivity, UnionFind};
use ocr::recognition::ctc_decoder::CtcDecoder;
use ocr::utils::math::{clamp, lerp, rect_intersection_area, rect_iou, Point2D};

// ---------------------------------------------------------------------------
// Union-Find vs. partition oracle
// ---------------------------------------------------------------------------

/// Oracle: label-array union (relabeling merge). `labels[i]` is the set id.
fn oracle_union(labels: &mut [usize], a: usize, b: usize) {
    let la = labels[a];
    let lb = labels[b];
    if la != lb {
        for l in labels.iter_mut() {
            if *l == lb {
                *l = la;
            }
        }
    }
}

fn uf_ops(n: usize) -> impl proptest::strategy::Strategy<Value = Vec<(usize, usize)>> {
    proptest::collection::vec((0..n, 0..n), 0..=120)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    /// After ≤ 120 arbitrary in-bounds unions on up to 40 elements, the
    /// union-find must agree with a naive partition oracle on:
    /// same-root ⟺ same-oracle-set, set sizes, and size-partition sum.
    #[test]
    fn prop_union_find_matches_oracle(
        (n, ops) in (1usize..=40).prop_flat_map(|n| (Just(n), uf_ops(n))),
    ) {
        let mut uf = UnionFind::new(n);
        let mut oracle: Vec<usize> = (0..n).collect();
        for &(x, y) in &ops {
            uf.union(x, y);
            oracle_union(&mut oracle, x, y);
        }

        // Same-root ⟺ same oracle set, for every pair.
        for i in 0..n {
            for j in 0..n {
                prop_assert_eq!(
                    uf.find(i) == uf.find(j),
                    oracle[i] == oracle[j],
                    "find {} vs find {} must equal oracle set equality",
                    i,
                    j
                );
            }
        }
        // set_size equals the oracle's per-set element count.
        for i in 0..n {
            let count = oracle.iter().filter(|&&l| l == oracle[i]).count();
            prop_assert_eq!(uf.set_size(i), count, "set_size({}) must match oracle count", i);
        }
        // Distinct-root sizes sum to n (a true partition).
        let roots: Vec<usize> = (0..n).map(|i| uf.find(i)).collect();
        let mut total = 0usize;
        for i in 0..n {
            if !roots[..i].contains(&roots[i]) {
                total += uf.set_size(i);
            }
        }
        prop_assert_eq!(total, n, "distinct-set sizes must sum to n");

        // compress_all must not change the partition.
        let mut uf2 = uf.clone();
        uf2.compress_all();
        for i in 0..n {
            prop_assert_eq!(uf2.find(i), uf.find(i), "compress_all must preserve roots");
        }
    }

    /// `add_element` grows the structure with singleton sets.
    #[test]
    fn prop_union_find_add_element_singleton(base in 0usize..=20, additions in 1usize..=10) {
        let mut uf = UnionFind::new(base);
        let mut last = None;
        for _ in 0..additions {
            let idx = uf.add_element();
            prop_assert_eq!(idx, uf.len() - 1, "new element index is the old length");
            if let Some(prev) = last {
                prop_assert_ne!(uf.find(prev), uf.find(idx), "new element must join no existing set");
            }
            prop_assert_eq!(uf.set_size(idx), 1, "new element is a singleton");
            last = Some(idx);
        }
    }
}

// ---------------------------------------------------------------------------
// Connected-component labeling vs. BFS flood-fill oracle
// ---------------------------------------------------------------------------

/// Independent BFS flood fill (4-connectivity). Returns per-pixel oracle ids
/// (0 = background, 1..=k = component ids in first-touch order).
fn flood_fill_4conn(img: &image::GrayImage) -> Vec<Vec<usize>> {
    let (w, h) = img.dimensions();
    let (w, h) = (w as usize, h as usize);
    let fg = |x: usize, y: usize| img.get_pixel(x as u32, y as u32)[0] < 128;
    let mut comp = vec![vec![0usize; w]; h];
    let mut next_id = 1usize;
    for y in 0..h {
        for x in 0..w {
            if !fg(x, y) || comp[y][x] != 0 {
                continue;
            }
            let mut stack = vec![(x, y)];
            comp[y][x] = next_id;
            while let Some((cx, cy)) = stack.pop() {
                for (dx, dy) in [(1i32, 0i32), (-1, 0), (0, 1), (0, -1)] {
                    let (nx, ny) = (cx as i32 + dx, cy as i32 + dy);
                    if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                        let (ux, uy) = (nx as usize, ny as usize);
                        if fg(ux, uy) && comp[uy][ux] == 0 {
                            comp[uy][ux] = next_id;
                            stack.push((ux, uy));
                        }
                    }
                }
            }
            next_id += 1;
        }
    }
    comp
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// On random binary images up to 24×16, union-find CCL must agree with
    /// BFS flood fill exactly, produce canonical labels, and tight bboxes.
    #[test]
    fn prop_ccl_matches_flood_fill(
        (w, h, pixels) in (1u32..=24, 1u32..=16)
            .prop_flat_map(|(w, h)| (Just(w), Just(h), proptest::collection::vec(any::<u8>(), (w * h) as usize))),
    ) {
        let img = image::GrayImage::from_fn(w, h, |x, y| {
            image::Luma([pixels[(y * w + x) as usize]])
        });
        let oracle = flood_fill_4conn(&img);
        let oracle_count = oracle.iter().flatten().copied().max().unwrap_or(0);

        let res = connected_components_4connectivity(&img);

        // Same number of components as the oracle.
        prop_assert_eq!(res.num_components, oracle_count, "component count must match flood fill");

        let (hu, wu) = (h as usize, w as usize);
        prop_assert_eq!(res.labels.len(), hu, "label rows");

        // oracle component id → CCL label, built once, then checked everywhere.
        let mut id_to_label: Vec<Option<u32>> = vec![None; oracle_count + 1];
        for y in 0..hu {
            prop_assert_eq!(res.labels[y].len(), wu, "label row width");
            for x in 0..wu {
                let fg = img.get_pixel(x as u32, y as u32)[0] < 128;
                let l = res.labels[y][x];
                prop_assert_eq!(l > 0, fg, "foreground iff labeled at ({}, {})", x, y);
                prop_assert!(
                    l <= res.num_components as u32,
                    "label within range at ({}, {})",
                    x,
                    y
                );
                let o = oracle[y][x];
                match id_to_label[o] {
                    None => id_to_label[o] = Some(l),
                    Some(l0) => prop_assert_eq!(
                        l,
                        l0,
                        "oracle component {} must map to one label",
                        o
                    ),
                }
                // 4-adjacency soundness.
                if x + 1 < wu && fg && img.get_pixel(x as u32 + 1, y as u32)[0] < 128 {
                    prop_assert_eq!(
                        res.labels[y][x],
                        res.labels[y][x + 1],
                        "horizontal adjacency shares label at ({}, {})",
                        x,
                        y
                    );
                }
                if y + 1 < hu && fg && img.get_pixel(x as u32, y as u32 + 1)[0] < 128 {
                    prop_assert_eq!(
                        res.labels[y][x],
                        res.labels[y + 1][x],
                        "vertical adjacency shares label at ({}, {})",
                        x,
                        y
                    );
                }
            }
        }
        // Mapping is a bijection onto 1..=num_components (canonical labels).
        let mapped: Vec<u32> = id_to_label.iter().skip(1).flatten().copied().collect();
        prop_assert_eq!(mapped.len(), res.num_components, "every oracle component seen");
        let mut distinct = mapped.clone();
        distinct.sort_unstable();
        distinct.dedup();
        prop_assert_eq!(distinct.len(), res.num_components, "labels are pairwise distinct");
        for (i, &l) in mapped.iter().enumerate() {
            prop_assert_eq!(l, (i + 1) as u32, "labels are consecutive 1..=num_components");
        }

        // Bounding boxes: contain all pixels of the component and are tight.
        prop_assert_eq!(res.bounding_boxes.len(), res.num_components + 1, "bbox slot per label");
        for l in 1..=res.num_components as u32 {
            let b = &res.bounding_boxes[l as usize];
            prop_assert!(!b.is_empty(), "component {} has pixels", l);
            let (mut min_x, mut max_x) = (u32::MAX, 0u32);
            let (mut min_y, mut max_y) = (u32::MAX, 0u32);
            for y in 0..hu {
                for x in 0..wu {
                    if res.labels[y][x] == l {
                        min_x = min_x.min(x as u32);
                        max_x = max_x.max(x as u32);
                        min_y = min_y.min(y as u32);
                        max_y = max_y.max(y as u32);
                        prop_assert!(
                            b.left <= x as u32 && (x as u32) < b.right
                                && b.top <= y as u32 && (y as u32) < b.bottom,
                            "bbox of {} contains pixel ({}, {})",
                            l,
                            x,
                            y
                        );
                    }
                }
            }
            prop_assert_eq!(b.left, min_x, "bbox left is tight");
            prop_assert_eq!(b.right, max_x + 1, "bbox right is tight");
            prop_assert_eq!(b.top, min_y, "bbox top is tight");
            prop_assert_eq!(b.bottom, max_y + 1, "bbox bottom is tight");
        }
    }
}

// ---------------------------------------------------------------------------
// Otsu thresholding (public API path)
// ---------------------------------------------------------------------------

fn gray_ocr_image(pixels: &[u8], w: u32, h: u32) -> OcrImage {
    let gray = image::GrayImage::from_fn(w, h, |x, y| {
        image::Luma([pixels[(y * w + x) as usize]])
    });
    OcrImage::new(image::DynamicImage::ImageLuma8(gray), 300)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// Otsu output is always strictly binary {0, 255} and deterministic.
    #[test]
    fn prop_otsu_binary_and_deterministic(
        (w, h, pixels) in (1u32..=32, 1u32..=32)
            .prop_flat_map(|(w, h)| (Just(w), Just(h), proptest::collection::vec(any::<u8>(), (w * h) as usize))),
    ) {
        let img = gray_ocr_image(&pixels, w, h);
        let mut th = ocr::image::ImageThresholder::new();
        th.set_image(img).unwrap();
        let out = th.threshold(ocr::image::ThresholdMethod::Otsu).unwrap();
        let out_gray = out.data.to_luma8();
        for p in out_gray.pixels() {
            prop_assert!(p[0] == 0 || p[0] == 255, "Otsu output must be strictly binary");
        }
        // Deterministic: same input → identical output.
        let img2 = gray_ocr_image(&pixels, w, h);
        let mut th2 = ocr::image::ImageThresholder::new();
        th2.set_image(img2).unwrap();
        let out2 = th2.threshold(ocr::image::ThresholdMethod::Otsu).unwrap();
        prop_assert_eq!(out.data.to_luma8().into_raw(), out2.data.to_luma8().into_raw());
    }

    /// Two-valued images (values a < b, **both classes present**) are
    /// separated *exactly*: pixels equal to b become 255, pixels equal to a
    /// become 0 — regardless of the actual magnitudes.
    ///
    /// Proof sketch: bins below a have w_b == 0 (skipped); at bin a,
    /// w_b = n_a ∈ (0, total) so the full-separation variance n_a·n_b·(b−a)²
    /// is computed; every later occupied bin computes the *identical*
    /// variance, and the strict `>` keeps the first threshold = a; bin b
    /// breaks (w_f == 0).
    ///
    /// (Regression: the original version of this property passed 256 random
    /// cases, then failed on the single-pixel mask [false] with a=2, b=3 —
    /// single-valued images break at w_f == 0 *before* any variance is
    /// computed, leaving threshold 0. See `prop_otsu_single_valued_*` below
    /// for the degenerate-case law.)
    #[test]
    fn prop_otsu_separates_two_valued_exactly(
        (a, b, mask) in (0u8..=254u8).prop_flat_map(|a| (
                Just(a),
                ((a as u16 + 1)..=255u16),
                proptest::collection::vec(any::<bool>(), 2..=384usize),
            ))
            .prop_filter("image must contain both classes", |(_, _, mask)| {
                mask.contains(&true) && mask.contains(&false)
            }),
    ) {
        let b = b as u8;
        let pixels: Vec<u8> = mask.iter().map(|&m| if m { b } else { a }).collect();
        let img = gray_ocr_image(&pixels, 1, pixels.len() as u32);
        let mut th = ocr::image::ImageThresholder::new();
        th.set_image(img).unwrap();
        let out = th.threshold(ocr::image::ThresholdMethod::Otsu).unwrap();
        let out_gray = out.data.to_luma8();
        for (i, p) in out_gray.pixels().enumerate() {
            let expected = if pixels[i] == b { 255 } else { 0 };
            prop_assert_eq!(
                p[0],
                expected,
                "two-valued image must binarize exactly (a = {}, b = {})",
                a,
                b
            );
        }
    }

    /// Degenerate single-valued images: no variance is ever computed (the
    /// loop breaks at w_f == 0 on the only occupied bin), so the threshold
    /// stays 0 and every pixel > 0 becomes 255. This is the exact behavior —
    /// including the surprising all-(v>0) → all-white case.
    #[test]
    fn prop_otsu_single_valued_threshold_stays_zero(
        (v, pixels) in (0u8..=255u8).prop_flat_map(|v| (
                Just(v),
                proptest::collection::vec(Just(v), 1usize..=64),
            )),
    ) {
        let img = gray_ocr_image(&pixels, 1, pixels.len() as u32);
        let mut th = ocr::image::ImageThresholder::new();
        th.set_image(img).unwrap();
        let out = th.threshold(ocr::image::ThresholdMethod::Otsu).unwrap();
        let expected = if v > 0 { 255 } else { 0 };
        for p in out.data.to_luma8().pixels() {
            prop_assert_eq!(
                p[0],
                expected,
                "single-valued image (v = {}) → all {}",
                v,
                expected
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Geometry / math (large-magnitude floats, tolerance-based — complements the
// exact-range Kani proofs)
// ---------------------------------------------------------------------------

fn coord_large() -> impl proptest::strategy::Strategy<Value = f32> {
    -1e6f32..1e6f32
}

fn normalized_rect() -> impl proptest::strategy::Strategy<Value = (Point2D, Point2D)> {
    (coord_large(), coord_large(), coord_large(), coord_large())
        .prop_filter("normalized", |(x0, y0, x1, y1)| x0 <= x1 && y0 <= y1)
        .prop_map(|(x0, y0, x1, y1)| (Point2D::new(x0, y0), Point2D::new(x1, y1)))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2048))]

    /// IoU laws on large-magnitude finite floats (tolerance for f32 rounding).
    #[test]
    fn prop_iou_laws_large((a_min, a_max) in normalized_rect(), (b_min, b_max) in normalized_rect()) {
        let iou = rect_iou(a_min, a_max, b_min, b_max);
        prop_assert!(iou >= -1e-6, "IoU non-negative");
        prop_assert!(iou <= 1.0 + 1e-3, "IoU at most 1 (up to rounding)");
        prop_assert!(iou.is_finite(), "IoU finite");
        let sym = rect_iou(b_min, b_max, a_min, a_max);
        prop_assert_eq!(iou.to_bits(), sym.to_bits(), "IoU symmetric");
        let inter = rect_intersection_area(a_min, a_max, b_min, b_max);
        prop_assert!(inter >= 0.0, "intersection non-negative");
    }

    /// clamp idempotence and range containment on arbitrary finite floats.
    #[test]
    fn prop_clamp_laws_large(v in coord_large(), lo in coord_large(), hi in coord_large()) {
        // clamp's contract assumes lo ≤ hi; normalize the pair rather than filter.
        let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
        let c = clamp(v, lo, hi);
        prop_assert!(c >= lo && c <= hi, "clamp in range");
        prop_assert_eq!(clamp(c, lo, hi).to_bits(), c.to_bits(), "clamp idempotent");
    }

    /// lerp stays within the endpoint envelope for t ∈ [0, 1] (tolerance).
    #[test]
    fn prop_lerp_bounds_large(a in coord_large(), b in coord_large(), t in 0.0f32..=1.0) {
        let r = lerp(a, b, t);
        let (lo, hi) = (a.min(b), a.max(b));
        let slack = 1e-3 * (1.0 + hi.abs().max(lo.abs()));
        prop_assert!(r >= lo - slack && r <= hi + slack, "lerp within endpoints up to rounding");
    }

    /// TBox laws on large valid boxes (i32; no float rounding involved).
    #[test]
    fn prop_tbox_laws_large(
        (al, ar, ab, at) in (coord_i32_big(), coord_i32_big(), coord_i32_big(), coord_i32_big())
            .prop_filter("nondegenerate", |(l, r, b, t)| l < r && b < t),
        (bl, br, bb, bt) in (coord_i32_big(), coord_i32_big(), coord_i32_big(), coord_i32_big())
            .prop_filter("nondegenerate", |(l, r, b, t)| l < r && b < t),
    ) {
        let a = ocr::core::geometry::TBox::new(al, ab, ar, at);
        let b = ocr::core::geometry::TBox::new(bl, bb, br, bt);
        prop_assert_eq!(a.overlaps(&b), b.overlaps(&a), "overlaps symmetric");
        prop_assert_eq!(a.x_gap(&b), b.x_gap(&a), "x_gap symmetric");
        let iab = a.intersection(&b);
        prop_assert_eq!(iab.is_null(), !a.overlaps(&b), "intersection null iff no overlap");
        if !iab.is_null() {
            prop_assert!(iab.area() <= a.area() && iab.area() <= b.area(), "inter area ≤ each");
        }
        let u = a.bounding_union(&b);
        prop_assert!(u.area() >= a.area() && u.area() >= b.area(), "union area ≥ each");
        if a.contains_box(&b) && b.contains_box(&a) {
            prop_assert_eq!(a, b, "mutual containment implies equality");
        }
        if a.major_overlap(&b) {
            prop_assert!(a.overlaps(&b), "major overlap implies overlap");
        }
    }
}

fn coord_i32_big() -> impl proptest::strategy::Strategy<Value = i32> {
    -100_000i32..=100_000
}

// ---------------------------------------------------------------------------
// CTC decoding vs. transcribed spec oracle
// ---------------------------------------------------------------------------

fn greedy_oracle(logits: &[Vec<f32>], vocab: &[char]) -> String {
    let mut out = String::new();
    let mut prev: usize = usize::MAX;
    for row in logits {
        let mut best = 0usize;
        for (c, &v) in row.iter().enumerate() {
            if v >= row[best] {
                best = c; // ties → last index, matching Iterator::max_by
            }
        }
        if best != 0 && best != prev && best > 0 && best - 1 < vocab.len() {
            out.push(vocab[best - 1]);
        }
        prev = best;
    }
    out
}

fn logits_strategy(max_t: usize, max_c: usize) -> impl proptest::strategy::Strategy<Value = Vec<Vec<f32>>> {
    (1usize..=max_t, 2usize..=max_c).prop_flat_map(|(t, c)| {
        proptest::collection::vec(proptest::collection::vec(-20.0f32..20.0, c), t)
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    /// Greedy CTC decode equals the transcribed spec oracle on random
    /// lattices up to 12 frames × 8 classes, is deterministic, and only
    /// emits in-vocab characters.
    #[test]
    fn prop_ctc_greedy_matches_oracle(logits in logits_strategy(12, 8)) {
        let (t, c) = (logits.len(), logits[0].len());
        let vocab: Vec<char> = "abcdef".chars().take(c - 1).collect();
        let mut arr = ndarray::Array2::<f32>::from_elem((t, c), 0.0);
        for (i, row) in logits.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                arr[[i, j]] = v;
            }
        }
        let dec = CtcDecoder::new();
        let out = dec.greedy_decode(&arr, &vocab);
        prop_assert!(
            out == greedy_oracle(&logits, &vocab),
            "greedy decode matches spec oracle (out = {:?})",
            out
        );
        for ch in out.chars() {
            prop_assert!(vocab.contains(&ch), "only in-vocab chars emitted");
        }
        prop_assert!(out.chars().count() <= t, "output no longer than sequence");
        let again = dec.greedy_decode(&arr, &vocab);
        prop_assert!(again == out, "deterministic");
    }

    /// Beam search structural laws on random small lattices.
    #[test]
    fn prop_ctc_beam_structural(logits in logits_strategy(4, 4), beam in 1usize..=3) {
        let (t, c) = (logits.len(), logits[0].len());
        let vocab: Vec<char> = "abc".chars().take(c - 1).collect();
        let mut arr = ndarray::Array2::<f32>::from_elem((t, c), 0.0);
        for (i, row) in logits.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                arr[[i, j]] = v;
            }
        }
        let dec = CtcDecoder::with_beam_width(beam);
        let hyps = dec.beam_search_nbest(&arr, &vocab);
        prop_assert!(hyps.len() <= beam, "at most beam_width hypotheses");
        for w in 1..hyps.len() {
            prop_assert_ne!(&hyps[w - 1].text, &hyps[w].text, "texts unique");
            prop_assert!(
                hyps[w - 1].acoustic_log_prob >= hyps[w].acoustic_log_prob,
                "sorted by descending score"
            );
        }
        for h in &hyps {
            for ch in h.text.chars() {
                prop_assert!(vocab.contains(&ch), "beam emits only in-vocab chars");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Concrete edge cases (fast, deterministic)
// ---------------------------------------------------------------------------

#[test]
fn otsu_edge_cases() {
    // All-black image → all black.
    let img = gray_ocr_image(&[0u8; 64], 8, 8);
    let mut th = ocr::image::ImageThresholder::new();
    th.set_image(img).unwrap();
    let out = th.threshold(ocr::image::ThresholdMethod::Otsu).unwrap();
    assert!(out.data.to_luma8().pixels().all(|p| p[0] == 0));

    // All-white image → all white (threshold stays 0; every pixel > 0).
    let img = gray_ocr_image(&[255u8; 64], 8, 8);
    let mut th = ocr::image::ImageThresholder::new();
    th.set_image(img).unwrap();
    let out = th.threshold(ocr::image::ThresholdMethod::Otsu).unwrap();
    assert!(out.data.to_luma8().pixels().all(|p| p[0] == 255));

    // Empty image does not panic.
    let img = gray_ocr_image(&[], 0, 0);
    let mut th = ocr::image::ImageThresholder::new();
    th.set_image(img).unwrap();
    assert!(th.threshold(ocr::image::ThresholdMethod::Otsu).is_ok());

    // 1×1 image: single pixel class → threshold 0 → white iff pixel > 0.
    let img = gray_ocr_image(&[42], 1, 1);
    let mut th = ocr::image::ImageThresholder::new();
    th.set_image(img).unwrap();
    let out = th.threshold(ocr::image::ThresholdMethod::Otsu).unwrap();
    assert_eq!(out.data.to_luma8().get_pixel(0, 0)[0], 255);
}
