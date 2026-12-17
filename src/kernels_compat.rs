//! Unified compute and dequantization dispatchers across `with-kernels` and portable fallback builds.

use core::f32::consts::PI;

use jero_core::{K3Error, QuantType, TensorView};

#[cfg(feature = "with-kernels")]
pub use jero_kernels_rvv::RopeScalingConfig;
#[cfg(feature = "with-kernels")]
use jero_kernels_rvv::{
    AttentionMaskConfig, BaselineKernel, BlockQ8_0, BlockQ8K, PreQuantizedInput, VectorKernel,
    bf16_to_f32_finite_fast, dequantize_row_bytes, dequantize_token_row, f16_to_f32_finite_fast,
    gqa_causal_attention_prefill_f32, gqa_causal_attention_with_scratch_f32,
    matmul_prequant_q8_parallel, swiglu_f32, vec_dot_bf16, vec_dot_f16, vec_dot_q4_0, vec_dot_q5_k,
    vec_dot_q6_k, vec_dot_q8_0,
};
#[cfg(all(feature = "with-kernels", not(miri)))]
use jero_kernels_rvv::{
    QuantizedInputQ8_0, QuantizedInputQ8K, gemv_iq1_m_q8_k, gemv_iq1_s_q8_k, gemv_iq2_s_q8_k,
    gemv_iq2_xs_q8_k, gemv_iq2_xxs_q8_k, gemv_iq3_s_q8_k, gemv_iq3_xxs_q8_k, gemv_iq4_nl_q8_0,
    gemv_iq4_xs_q8_k, gemv_q2_k_q8_k, gemv_q3_k_q8_k, gemv_q4_0_q8_0, gemv_q4_1_q8_0,
    gemv_q4_k_q8_k, gemv_q5_0_q8_0, gemv_q5_1_q8_0, gemv_q5_k_q8_k, gemv_q6_k_q8_k, gemv_q8_0_q8_0,
    matvec_prequant_q4_0, matvec_prequant_q4_k, matvec_prequant_q5_k, matvec_prequant_q6_k,
    matvec_prequant_q8_0, quantize_row_q8_0_f32, quantize_row_q8_k,
};

/// Rotary position embedding scaling configurations.
#[cfg(not(feature = "with-kernels"))]
#[derive(Debug, Clone, PartialEq)]
pub enum RopeScalingConfig {
    /// Linear frequency scaling (`inv_freq = inv_freq / factor`).
    Linear {
        /// Frequency scaling factor (`> 0.0`).
        factor: f32,
    },
    /// Smooth wavelength-ramped scaling (Llama-3 / `YaRN` NTK-by-parts).
    Llama3Smooth {
        /// Low-frequency scaling multiplier (`> 0.0`).
        factor: f32,
        /// Low-frequency ramp boundary multiplier (`> 0.0`).
        low_freq_factor: f32,
        /// High-frequency ramp boundary multiplier (`> low_freq_factor`).
        high_freq_factor: f32,
        /// Original pre-training context window length (`> 0`).
        original_max_position_embeddings: usize,
    },
    /// Dual-factor per-dimension scaling across short and extended contexts.
    LongRope {
        /// Scaling factors when `seq_len <= original_max_position_embeddings`.
        short_factor: Vec<f32>,
        /// Scaling factors when `seq_len > original_max_position_embeddings`.
        long_factor: Vec<f32>,
        /// Threshold separating short and long factor tables.
        original_max_position_embeddings: usize,
    },
}

/// Validates and resolves 2D weight matrix `(rows, cols)` accepting both GGUF `[cols, rows]`
/// and row-major `[rows, cols]` layouts, eliminating square-matrix and alignment ambiguities.
pub(crate) fn resolve_2d_dims(
    tensor: &TensorView<'_>,
    expected_rows: usize,
    expected_cols: usize,
) -> Result<(usize, usize), K3Error> {
    if expected_rows == 0 || expected_cols == 0 {
        return Err(tensor_bounds_err(
            tensor,
            0,
            "matrix dimensions must be non-zero",
        ));
    }

    let shape = tensor.shape();
    if shape.len() == 2 {
        let d0 = shape[0];
        let d1 = shape[1];
        if (d0 == expected_cols && d1 == expected_rows)
            || (d0 == expected_rows && d1 == expected_cols)
        {
            return Ok((expected_rows, expected_cols));
        }
        return Err(tensor_bounds_err(
            tensor,
            tensor.byte_len(),
            &format!(
                "matrix shape [{d0}, {d1}] does not match expected [{expected_rows}, {expected_cols}]"
            ),
        ));
    }

    let total = tensor.num_elements();
    let expected_total = expected_rows
        .checked_mul(expected_cols)
        .ok_or_else(|| tensor_bounds_err(tensor, usize::MAX, "matrix element count overflowed"))?;
    if total != expected_total {
        return Err(tensor_bounds_err(
            tensor,
            tensor.byte_len(),
            &format!(
                "tensor elements {total} do not match expected {expected_rows}x{expected_cols}"
            ),
        ));
    }
    Ok((expected_rows, expected_cols))
}

/// Decodes a 1D floating-point tensor (`F32`, `F16`, or `BF16`) into `out`, failing closed on
/// dimension mismatch, unsupported quant types, or non-finite `F32` elements.
pub(crate) fn decode_norm_weights(tensor: &TensorView<'_>, out: &mut [f32]) -> Result<(), K3Error> {
    let expected = out.len();
    if tensor.num_elements() != expected {
        return Err(tensor_bounds_err(
            tensor,
            tensor.byte_len(),
            &format!(
                "1D tensor element count {} != expected {expected}",
                tensor.num_elements()
            ),
        ));
    }
    let raw = tensor.as_bytes();
    match tensor.quant() {
        QuantType::F32 => {
            if raw.len() < expected * 4 {
                return Err(tensor_bounds_err(
                    tensor,
                    expected * 4,
                    "truncated F32 tensor payload",
                ));
            }
            for (i, slot) in out.iter_mut().enumerate() {
                let off = i * 4;
                let val = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                if !val.is_finite() {
                    return Err(tensor_bounds_err(
                        tensor,
                        off,
                        "non-finite F32 element encountered in weight tensor",
                    ));
                }
                *slot = val;
            }
        }
        QuantType::F16 => {
            if raw.len() < expected * 2 {
                return Err(tensor_bounds_err(
                    tensor,
                    expected * 2,
                    "truncated F16 tensor payload",
                ));
            }
            for (i, slot) in out.iter_mut().enumerate() {
                let off = i * 2;
                let bits = u16::from_le_bytes([raw[off], raw[off + 1]]);
                *slot = f16_to_f32_compat(bits);
            }
        }
        QuantType::BF16 => {
            if raw.len() < expected * 2 {
                return Err(tensor_bounds_err(
                    tensor,
                    expected * 2,
                    "truncated BF16 tensor payload",
                ));
            }
            for (i, slot) in out.iter_mut().enumerate() {
                let off = i * 2;
                let bits = u16::from_le_bytes([raw[off], raw[off + 1]]);
                *slot = bf16_to_f32_compat(bits);
            }
        }
        other => {
            return Err(K3Error::CapabilityMismatch {
                architecture: "mistral".to_owned(),
                reason: format!(
                    "unsupported quant type {} for 1D norm tensor '{}'",
                    other.as_str(),
                    tensor.name()
                ),
            });
        }
    }
    Ok(())
}

/// Dequantizes a single row from a token embedding table across all admitted Mistral quantizations.
pub(crate) fn dequantize_embedding_row(
    table: &TensorView<'_>,
    row_idx: usize,
    out: &mut [f32],
) -> Result<(), K3Error> {
    #[cfg(feature = "with-kernels")]
    {
        dequantize_token_row(table, row_idx, out)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        dequantize_row_portable(table, row_idx, out)
    }
}

/// Executes a 2D matrix-vector product `output = weights * input` across all admitted quantizations.
pub(crate) fn matvec_tensor(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &[f32],
) -> Result<(), K3Error> {
    matmul_tensor(output, weights, 1, input, output.len(), input.len())
}

/// Computes a tile-aligned midpoint split index inside `1..slice_len` when `slice_len >= 2 * align`.
#[inline]
pub(crate) fn aligned_partition_mid(
    slice_len: usize,
    left_parts: usize,
    total_parts: usize,
    tile_align: usize,
) -> usize {
    let raw_mid = (slice_len * left_parts) / total_parts;
    let align = tile_align.max(1);
    if align > 1 && slice_len >= align * 2 {
        let rounded = (raw_mid + align / 2) / align * align;
        if rounded > 0 && rounded < slice_len {
            return rounded;
        }
    }
    raw_mid.max(1).min(slice_len - 1)
}

/// Partitions `output` across up to `partitions` disjoint row ranges aligned to `tile_align`,
/// executing chunks recursively across `rayon` worker threads when `partitions > 1` (sequential under Miri).
pub(crate) fn for_each_row_partition<F>(
    output: &mut [f32],
    partitions: usize,
    tile_align: usize,
    op: &F,
) -> Result<(), K3Error>
where
    F: Fn(usize, &mut [f32]) -> Result<(), K3Error> + Sync,
{
    fn run_partition<F>(
        row_start: usize,
        slice: &mut [f32],
        parts: usize,
        tile_align: usize,
        op: &F,
    ) -> Result<(), K3Error>
    where
        F: Fn(usize, &mut [f32]) -> Result<(), K3Error> + Sync,
    {
        if parts <= 1 || slice.len() <= 1 {
            return op(row_start, slice);
        }
        let left_parts = parts / 2;
        let right_parts = parts - left_parts;
        let align = tile_align.max(1);
        let mid = aligned_partition_mid(slice.len(), left_parts, parts, align);
        let (left, right) = slice.split_at_mut(mid);
        #[cfg(miri)]
        {
            run_partition(row_start, left, left_parts, align, op)?;
            run_partition(row_start + mid, right, right_parts, align, op)
        }
        #[cfg(not(miri))]
        {
            let (lhs, rhs) = rayon::join(
                || run_partition(row_start, left, left_parts, align, op),
                || run_partition(row_start + mid, right, right_parts, align, op),
            );
            lhs?;
            rhs
        }
    }

    if output.is_empty() {
        return Ok(());
    }
    let parts = partitions.max(1).min(output.len());
    run_partition(0, output, parts, tile_align, op)
}

/// Zero-copy slices the contiguous byte range corresponding to rows `[row_start..row_start + row_count]`
/// from a 2D weight tensor in either `[cols, rows]` or `[rows, cols]` shape order.
pub(crate) fn slice_tensor_rows_bytes<'a>(
    tensor: &TensorView<'a>,
    expected_rows: usize,
    expected_cols: usize,
    row_start: usize,
    row_count: usize,
) -> Result<&'a [u8], K3Error> {
    let (rows, cols) = resolve_2d_dims(tensor, expected_rows, expected_cols)?;
    let end_row = row_start
        .checked_add(row_count)
        .ok_or_else(|| tensor_bounds_err(tensor, row_start, "row slice range overflow"))?;
    if end_row > rows {
        return Err(tensor_bounds_err(
            tensor,
            row_start,
            &format!("row slice [{row_start}..{end_row}] exceeds matrix rows {rows}"),
        ));
    }
    let quant = tensor.quant();
    let block_elems = quant.block_elements();
    if cols % block_elems != 0 {
        return Err(tensor_bounds_err(
            tensor,
            0,
            &format!(
                "matrix cols {cols} not divisible by {} block size {block_elems}",
                quant.as_str()
            ),
        ));
    }
    let row_bytes = (cols / block_elems) * quant.block_bytes();
    let byte_start = row_start
        .checked_mul(row_bytes)
        .ok_or_else(|| tensor_bounds_err(tensor, usize::MAX, "row slice byte start overflow"))?;
    let byte_end = end_row
        .checked_mul(row_bytes)
        .ok_or_else(|| tensor_bounds_err(tensor, usize::MAX, "row slice byte end overflow"))?;
    let raw = tensor.as_bytes();
    if byte_end > raw.len() {
        return Err(tensor_bounds_err(
            tensor,
            byte_end,
            "truncated 2D weight payload for row slice",
        ));
    }
    Ok(&raw[byte_start..byte_end])
}

#[cfg(all(feature = "with-kernels", not(miri)))]
std::thread_local! {
    static TL_Q8_0_INPUT: std::cell::RefCell<QuantizedInputQ8_0> =
        std::cell::RefCell::new(QuantizedInputQ8_0::new());
    static TL_Q8_K_INPUT: std::cell::RefCell<QuantizedInputQ8K> =
        std::cell::RefCell::new(QuantizedInputQ8K::new());
    static TL_Q8_0_BLOCKS: std::cell::RefCell<Vec<BlockQ8_0>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static TL_Q8_K_BLOCKS: std::cell::RefCell<Vec<BlockQ8K>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(all(feature = "with-kernels", not(miri)))]
fn dispatch_q8_0_gemv(
    quant: QuantType,
    output: &mut [f32],
    weights: &TensorView<'_>,
    q8: &[BlockQ8_0],
) -> Result<(), K3Error> {
    match quant {
        QuantType::Q4_0 => gemv_q4_0_q8_0(output, weights, q8),
        QuantType::Q4_1 => gemv_q4_1_q8_0(output, weights, q8),
        QuantType::Q5_0 => gemv_q5_0_q8_0(output, weights, q8),
        QuantType::Q5_1 => gemv_q5_1_q8_0(output, weights, q8),
        QuantType::Q8_0 => gemv_q8_0_q8_0(output, weights, q8),
        QuantType::IQ4_NL => gemv_iq4_nl_q8_0(output, weights, q8),
        _ => unreachable!(),
    }
}

#[cfg(all(feature = "with-kernels", not(miri)))]
fn dispatch_q8_k_gemv(
    quant: QuantType,
    output: &mut [f32],
    weights: &TensorView<'_>,
    q8k: &[BlockQ8K],
) -> Result<(), K3Error> {
    match quant {
        QuantType::Q2_K => gemv_q2_k_q8_k(output, weights, q8k),
        QuantType::Q3_K => gemv_q3_k_q8_k(output, weights, q8k),
        QuantType::Q4_K_M => gemv_q4_k_q8_k(output, weights, q8k),
        QuantType::Q5_K => gemv_q5_k_q8_k(output, weights, q8k),
        QuantType::Q6_K => gemv_q6_k_q8_k(output, weights, q8k),
        QuantType::IQ2_XXS => gemv_iq2_xxs_q8_k(output, weights, q8k),
        QuantType::IQ2_XS => gemv_iq2_xs_q8_k(output, weights, q8k),
        QuantType::IQ2_S => gemv_iq2_s_q8_k(output, weights, q8k),
        QuantType::IQ1_S => gemv_iq1_s_q8_k(output, weights, q8k),
        QuantType::IQ1_M => gemv_iq1_m_q8_k(output, weights, q8k),
        QuantType::IQ3_XXS => gemv_iq3_xxs_q8_k(output, weights, q8k),
        QuantType::IQ3_S => gemv_iq3_s_q8_k(output, weights, q8k),
        QuantType::IQ4_XS => gemv_iq4_xs_q8_k(output, weights, q8k),
        _ => unreachable!(),
    }
}

/// Executes a row-parallel zero-allocation `M = 1` matrix-vector product `output = weights * input`
/// across up to `partitions` `WorkerPool` / `rayon` row slices, reusing caller-provided `Q8` blocks
/// when available so `Q/K/V`, `gate/up`, and active `MoE` experts share a single activation quantize.
#[cfg(feature = "with-kernels")]
pub(crate) fn matvec_tensor_prequant_rows_parallel(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &[f32],
    small_blocks: Option<&[BlockQ8_0]>,
    super_blocks: Option<&[BlockQ8K]>,
    partitions: usize,
) -> Result<(), K3Error> {
    let expected_rows = output.len();
    let expected_cols = input.len();
    if expected_rows == 0 || expected_cols == 0 {
        return Err(tensor_bounds_err(
            weights,
            0,
            "row-parallel matvec dimensions must be non-zero",
        ));
    }
    let (rows, cols) = resolve_2d_dims(weights, expected_rows, expected_cols)?;
    let _ = slice_tensor_rows_bytes(weights, rows, cols, 0, rows)?;

    #[cfg(not(miri))]
    match weights.quant() {
        QuantType::F16 => return vec_dot_f16(output, weights, input),
        QuantType::BF16 => return vec_dot_bf16(output, weights, input),
        QuantType::Q4_0
        | QuantType::Q4_1
        | QuantType::Q5_0
        | QuantType::Q5_1
        | QuantType::Q8_0
        | QuantType::IQ4_NL
            if cols % 32 == 0 =>
        {
            if let Some(q8) = small_blocks {
                return dispatch_q8_0_gemv(weights.quant(), output, weights, q8);
            }
            if matches!(weights.quant(), QuantType::Q4_0 | QuantType::Q8_0) {
                return TL_Q8_0_INPUT.with(|cell| {
                    let mut guard = cell.borrow_mut();
                    guard.quantize_into(input)?;
                    match weights.quant() {
                        QuantType::Q4_0 => matvec_prequant_q4_0(output, weights, &guard),
                        QuantType::Q8_0 => matvec_prequant_q8_0(output, weights, &guard),
                        _ => unreachable!(),
                    }
                });
            }
            return TL_Q8_0_BLOCKS.with(|cell| {
                let mut guard = cell.borrow_mut();
                let blocks = cols / 32;
                if guard.len() < blocks {
                    guard.resize(blocks, BlockQ8_0::ZERO);
                }
                quantize_row_q8_0_f32(input, &mut guard[..blocks])?;
                dispatch_q8_0_gemv(weights.quant(), output, weights, &guard[..blocks])
            });
        }
        QuantType::Q2_K
        | QuantType::Q3_K
        | QuantType::Q4_K_M
        | QuantType::Q5_K
        | QuantType::Q6_K
        | QuantType::IQ2_XXS
        | QuantType::IQ2_XS
        | QuantType::IQ2_S
        | QuantType::IQ1_S
        | QuantType::IQ1_M
        | QuantType::IQ3_XXS
        | QuantType::IQ3_S
        | QuantType::IQ4_XS
            if cols % 256 == 0 =>
        {
            if let Some(q8k) = super_blocks {
                return dispatch_q8_k_gemv(weights.quant(), output, weights, q8k);
            }
            if matches!(
                weights.quant(),
                QuantType::Q4_K_M | QuantType::Q5_K | QuantType::Q6_K
            ) {
                return TL_Q8_K_INPUT.with(|cell| {
                    let mut guard = cell.borrow_mut();
                    guard.quantize_into(input)?;
                    match weights.quant() {
                        QuantType::Q4_K_M => matvec_prequant_q4_k(output, weights, &guard),
                        QuantType::Q5_K => matvec_prequant_q5_k(output, weights, &guard),
                        QuantType::Q6_K => matvec_prequant_q6_k(output, weights, &guard),
                        _ => unreachable!(),
                    }
                });
            }
            return TL_Q8_K_BLOCKS.with(|cell| {
                let mut guard = cell.borrow_mut();
                let blocks = cols / 256;
                if guard.len() < blocks {
                    guard.resize(blocks, BlockQ8K::ZERO);
                }
                quantize_row_q8_k(input, &mut guard[..blocks])?;
                dispatch_q8_k_gemv(weights.quant(), output, weights, &guard[..blocks])
            });
        }
        _ => {}
    }

    let _ = (small_blocks, super_blocks);
    matvec_tensor_partitioned_fallback(output, weights, input, rows, cols, partitions)
}

fn matvec_tensor_partitioned_fallback(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &[f32],
    rows: usize,
    cols: usize,
    partitions: usize,
) -> Result<(), K3Error> {
    for_each_row_partition(output, partitions, 8, &|row_start, out_slice| {
        let raw_sub = slice_tensor_rows_bytes(weights, rows, cols, row_start, out_slice.len())?;
        let sub_shape = [cols, out_slice.len()];
        let sub_tv =
            TensorView::from_bytes(weights.name(), weights.quant(), &sub_shape, 0, raw_sub)?;
        matvec_tensor(out_slice, &sub_tv, input)
    })
}

/// Executes a row-parallel zero-allocation `M = 1` matrix-vector product `output = weights * input`
/// across up to `partitions` `WorkerPool` / `rayon` row slices.
pub(crate) fn matvec_tensor_rows_parallel(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &[f32],
    partitions: usize,
) -> Result<(), K3Error> {
    #[cfg(feature = "with-kernels")]
    {
        matvec_tensor_prequant_rows_parallel(output, weights, input, None, None, partitions)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        let expected_rows = output.len();
        let expected_cols = input.len();
        if expected_rows == 0 || expected_cols == 0 {
            return Err(tensor_bounds_err(
                weights,
                0,
                "row-parallel matvec dimensions must be non-zero",
            ));
        }
        let (rows, cols) = resolve_2d_dims(weights, expected_rows, expected_cols)?;
        let _ = slice_tensor_rows_bytes(weights, rows, cols, 0, rows)?;
        matvec_tensor_partitioned_fallback(output, weights, input, rows, cols, partitions)
    }
}

/// Executes a batched 2D matrix multiplication `output[M, rows] = input[M, cols] * weights[rows, cols]^T`
/// across all admitted quantizations.
pub(crate) fn matmul_tensor(
    output: &mut [f32],
    weights: &TensorView<'_>,
    m: usize,
    input: &[f32],
    expected_rows: usize,
    expected_cols: usize,
) -> Result<(), K3Error> {
    #[cfg(feature = "with-kernels")]
    {
        matmul_tensor_with_prequant(
            output,
            weights,
            m,
            input,
            expected_rows,
            expected_cols,
            None,
        )
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        matmul_tensor_with_prequant(output, weights, m, input, expected_rows, expected_cols)
    }
}

/// Executes a batched 2D matrix multiplication `output[M, rows] = input[M, cols] * weights[rows, cols]^T`
/// across all admitted quantizations, reusing a caller-supplied [`PreQuantizedInput`] when
/// `with-kernels` is enabled so sibling projections quantize activations only once.
#[expect(
    clippy::too_many_lines,
    reason = "validates dimensions and dispatches batched prequant GEMM across all quantized formats"
)]
pub(crate) fn matmul_tensor_with_prequant(
    output: &mut [f32],
    weights: &TensorView<'_>,
    m: usize,
    input: &[f32],
    expected_rows: usize,
    expected_cols: usize,
    #[cfg(feature = "with-kernels")] prequant: Option<&mut PreQuantizedInput>,
) -> Result<(), K3Error> {
    if m == 0 || expected_rows == 0 || expected_cols == 0 {
        return Err(tensor_bounds_err(
            weights,
            0,
            "batched matmul dimensions must be non-zero",
        ));
    }
    let expected_in = m
        .checked_mul(expected_cols)
        .ok_or_else(|| tensor_bounds_err(weights, usize::MAX, "matmul input length overflow"))?;
    let expected_out = m
        .checked_mul(expected_rows)
        .ok_or_else(|| tensor_bounds_err(weights, usize::MAX, "matmul output length overflow"))?;
    if input.len() != expected_in || output.len() != expected_out {
        return Err(tensor_bounds_err(
            weights,
            0,
            &format!(
                "matmul buffer mismatch: m={m}, in={} (expected {expected_in}), out={} (expected {expected_out})",
                input.len(),
                output.len()
            ),
        ));
    }

    let (rows, cols) = resolve_2d_dims(weights, expected_rows, expected_cols)?;

    if weights.quant() == QuantType::F32 {
        return matmul_f32_rows(output, weights, m, input, rows, cols);
    }

    #[cfg(feature = "with-kernels")]
    {
        if !matches!(
            weights.quant(),
            QuantType::F16
                | QuantType::BF16
                | QuantType::Q4_0
                | QuantType::Q4_1
                | QuantType::Q5_0
                | QuantType::Q5_1
                | QuantType::Q8_0
                | QuantType::Q2_K
                | QuantType::Q3_K
                | QuantType::Q4_K_M
                | QuantType::Q5_K
                | QuantType::Q6_K
                | QuantType::IQ4_NL
                | QuantType::IQ2_XXS
                | QuantType::IQ2_XS
                | QuantType::IQ2_S
                | QuantType::IQ1_S
                | QuantType::IQ1_M
                | QuantType::IQ3_XXS
                | QuantType::IQ3_S
                | QuantType::IQ4_XS
        ) {
            return Err(K3Error::CapabilityMismatch {
                architecture: "mistral".to_owned(),
                reason: format!(
                    "unsupported quant type {} for matrix '{}'",
                    weights.quant().as_str(),
                    weights.name()
                ),
            });
        }
        #[cfg(not(miri))]
        if m >= 1 {
            let mut local_pq;
            let pq = if let Some(existing) = prequant {
                existing
            } else {
                local_pq = PreQuantizedInput::new();
                local_pq.begin_batch(m, cols);
                &mut local_pq
            };
            return matmul_prequant_q8_parallel(output, weights, input, pq, m);
        }
        #[cfg(miri)]
        let _ = prequant;
        let quant = weights.quant();
        let mut dequant_buf = vec![0.0_f32; cols];
        let raw = weights.as_bytes();
        let blk_elems = quant.block_elements();
        let row_bytes = (cols / blk_elems) * quant.block_bytes();
        if raw.len() < rows * row_bytes {
            return Err(tensor_bounds_err(
                weights,
                rows * row_bytes,
                "truncated matrix payload",
            ));
        }
        for t in 0..m {
            let x_row = &input[t * cols..(t + 1) * cols];
            let out_row = &mut output[t * rows..(t + 1) * rows];
            match quant {
                QuantType::F16 => vec_dot_f16(out_row, weights, x_row)?,
                QuantType::BF16 => vec_dot_bf16(out_row, weights, x_row)?,
                QuantType::Q4_0 => vec_dot_q4_0(out_row, weights, x_row)?,
                QuantType::Q4_K_M => {
                    BaselineKernel::new().vec_dot_q4_k_m(out_row, weights, x_row)?;
                }
                QuantType::Q5_K => vec_dot_q5_k(out_row, weights, x_row)?,
                QuantType::Q6_K => vec_dot_q6_k(out_row, weights, x_row)?,
                QuantType::Q8_0 => vec_dot_q8_0(out_row, weights, x_row)?,
                _ => {
                    #[cfg(not(miri))]
                    if m == 1 {
                        return matvec_tensor_prequant_rows_parallel(
                            out_row, weights, x_row, None, None, 1,
                        );
                    }
                    for (r, slot) in out_row.iter_mut().enumerate() {
                        let slice = &raw[r * row_bytes..(r + 1) * row_bytes];
                        dequantize_row_bytes(quant, slice, cols, &mut dequant_buf)?;
                        *slot = BaselineKernel::new().dot_product_f32(&dequant_buf, x_row);
                    }
                }
            }
        }
        Ok(())
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        matmul_portable(output, weights, m, input, rows, cols)
    }
}

/// Applies RMS normalization with pre-decoded weight scale `weight`.
pub(crate) fn rmsnorm_compat(
    out: &mut [f32],
    input: &[f32],
    weight: &[f32],
    eps: f32,
) -> Result<(), K3Error> {
    #[cfg(feature = "with-kernels")]
    {
        BaselineKernel::new().rmsnorm(out, input, weight, eps)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        let dim = input.len();
        if dim == 0 || out.len() != dim || weight.len() != dim || !eps.is_finite() || eps <= 0.0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "rmsnorm".to_owned(),
                reason: "invalid RMSNorm dimensions or epsilon".to_owned(),
            });
        }
        let sum_sq: f32 = input.iter().map(|&x| x * x).sum();
        #[expect(clippy::cast_precision_loss, reason = "dim fits cleanly in f32")]
        let inv_rms = 1.0_f32 / ((sum_sq / (dim as f32)) + eps).sqrt();
        for i in 0..dim {
            out[i] = input[i] * inv_rms * weight[i];
        }
        Ok(())
    }
}

/// Applies elementwise `SwiGLU` activation `out[i] = silu(gate[i]) * up[i]`.
pub(crate) fn swiglu_compat(out: &mut [f32], gate: &[f32], up: &[f32]) -> Result<(), K3Error> {
    #[cfg(feature = "with-kernels")]
    {
        swiglu_f32(out, gate, up)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        if out.len() != gate.len() || out.len() != up.len() {
            return Err(K3Error::CapabilityMismatch {
                architecture: "swiglu".to_owned(),
                reason: "SwiGLU slice length mismatch".to_owned(),
            });
        }
        for i in 0..out.len() {
            let g = gate[i];
            let sig = if g <= -20.0 {
                0.0
            } else if g >= 20.0 {
                1.0
            } else {
                1.0 / (1.0 + (-g).exp())
            };
            out[i] = (g * sig) * up[i];
        }
        Ok(())
    }
}

fn scale_rope_freq_at(
    base_theta: f32,
    pair_idx: usize,
    dim_pairs: usize,
    scaling: Option<&RopeScalingConfig>,
    seq_len: usize,
) -> Result<f32, K3Error> {
    match scaling {
        None => Ok(base_theta),
        Some(RopeScalingConfig::Linear { factor }) => {
            if !factor.is_finite() || *factor <= 0.0 {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "rope".to_owned(),
                    reason: format!("invalid linear RoPE factor {factor}"),
                });
            }
            Ok(base_theta / factor)
        }
        Some(RopeScalingConfig::Llama3Smooth {
            factor,
            low_freq_factor,
            high_freq_factor,
            original_max_position_embeddings,
        }) => {
            if !factor.is_finite()
                || *factor <= 0.0
                || !low_freq_factor.is_finite()
                || *low_freq_factor <= 0.0
                || !high_freq_factor.is_finite()
                || *high_freq_factor <= 0.0
                || *original_max_position_embeddings == 0
                || low_freq_factor >= high_freq_factor
            {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "rope".to_owned(),
                    reason: "invalid smooth RoPE scaling parameters".to_owned(),
                });
            }
            let wavelen = (2.0_f32 * PI) / base_theta;
            #[expect(clippy::cast_precision_loss, reason = "context length fits in f32")]
            let orig_f32 = *original_max_position_embeddings as f32;
            let low_wavelen = orig_f32 / low_freq_factor;
            let high_wavelen = orig_f32 / high_freq_factor;
            if wavelen < high_wavelen {
                Ok(base_theta)
            } else if wavelen > low_wavelen {
                Ok(base_theta / factor)
            } else {
                let smooth = (((orig_f32 / wavelen) - low_freq_factor)
                    / (high_freq_factor - low_freq_factor))
                    .clamp(0.0, 1.0);
                Ok((1.0_f32 - smooth) * (base_theta / factor) + smooth * base_theta)
            }
        }
        Some(RopeScalingConfig::LongRope {
            short_factor,
            long_factor,
            original_max_position_embeddings,
        }) => {
            if short_factor.len() != dim_pairs || long_factor.len() != dim_pairs {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "rope".to_owned(),
                    reason: "LongRope factor lengths must match head_dim / 2".to_owned(),
                });
            }
            let s_fac = short_factor[pair_idx];
            let l_fac = long_factor[pair_idx];
            if !s_fac.is_finite() || s_fac <= 0.0 || !l_fac.is_finite() || l_fac <= 0.0 {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "rope".to_owned(),
                    reason: format!("invalid LongRope factors short={s_fac}, long={l_fac}"),
                });
            }
            let f = if seq_len > *original_max_position_embeddings {
                l_fac
            } else {
                s_fac
            };
            Ok(base_theta / f)
        }
    }
}

/// Precomputes `RoPE` inverse frequency table `inv_freq[0..head_dim/2]` without heap allocation.
pub(crate) fn fill_rope_inv_freq_compat(
    head_dim: usize,
    theta: f32,
    scaling: Option<&RopeScalingConfig>,
    seq_len: usize,
    inv_freq_out: &mut [f32],
) -> Result<(), K3Error> {
    if head_dim == 0 || head_dim % 2 != 0 || !theta.is_finite() || theta <= 0.0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: "rope".to_owned(),
            reason: "invalid RoPE parameters".to_owned(),
        });
    }
    let dim_pairs = head_dim / 2;
    if inv_freq_out.len() != dim_pairs {
        return Err(K3Error::CapabilityMismatch {
            architecture: "rope".to_owned(),
            reason: format!(
                "inv_freq_out length {} must equal head_dim / 2 ({dim_pairs})",
                inv_freq_out.len()
            ),
        });
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "head_dim fits comfortably in f32"
    )]
    let hd_f32 = head_dim as f32;
    for (i, slot) in inv_freq_out.iter_mut().enumerate() {
        #[expect(clippy::cast_precision_loss, reason = "index fits cleanly in f32")]
        let base_theta = 1.0_f32 / theta.powf(((2 * i) as f32) / hd_f32);
        *slot = scale_rope_freq_at(base_theta, i, dim_pairs, scaling, seq_len)?;
    }
    Ok(())
}

/// Precomputes `RoPE` inverse frequency table `inv_freq[0..head_dim/2]`.
pub(crate) fn rope_inv_freq_compat(
    head_dim: usize,
    theta: f32,
    scaling: Option<&RopeScalingConfig>,
    seq_len: usize,
) -> Result<Vec<f32>, K3Error> {
    if head_dim == 0 || head_dim % 2 != 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: "rope".to_owned(),
            reason: "invalid RoPE parameters".to_owned(),
        });
    }
    let mut inv_freq = vec![0.0_f32; head_dim / 2];
    fill_rope_inv_freq_compat(head_dim, theta, scaling, seq_len, &mut inv_freq)?;
    Ok(inv_freq)
}

/// Executes grouped-query causal attention over the active KV cache slice using caller-provided scratch.
#[expect(
    clippy::too_many_arguments,
    reason = "matches gqa_causal_attention_with_scratch_f32 signature"
)]
pub(crate) fn gqa_attention_with_scratch_compat(
    out: &mut [f32],
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads_q: usize,
    n_heads_kv: usize,
    head_dim: usize,
    seq_len: usize,
    scale: f32,
    scores_scratch: &mut [f32],
) -> Result<(), K3Error> {
    #[cfg(feature = "with-kernels")]
    {
        gqa_causal_attention_with_scratch_f32(
            out,
            q,
            k_cache,
            v_cache,
            n_heads_q,
            n_heads_kv,
            head_dim,
            seq_len,
            scale,
            scores_scratch,
        )
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        gqa_attention_with_scratch_portable(
            out,
            q,
            k_cache,
            v_cache,
            n_heads_q,
            n_heads_kv,
            head_dim,
            seq_len,
            scale,
            scores_scratch,
        )
    }
}

/// Executes multi-token batched causal GQA prefill over `[m, n_heads_q, head_dim]` with optional
/// sliding window and starting sequence offset `start_pos`.
#[expect(
    clippy::too_many_arguments,
    reason = "matches gqa_causal_attention_prefill_f32 signature"
)]
pub(crate) fn gqa_causal_attention_prefill_compat(
    out: &mut [f32],
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    m: usize,
    n_heads_q: usize,
    n_heads_kv: usize,
    head_dim: usize,
    total_seq_len: usize,
    start_pos: usize,
    sliding_window: Option<usize>,
    scale: f32,
    scores_scratch: &mut [f32],
) -> Result<(), K3Error> {
    #[cfg(feature = "with-kernels")]
    {
        let config =
            AttentionMaskConfig::causal(start_pos, scale).with_sliding_window(sliding_window);
        gqa_causal_attention_prefill_f32(
            out,
            q,
            k_cache,
            v_cache,
            m,
            n_heads_q,
            n_heads_kv,
            head_dim,
            total_seq_len,
            config,
            scores_scratch,
        )
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        gqa_attention_prefill_portable(
            out,
            q,
            k_cache,
            v_cache,
            m,
            n_heads_q,
            n_heads_kv,
            head_dim,
            total_seq_len,
            start_pos,
            sliding_window,
            scale,
            scores_scratch,
        )
    }
}

fn matmul_f32_rows(
    output: &mut [f32],
    weights: &TensorView<'_>,
    m: usize,
    input: &[f32],
    rows: usize,
    cols: usize,
) -> Result<(), K3Error> {
    let raw = weights.as_bytes();
    let row_bytes = cols * 4;
    if raw.len() < rows * row_bytes {
        return Err(tensor_bounds_err(
            weights,
            rows * row_bytes,
            "truncated F32 matrix payload",
        ));
    }

    let mut row_chunk = [0.0_f32; 256];
    for r in 0..rows {
        let base = r * row_bytes;
        for c in 0..cols {
            let off = base + c * 4;
            let val = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
            if !val.is_finite() {
                return Err(tensor_bounds_err(
                    weights,
                    off,
                    "non-finite F32 element encountered in matrix weight",
                ));
            }
        }
        for t in 0..m {
            let x_row = &input[t * cols..(t + 1) * cols];
            let mut acc = 0.0_f32;
            let mut col = 0_usize;
            while col < cols {
                let n = (cols - col).min(row_chunk.len());
                for (i, dst) in row_chunk[..n].iter_mut().enumerate() {
                    let off = base + (col + i) * 4;
                    *dst = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                }
                acc += dot_f32_compat(&row_chunk[..n], &x_row[col..col + n]);
                col += n;
            }
            output[t * rows + r] = acc;
        }
    }
    Ok(())
}

#[inline]
pub(crate) fn dot_f32_compat(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(feature = "with-kernels")]
    {
        BaselineKernel::new().dot_product_f32(a, b)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
    }
}

#[inline]
fn f16_to_f32_compat(bits: u16) -> f32 {
    #[cfg(feature = "with-kernels")]
    {
        f16_to_f32_finite_fast(bits)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        f16_to_f32_portable(bits)
    }
}

#[inline]
fn bf16_to_f32_compat(bits: u16) -> f32 {
    #[cfg(feature = "with-kernels")]
    {
        bf16_to_f32_finite_fast(bits)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        bf16_to_f32_portable(bits)
    }
}

pub(crate) fn tensor_bounds_err(tensor: &TensorView<'_>, offset: usize, reason: &str) -> K3Error {
    K3Error::TensorBoundsError {
        tensor_name: tensor.name().to_owned(),
        offset,
        byte_len: tensor.byte_len(),
        buffer_len: tensor.as_bytes().len(),
        reason: reason.to_owned(),
    }
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn f16_to_f32_portable(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 0x0001);
    let exp = u32::from((bits >> 10) & 0x001F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        let mut m = mant;
        let mut e = 127_u32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits((sign << 31) | (e << 23) | (m << 13));
    }
    if exp == 0x1F {
        return if sign == 1 { -0.0625 } else { 0.0625 };
    }
    f32::from_bits((sign << 31) | ((exp + (127 - 15)) << 23) | (mant << 13))
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn bf16_to_f32_portable(bits: u16) -> f32 {
    let exp = (bits >> 7) & 0x00FF;
    let sign = (bits >> 15) & 0x0001;
    if exp == 0x00FF {
        return if sign == 1 { -0.0625 } else { 0.0625 };
    }
    f32::from_bits(u32::from(bits) << 16)
}

#[cfg(not(feature = "with-kernels"))]
fn dequantize_row_portable(
    table: &TensorView<'_>,
    row_idx: usize,
    out: &mut [f32],
) -> Result<(), K3Error> {
    let cols = out.len();
    if cols == 0 {
        return Err(tensor_bounds_err(table, 0, "output slice cannot be empty"));
    }
    let total = table.num_elements();
    if total == 0 || total % cols != 0 {
        return Err(tensor_bounds_err(
            table,
            0,
            "tensor elements not a multiple of row width",
        ));
    }
    let num_rows = total / cols;
    let _ = resolve_2d_dims(table, num_rows, cols)?;
    if row_idx >= num_rows {
        return Err(tensor_bounds_err(
            table,
            row_idx,
            &format!("row index {row_idx} out of bounds for {num_rows} rows"),
        ));
    }

    let quant = table.quant();
    let block_elems = quant.block_elements();
    if cols % block_elems != 0 {
        return Err(tensor_bounds_err(
            table,
            0,
            &format!(
                "row width {cols} not divisible by {} block size {block_elems}",
                quant.as_str()
            ),
        ));
    }
    let block_bytes = quant.block_bytes();
    let row_bytes = (cols / block_elems) * block_bytes;
    let row_start = row_idx * row_bytes;
    let row_end = row_start + row_bytes;
    let raw = table.as_bytes();
    if row_end > raw.len() {
        return Err(tensor_bounds_err(table, row_start, "truncated row payload"));
    }

    let row_slice = &raw[row_start..row_end];
    match quant {
        QuantType::F32 => {
            for (i, dst) in out.iter_mut().enumerate() {
                let off = i * 4;
                *dst = f32::from_le_bytes([
                    row_slice[off],
                    row_slice[off + 1],
                    row_slice[off + 2],
                    row_slice[off + 3],
                ]);
            }
        }
        QuantType::F16 => {
            for (i, dst) in out.iter_mut().enumerate() {
                let off = i * 2;
                *dst =
                    f16_to_f32_portable(u16::from_le_bytes([row_slice[off], row_slice[off + 1]]));
            }
        }
        QuantType::BF16 => {
            for (i, dst) in out.iter_mut().enumerate() {
                let off = i * 2;
                *dst =
                    bf16_to_f32_portable(u16::from_le_bytes([row_slice[off], row_slice[off + 1]]));
            }
        }
        QuantType::Q4_0
        | QuantType::Q8_0
        | QuantType::Q4_K_M
        | QuantType::Q5_K
        | QuantType::Q6_K => {
            decode_quant_row_portable(quant, row_slice, out);
        }
        other => {
            return Err(K3Error::CapabilityMismatch {
                architecture: "mistral".to_owned(),
                reason: format!("unsupported embedding quant {}", other.as_str()),
            });
        }
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
fn matmul_portable(
    output: &mut [f32],
    weights: &TensorView<'_>,
    m: usize,
    input: &[f32],
    rows: usize,
    cols: usize,
) -> Result<(), K3Error> {
    let quant = weights.quant();
    if !matches!(
        quant,
        QuantType::F16
            | QuantType::BF16
            | QuantType::Q4_0
            | QuantType::Q8_0
            | QuantType::Q4_K_M
            | QuantType::Q5_K
            | QuantType::Q6_K
    ) {
        return Err(K3Error::CapabilityMismatch {
            architecture: "mistral".to_owned(),
            reason: format!(
                "unsupported quant {} for matrix '{}'",
                quant.as_str(),
                weights.name()
            ),
        });
    }

    let block_elems = quant.block_elements();
    if cols % block_elems != 0 {
        return Err(tensor_bounds_err(
            weights,
            0,
            &format!(
                "input length {cols} is not divisible by {} block size {block_elems}",
                quant.as_str()
            ),
        ));
    }

    let block_bytes = quant.block_bytes();
    let row_bytes = (cols / block_elems) * block_bytes;
    let raw = weights.as_bytes();
    if raw.len() < rows * row_bytes {
        return Err(tensor_bounds_err(
            weights,
            rows * row_bytes,
            "truncated matrix payload",
        ));
    }

    let mut block_buf = [0.0_f32; 256];
    let n_blocks = cols / block_elems;
    for r in 0..rows {
        let row_slice = &raw[r * row_bytes..(r + 1) * row_bytes];
        for t in 0..m {
            let x_row = &input[t * cols..(t + 1) * cols];
            let mut acc = 0.0_f32;
            match quant {
                QuantType::F16 | QuantType::BF16 => {
                    let mut col = 0_usize;
                    while col < cols {
                        let n = (cols - col).min(block_buf.len());
                        for (i, dst) in block_buf[..n].iter_mut().enumerate() {
                            let off = (col + i) * 2;
                            let bits = u16::from_le_bytes([row_slice[off], row_slice[off + 1]]);
                            *dst = if quant == QuantType::F16 {
                                f16_to_f32_portable(bits)
                            } else {
                                bf16_to_f32_portable(bits)
                            };
                        }
                        acc += dot_f32_compat(&block_buf[..n], &x_row[col..col + n]);
                        col += n;
                    }
                }
                _ => {
                    for blk in 0..n_blocks {
                        let b_slice = &row_slice[blk * block_bytes..(blk + 1) * block_bytes];
                        let dst = &mut block_buf[..block_elems];
                        decode_quant_row_portable(quant, b_slice, dst);
                        let x_sub = &x_row[blk * block_elems..(blk + 1) * block_elems];
                        acc += dot_f32_compat(dst, x_sub);
                    }
                }
            }
            output[t * rows + r] = acc;
        }
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn decode_quant_row_portable(quant: QuantType, row_slice: &[u8], out: &mut [f32]) {
    let block_elems = quant.block_elements();
    let block_bytes = quant.block_bytes();
    for (blk_idx, chunk) in out.chunks_exact_mut(block_elems).enumerate() {
        let block = &row_slice[blk_idx * block_bytes..(blk_idx + 1) * block_bytes];
        match quant {
            QuantType::Q4_0 => decode_q4_0_portable(block, chunk),
            QuantType::Q8_0 => decode_q8_0_portable(block, chunk),
            QuantType::Q4_K_M => decode_q4_k_m_portable(block, chunk),
            QuantType::Q5_K => decode_q5_k_portable(block, chunk),
            QuantType::Q6_K => decode_q6_k_portable(block, chunk),
            _ => chunk.fill(0.0),
        }
    }
}

#[cfg(not(feature = "with-kernels"))]
fn decode_q4_0_portable(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32_portable(u16::from_le_bytes([block[0], block[1]]));
    if d == 0.0 {
        out.fill(0.0);
        return;
    }
    for i in 0..16 {
        let b = block[2 + i];
        #[expect(clippy::cast_possible_wrap, reason = "4-bit nibble offset by -8")]
        let q0 = ((b & 0x0F) as i8) - 8;
        #[expect(clippy::cast_possible_wrap, reason = "4-bit nibble offset by -8")]
        let q1 = (((b >> 4) & 0x0F) as i8) - 8;
        out[i] = d * f32::from(q0);
        out[i + 16] = d * f32::from(q1);
    }
}

#[cfg(not(feature = "with-kernels"))]
fn decode_q8_0_portable(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32_portable(u16::from_le_bytes([block[0], block[1]]));
    if d == 0.0 {
        out.fill(0.0);
        return;
    }
    #[expect(
        clippy::cast_possible_wrap,
        reason = "reinterpreting byte as signed i8"
    )]
    for i in 0..32 {
        out[i] = d * f32::from(block[2 + i] as i8);
    }
}

#[cfg(not(feature = "with-kernels"))]
fn unpack_kquant_scales(scales: &[u8]) -> ([u8; 8], [u8; 8]) {
    let mut sc = [0_u8; 8];
    let mut m = [0_u8; 8];
    for j in 0..4 {
        sc[j] = scales[j] & 0x3F;
        m[j] = scales[j + 4] & 0x3F;
    }
    for j in 4..8 {
        sc[j] = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        m[j] = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
    }
    (sc, m)
}

#[cfg(not(feature = "with-kernels"))]
fn decode_q4_k_m_portable(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32_portable(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32_portable(u16::from_le_bytes([block[2], block[3]]));
    let (sc, m) = unpack_kquant_scales(&block[4..16]);
    let qs = &block[16..144];
    for chunk in 0..4 {
        let d1 = d * f32::from(sc[chunk * 2]);
        let m1 = dmin * f32::from(m[chunk * 2]);
        let d2 = d * f32::from(sc[chunk * 2 + 1]);
        let m2 = dmin * f32::from(m[chunk * 2 + 1]);
        for l in 0..32 {
            out[chunk * 64 + l] = d1 * f32::from(qs[chunk * 32 + l] & 0x0F) - m1;
            out[chunk * 64 + 32 + l] = d2 * f32::from(qs[chunk * 32 + l] >> 4) - m2;
        }
    }
}

#[cfg(not(feature = "with-kernels"))]
fn decode_q5_k_portable(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32_portable(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32_portable(u16::from_le_bytes([block[2], block[3]]));
    if d == 0.0 && dmin == 0.0 {
        out.fill(0.0);
        return;
    }
    let (sc, m) = unpack_kquant_scales(&block[4..16]);
    let qh = &block[16..48];
    let qs = &block[48..176];
    let mut u1 = 1_u8;
    let mut u2 = 2_u8;
    for chunk in 0..4 {
        let d1 = d * f32::from(sc[chunk * 2]);
        let m1 = dmin * f32::from(m[chunk * 2]);
        let d2 = d * f32::from(sc[chunk * 2 + 1]);
        let m2 = dmin * f32::from(m[chunk * 2 + 1]);
        for l in 0..32 {
            let q1 = (qs[chunk * 32 + l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
            let q2 = (qs[chunk * 32 + l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
            out[chunk * 64 + l] = d1 * f32::from(q1) - m1;
            out[chunk * 64 + 32 + l] = d2 * f32::from(q2) - m2;
        }
        u1 <<= 2;
        u2 <<= 2;
    }
}

#[cfg(not(feature = "with-kernels"))]
fn decode_q6_k_portable(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32_portable(u16::from_le_bytes([block[208], block[209]]));
    if d == 0.0 {
        out.fill(0.0);
        return;
    }
    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    for (half_idx, n) in [0_usize, 128_usize].into_iter().enumerate() {
        let low_base = half_idx * 64;
        let high_base = half_idx * 32;
        let scale_base = half_idx * 8;
        for l in 0..32 {
            let is = l / 16;
            #[expect(clippy::cast_possible_wrap, reason = "quant offset by -32")]
            let q1 = (((ql[low_base + l] & 0x0F) | ((qh[high_base + l] & 0x03) << 4)) as i8) - 32;
            #[expect(clippy::cast_possible_wrap, reason = "quant offset by -32")]
            let q2 = (((ql[low_base + l + 32] & 0x0F) | (((qh[high_base + l] >> 2) & 0x03) << 4))
                as i8)
                - 32;
            #[expect(clippy::cast_possible_wrap, reason = "quant offset by -32")]
            let q3 = ((((ql[low_base + l] >> 4) & 0x0F) | (((qh[high_base + l] >> 4) & 0x03) << 4))
                as i8)
                - 32;
            #[expect(clippy::cast_possible_wrap, reason = "quant offset by -32")]
            let q4 = ((((ql[low_base + l + 32] >> 4) & 0x0F)
                | (((qh[high_base + l] >> 6) & 0x03) << 4)) as i8)
                - 32;
            #[expect(clippy::cast_possible_wrap, reason = "signed scale byte")]
            let sc1 = f32::from(scales[scale_base + is] as i8);
            #[expect(clippy::cast_possible_wrap, reason = "signed scale byte")]
            let sc2 = f32::from(scales[scale_base + is + 2] as i8);
            #[expect(clippy::cast_possible_wrap, reason = "signed scale byte")]
            let sc3 = f32::from(scales[scale_base + is + 4] as i8);
            #[expect(clippy::cast_possible_wrap, reason = "signed scale byte")]
            let sc4 = f32::from(scales[scale_base + is + 6] as i8);
            out[n + l] = d * sc1 * f32::from(q1);
            out[n + l + 32] = d * sc2 * f32::from(q2);
            out[n + l + 64] = d * sc3 * f32::from(q3);
            out[n + l + 96] = d * sc4 * f32::from(q4);
        }
    }
}

#[cfg(not(feature = "with-kernels"))]
fn softmax_scores_portable(scores: &mut [f32]) {
    let mut max_score = f32::NEG_INFINITY;
    for &s in scores.iter() {
        if s > max_score {
            max_score = s;
        }
    }
    let mut sum_exp = 0.0_f32;
    for s in scores.iter_mut() {
        let w = (*s - max_score).exp();
        *s = w;
        sum_exp += w;
    }
    let inv_sum = if sum_exp > 0.0 && sum_exp.is_finite() {
        1.0_f32 / sum_exp
    } else {
        0.0
    };
    for s in scores.iter_mut() {
        *s *= inv_sum;
    }
}

#[cfg(not(feature = "with-kernels"))]
#[expect(
    clippy::too_many_arguments,
    reason = "matches gqa_causal_attention_with_scratch_f32 signature"
)]
fn gqa_attention_with_scratch_portable(
    out: &mut [f32],
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads_q: usize,
    n_heads_kv: usize,
    head_dim: usize,
    seq_len: usize,
    scale: f32,
    scores_scratch: &mut [f32],
) -> Result<(), K3Error> {
    if n_heads_q == 0 || n_heads_kv == 0 || head_dim == 0 || seq_len == 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: "gqa".to_owned(),
            reason: "GQA dimensions must be non-zero".to_owned(),
        });
    }
    if n_heads_q % n_heads_kv != 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: "gqa".to_owned(),
            reason: format!("n_heads_q ({n_heads_q}) not divisible by n_heads_kv ({n_heads_kv})"),
        });
    }
    let q_expected = n_heads_q * head_dim;
    let kv_expected = seq_len * n_heads_kv * head_dim;
    if q.len() != q_expected
        || out.len() != q_expected
        || k_cache.len() != kv_expected
        || v_cache.len() != kv_expected
        || scores_scratch.len() < seq_len
    {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "gqa".to_owned(),
            offset: 0,
            byte_len: size_of_val(k_cache),
            buffer_len: kv_expected * size_of::<f32>(),
            reason: "GQA buffer length mismatch".to_owned(),
        });
    }

    let kv_group_size = n_heads_q / n_heads_kv;
    let kv_stride = n_heads_kv * head_dim;
    let scores = &mut scores_scratch[..seq_len];

    for h in 0..n_heads_q {
        let kv_h = h / kv_group_size;
        let q_head = &q[h * head_dim..(h + 1) * head_dim];
        for (t, score_slot) in scores.iter_mut().enumerate() {
            let k_off = t * kv_stride + kv_h * head_dim;
            *score_slot = dot_f32_compat(q_head, &k_cache[k_off..k_off + head_dim]) * scale;
        }
        softmax_scores_portable(scores);
        let out_head = &mut out[h * head_dim..(h + 1) * head_dim];
        out_head.fill(0.0);
        for (t, &prob) in scores.iter().enumerate() {
            if prob == 0.0_f32 {
                continue;
            }
            let v_off = t * kv_stride + kv_h * head_dim;
            for (dst, &v_val) in out_head.iter_mut().zip(&v_cache[v_off..v_off + head_dim]) {
                *dst += prob * v_val;
            }
        }
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
#[expect(
    clippy::too_many_arguments,
    reason = "matches gqa_causal_attention_prefill_f32 signature"
)]
fn gqa_attention_prefill_portable(
    out: &mut [f32],
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    m: usize,
    n_heads_q: usize,
    n_heads_kv: usize,
    head_dim: usize,
    total_seq_len: usize,
    start_pos: usize,
    sliding_window: Option<usize>,
    scale: f32,
    scores_scratch: &mut [f32],
) -> Result<(), K3Error> {
    if m == 0 || n_heads_q == 0 || n_heads_kv == 0 || head_dim == 0 || total_seq_len == 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: "gqa".to_owned(),
            reason: "GQA prefill dimensions must be non-zero".to_owned(),
        });
    }
    if n_heads_q % n_heads_kv != 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: "gqa".to_owned(),
            reason: format!("n_heads_q ({n_heads_q}) not divisible by n_heads_kv ({n_heads_kv})"),
        });
    }
    if sliding_window == Some(0) || !scale.is_finite() {
        return Err(K3Error::CapabilityMismatch {
            architecture: "gqa".to_owned(),
            reason: "invalid GQA sliding window or non-finite scale".to_owned(),
        });
    }
    let query_end = start_pos
        .checked_add(m)
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: "gqa_start_pos".to_owned(),
            offset: start_pos,
            byte_len: m,
            buffer_len: total_seq_len,
            reason: "start_pos + m overflow".to_owned(),
        })?;
    if query_end > total_seq_len {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "gqa_start_pos".to_owned(),
            offset: start_pos,
            byte_len: m,
            buffer_len: total_seq_len,
            reason: format!("start_pos + m ({query_end}) > total_seq_len ({total_seq_len})"),
        });
    }
    let q_expected = m * n_heads_q * head_dim;
    let kv_stride = n_heads_kv * head_dim;
    let kv_expected = total_seq_len * kv_stride;
    let min_scratch = sliding_window.map_or(query_end, |w| w.min(query_end));
    if q.len() != q_expected
        || out.len() != q_expected
        || k_cache.len() < kv_expected
        || v_cache.len() < kv_expected
        || scores_scratch.len() < min_scratch
    {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "gqa_prefill".to_owned(),
            offset: 0,
            byte_len: size_of_val(k_cache),
            buffer_len: kv_expected * size_of::<f32>(),
            reason: "GQA prefill buffer or scratch length mismatch".to_owned(),
        });
    }

    let group_size = n_heads_q / n_heads_kv;
    for kv_h in 0..n_heads_kv {
        let kv_head_offset = kv_h * head_dim;
        for m_idx in 0..m {
            let query_pos = start_pos + m_idx;
            let valid_end = (query_pos + 1).min(total_seq_len);
            let valid_start =
                sliding_window.map_or(0, |w| query_pos.saturating_add(1).saturating_sub(w));
            let active_len = valid_end.saturating_sub(valid_start);
            let score_buf = &mut scores_scratch[..active_len];

            for g in 0..group_size {
                let q_h = kv_h * group_size + g;
                let q_slice = &q[(m_idx * n_heads_q + q_h) * head_dim..][..head_dim];
                for (slot, s) in score_buf.iter_mut().zip(valid_start..valid_end) {
                    let kv_off = s * kv_stride + kv_head_offset;
                    *slot = dot_f32_compat(q_slice, &k_cache[kv_off..kv_off + head_dim]) * scale;
                }
                if active_len > 0 {
                    softmax_scores_portable(score_buf);
                }
                let out_slice = &mut out[(m_idx * n_heads_q + q_h) * head_dim..][..head_dim];
                out_slice.fill(0.0_f32);
                for (s, &weight) in (valid_start..valid_end).zip(score_buf.iter()) {
                    if weight == 0.0_f32 {
                        continue;
                    }
                    let kv_off = s * kv_stride + kv_head_offset;
                    for (dst, &v_val) in out_slice
                        .iter_mut()
                        .zip(&v_cache[kv_off..kv_off + head_dim])
                    {
                        *dst += weight * v_val;
                    }
                }
            }
        }
    }
    Ok(())
}
