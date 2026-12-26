//! Halo-padded row-strip `3x3` convolution and fused nearest-2x upsample +
//! convolution for memory-bounded exact VAE decoding (#1915).
//!
//! MLX routes large `3x3` stride-1 convolutions with `C, O % 32 == 0` through
//! Winograd, which allocates `inp_wg` + `out_wg` + `in_padded` scratch buffers
//! totaling ~2.3 GB at `1024x1024x256`. Because a `3x3` convolution has a
//! strictly local 1-pixel receptive field, evaluating horizontal row strips
//! with a 1-row input halo (2 rows after nearest-2x upsampling) bounds Winograd
//! scratch to ~0.16-0.31 GB while keeping the convolution math identical to
//! full-frame execution (unlike tiled VAE decoding, GroupNorm still sees the
//! complete activation map).

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;

use super::{
    ChannelLastConv2d, VaeActivationNorm, VaeEvaluationMode, VaePrimitiveError, VaeResnetBlock,
    VaeUpBlock, nearest_2x_spatial_upsample,
};

/// Minimum activation volume (`height * width * max(in_c, out_c)`) before
/// splitting a `3x3` convolution into halo-padded row strips (`128 MiB` in BF16).
const STRIP_ACTIVATION_ELEMENT_THRESHOLD: usize = 64 * 1024 * 1024;

/// Target activation volume per strip (`64 MiB` in BF16), giving 128-row strips
/// at `512x512x512` and `1024x1024x256` and 256-row strips at `1024x1024x128`.
const TARGET_STRIP_ACTIVATION_ELEMENTS: usize = 32 * 1024 * 1024;

const MINIMUM_STRIP_ROWS: i32 = 32;

impl ChannelLastConv2d {
    /// Applies a `3x3`, `padding = 1` convolution consuming `channel_last_input`,
    /// splitting large maps into halo-padded horizontal strips so MLX Winograd
    /// scratch stays bounded and freeing the full input before concatenation.
    pub fn forward_consuming_strip_bounded(
        &self,
        runtime: &MlxRuntime,
        channel_last_input: MlxArray,
    ) -> Result<MlxArray, VaePrimitiveError> {
        let [batch, height, width, in_channels] = validate_nhwc_rank4(&channel_last_input)?;
        let out_channels = self.validate_3x3_pad1_or_fallback()?;
        if let Some(out_channels) = out_channels {
            let max_channels = in_channels.max(out_channels);
            if should_strip_split(height, width, max_channels) {
                let strip_rows = compute_even_strip_rows(height, width, max_channels);
                return self.run_halo_strips(
                    runtime,
                    channel_last_input,
                    [batch, height, width, in_channels],
                    out_channels,
                    strip_rows,
                );
            }
        }
        let output = self.forward(runtime, &channel_last_input, VaeEvaluationMode::Lazy)?;
        drop(channel_last_input);
        output.evaluate()?;
        Ok(output)
    }

    /// Performs nearest-2x spatial upsampling followed by a `3x3`, `padding = 1`
    /// convolution consuming `low_res_input`. For large output maps, only one
    /// halo-padded strip is upsampled at a time so neither the full upsampled
    /// activation nor full Winograd scratch ever materializes.
    pub fn forward_nearest_2x_upsample_consuming(
        &self,
        runtime: &MlxRuntime,
        low_res_input: MlxArray,
    ) -> Result<MlxArray, VaePrimitiveError> {
        let [batch, in_height, in_width, in_channels] = validate_nhwc_rank4(&low_res_input)?;
        let out_height = in_height
            .checked_mul(2)
            .ok_or_else(|| VaePrimitiveError::Geometry("upsample height overflow".to_owned()))?;
        let out_width = in_width
            .checked_mul(2)
            .ok_or_else(|| VaePrimitiveError::Geometry("upsample width overflow".to_owned()))?;
        if let Some(out_channels) = self.validate_3x3_pad1_or_fallback()? {
            let max_channels = in_channels.max(out_channels);
            if should_strip_split(out_height, out_width, max_channels) {
                let out_strip_rows = compute_even_strip_rows(out_height, out_width, max_channels);
                return self.run_upsample_halo_strips(
                    runtime,
                    low_res_input,
                    [batch, in_height, in_width, in_channels],
                    out_channels,
                    out_strip_rows,
                );
            }
        }
        let upsampled =
            nearest_2x_spatial_upsample(runtime, &low_res_input, VaeEvaluationMode::Lazy)?;
        drop(low_res_input);
        let output = self.forward(runtime, &upsampled, VaeEvaluationMode::Lazy)?;
        drop(upsampled);
        output.evaluate()?;
        Ok(output)
    }

    #[cfg(test)]
    pub(super) fn forward_consuming_with_strip_rows(
        &self,
        runtime: &MlxRuntime,
        channel_last_input: MlxArray,
        strip_rows: i32,
    ) -> Result<MlxArray, VaePrimitiveError> {
        let shape = validate_nhwc_rank4(&channel_last_input)?;
        let out_channels = self
            .validate_3x3_pad1_or_fallback()?
            .ok_or_else(|| VaePrimitiveError::Geometry("strip conv requires 3x3 pad=1".into()))?;
        self.run_halo_strips(runtime, channel_last_input, shape, out_channels, strip_rows)
    }

    #[cfg(test)]
    pub(super) fn forward_nearest_2x_upsample_with_strip_rows(
        &self,
        runtime: &MlxRuntime,
        low_res_input: MlxArray,
        out_strip_rows: i32,
    ) -> Result<MlxArray, VaePrimitiveError> {
        let shape = validate_nhwc_rank4(&low_res_input)?;
        let out_channels = self
            .validate_3x3_pad1_or_fallback()?
            .ok_or_else(|| VaePrimitiveError::Geometry("strip conv requires 3x3 pad=1".into()))?;
        self.run_upsample_halo_strips(runtime, low_res_input, shape, out_channels, out_strip_rows)
    }

    fn validate_3x3_pad1_or_fallback(&self) -> Result<Option<i32>, VaePrimitiveError> {
        let weight_shape = self.weight.shape();
        if weight_shape.len() != 4 {
            return Err(VaePrimitiveError::Geometry(format!(
                "conv2d weight must be rank-4 OHWI, received {weight_shape:?}"
            )));
        }
        let is_3x3_pad1 = self.padding == 1 && weight_shape[1] == 3 && weight_shape[2] == 3;
        Ok(is_3x3_pad1.then_some(weight_shape[0]))
    }

    fn run_halo_strips(
        &self,
        runtime: &MlxRuntime,
        channel_last_input: MlxArray,
        shape: [i32; 4],
        out_channels: i32,
        strip_rows: i32,
    ) -> Result<MlxArray, VaePrimitiveError> {
        let [batch, height, width, in_channels] = shape;
        let strip_rows = validate_strip_rows(strip_rows)?;
        let mut completed_strips = Vec::new();
        let mut row_start = 0_i32;
        while row_start < height {
            let row_end = (row_start + strip_rows).min(height);
            let in_start = (row_start - 1).max(0);
            let in_end = (row_end + 1).min(height);
            let keep_start = row_start - in_start;
            let keep_end = keep_start + (row_end - row_start);
            let input_strip = runtime.slice(
                &channel_last_input,
                &[0, in_start, 0, 0],
                &[batch, in_end, width, in_channels],
                &[1, 1, 1, 1],
            )?;
            let biased_strip = self.convolve_and_trim_strip(
                runtime,
                &input_strip,
                [batch, keep_start, keep_end, width, out_channels],
            )?;
            completed_strips.push(biased_strip);
            row_start = row_end;
        }
        drop(channel_last_input);
        concatenate_row_strips(runtime, completed_strips)
    }

    fn run_upsample_halo_strips(
        &self,
        runtime: &MlxRuntime,
        low_res_input: MlxArray,
        shape: [i32; 4],
        out_channels: i32,
        out_strip_rows: i32,
    ) -> Result<MlxArray, VaePrimitiveError> {
        let [batch, in_height, in_width, in_channels] = shape;
        let out_strip_rows = validate_even_strip_rows(out_strip_rows)?;
        let out_height = in_height * 2;
        let out_width = in_width * 2;
        let mut completed_strips = Vec::new();
        let mut out_start = 0_i32;
        while out_start < out_height {
            let out_end = (out_start + out_strip_rows).min(out_height);
            let in_start = if out_start == 0 { 0 } else { out_start / 2 - 1 };
            let in_end = if out_end == out_height {
                in_height
            } else {
                out_end / 2 + 1
            };
            let keep_start = out_start - 2 * in_start;
            let keep_end = keep_start + (out_end - out_start);
            let low_res_strip = runtime.slice(
                &low_res_input,
                &[0, in_start, 0, 0],
                &[batch, in_end, in_width, in_channels],
                &[1, 1, 1, 1],
            )?;
            let upsampled_strip =
                nearest_2x_spatial_upsample(runtime, &low_res_strip, VaeEvaluationMode::Lazy)?;
            let biased_strip = self.convolve_and_trim_strip(
                runtime,
                &upsampled_strip,
                [batch, keep_start, keep_end, out_width, out_channels],
            )?;
            completed_strips.push(biased_strip);
            out_start = out_end;
        }
        drop(low_res_input);
        concatenate_row_strips(runtime, completed_strips)
    }

    fn convolve_and_trim_strip(
        &self,
        runtime: &MlxRuntime,
        input_strip: &MlxArray,
        trim_bounds: [i32; 5],
    ) -> Result<MlxArray, VaePrimitiveError> {
        let [batch, keep_start, keep_end, width, out_channels] = trim_bounds;
        let conv_strip = self.conv2d_raw(runtime, input_strip)?;
        let trimmed_strip = runtime.slice(
            &conv_strip,
            &[0, keep_start, 0, 0],
            &[batch, keep_end, width, out_channels],
            &[1, 1, 1, 1],
        )?;
        // Adding bias materializes a compact contiguous strip buffer so MLX can
        // immediately release `conv_strip` and its Winograd workspace on eval.
        let biased_strip = runtime.add(&trimmed_strip, &self.bias)?;
        biased_strip.evaluate()?;
        Ok(biased_strip)
    }
}

impl<Norm> VaeResnetBlock<Norm> {
    /// Runs a residual block by value, evaluating each stage and splitting
    /// large `3x3` convolutions into halo-padded strips so prior full-frame
    /// activations and Winograd scratch never stack in memory.
    pub fn forward_consuming_bounded<Error>(
        &self,
        runtime: &MlxRuntime,
        input: MlxArray,
    ) -> Result<MlxArray, Error>
    where
        Norm: VaeActivationNorm<Error>,
        Error: From<VaePrimitiveError>,
    {
        let (residual, activated1) = match &self.shortcut {
            Some(shortcut) => {
                let residual = shortcut.forward(runtime, &input, VaeEvaluationMode::Lazy)?;
                residual.evaluate().map_err(VaePrimitiveError::from)?;
                let activated1 = self.norm1.forward_with_silu(runtime, &input)?;
                activated1.evaluate().map_err(VaePrimitiveError::from)?;
                // Shortcut and norm1 already read `input`, so release it before
                // conv1 allocates its strip buffers.
                drop(input);
                (residual, activated1)
            }
            None => {
                let activated1 = self.norm1.forward_with_silu(runtime, &input)?;
                activated1.evaluate().map_err(VaePrimitiveError::from)?;
                (input, activated1)
            }
        };
        let convolved1 = self
            .conv1
            .forward_consuming_strip_bounded(runtime, activated1)?;
        let activated2 = self.norm2.forward_with_silu(runtime, &convolved1)?;
        activated2.evaluate().map_err(VaePrimitiveError::from)?;
        drop(convolved1);
        let convolved2 = self
            .conv2
            .forward_consuming_strip_bounded(runtime, activated2)?;
        let residual_sum = runtime
            .add(&convolved2, &residual)
            .map_err(VaePrimitiveError::from)?;
        drop(convolved2);
        drop(residual);
        residual_sum.evaluate().map_err(VaePrimitiveError::from)?;
        Ok(residual_sum)
    }
}

impl<Norm> VaeUpBlock<Norm> {
    /// Threads `input` by value through all three residual stages and the
    /// optional fused nearest-2x upsampler using strip-bounded `3x3` conv2d.
    pub fn forward_consuming_bounded<Error>(
        &self,
        runtime: &MlxRuntime,
        input: MlxArray,
    ) -> Result<MlxArray, Error>
    where
        Norm: VaeActivationNorm<Error>,
        Error: From<VaePrimitiveError>,
    {
        let mut hidden_states = self.resnets[0].forward_consuming_bounded(runtime, input)?;
        hidden_states = self.resnets[1].forward_consuming_bounded(runtime, hidden_states)?;
        hidden_states = self.resnets[2].forward_consuming_bounded(runtime, hidden_states)?;
        if let Some(upsampler) = &self.upsampler {
            hidden_states =
                upsampler.forward_nearest_2x_upsample_consuming(runtime, hidden_states)?;
        }
        Ok(hidden_states)
    }
}

fn validate_nhwc_rank4(tensor: &MlxArray) -> Result<[i32; 4], VaePrimitiveError> {
    let shape = tensor.shape();
    if shape.len() != 4 || shape[0] <= 0 || shape[1] <= 0 || shape[2] <= 0 || shape[3] <= 0 {
        return Err(VaePrimitiveError::Geometry(format!(
            "strip conv expects positive rank-4 NHWC tensor, received {shape:?}"
        )));
    }
    Ok([shape[0], shape[1], shape[2], shape[3]])
}

fn validate_strip_rows(strip_rows: i32) -> Result<i32, VaePrimitiveError> {
    if strip_rows <= 0 {
        return Err(VaePrimitiveError::Geometry(
            "strip row height must be positive".to_owned(),
        ));
    }
    Ok(strip_rows)
}

fn validate_even_strip_rows(out_strip_rows: i32) -> Result<i32, VaePrimitiveError> {
    if out_strip_rows <= 0 || out_strip_rows % 2 != 0 {
        return Err(VaePrimitiveError::Geometry(
            "upsample strip row height must be a positive even integer".to_owned(),
        ));
    }
    Ok(out_strip_rows)
}

fn should_strip_split(height: i32, width: i32, max_channels: i32) -> bool {
    if height <= MINIMUM_STRIP_ROWS {
        return false;
    }
    let elements = (height as usize)
        .saturating_mul(width as usize)
        .saturating_mul(max_channels as usize);
    elements > STRIP_ACTIVATION_ELEMENT_THRESHOLD
}

fn compute_even_strip_rows(height: i32, width: i32, max_channels: i32) -> i32 {
    let elements_per_row = (width as usize)
        .saturating_mul(max_channels as usize)
        .max(1);
    let raw_rows = (TARGET_STRIP_ACTIVATION_ELEMENTS / elements_per_row) as i32;
    raw_rows.clamp(MINIMUM_STRIP_ROWS, height) & !1
}

fn concatenate_row_strips(
    runtime: &MlxRuntime,
    mut completed_strips: Vec<MlxArray>,
) -> Result<MlxArray, VaePrimitiveError> {
    if completed_strips.len() == 1 {
        return completed_strips.pop().ok_or_else(|| {
            VaePrimitiveError::Geometry("strip list unexpectedly empty".to_owned())
        });
    }
    let strip_refs: Vec<&MlxArray> = completed_strips.iter().collect();
    let concatenated = runtime.concatenate_axis(&strip_refs, 1)?;
    concatenated.evaluate()?;
    Ok(concatenated)
}
