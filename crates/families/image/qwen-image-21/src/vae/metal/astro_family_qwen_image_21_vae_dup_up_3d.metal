// Fused single-pass `QwenImage21DupUp3D` (`first_chunk = true`) spatial 2x
// upsample and channel-shuffle shortcut for the Qwen-Image-2.1 VAE decoder (#3536).
//
// Replaces 8 unfused broadcast/reshape/slice/transpose ops and 2 blocking
// `.evaluate()` barriers per residual up block with direct closed-form source
// channel indexing (`(oc * factor + temporal_offset + a * 2 + b) / repeats`)
// and zero intermediate buffers.
//
// @input input T
// @input geometry int32_t always-small
// @output upsampled T
// @template T typename
// @compile-with T=bfloat16_t
// @compile-with T=float
// @contract qwen-image-21 vae::fused_vae_kernels::fused_vae_kernels_tests
// @probe none, uses only standard Metal integer indexing

    const uint oc = thread_position_in_grid.x;
    const uint in_h = uint(geometry[0]);
    const uint in_w = uint(geometry[1]);
    const uint in_c = uint(geometry[2]);
    const uint out_c = uint(geometry[3]);
    if (oc >= out_c) {
        return;
    }

    const uint factor = uint(geometry[4]);
    const uint temporal_offset = uint(geometry[5]);
    const uint repeats = uint(geometry[6]);

    const uint pixel = threadgroup_position_in_grid.y;
    const uint batch_idx = threadgroup_position_in_grid.z;
    const uint out_w = 2u * in_w;
    const uint out_pixels = (2u * in_h) * out_w;

    const uint out_y = pixel / out_w;
    const uint out_x = pixel - out_y * out_w;
    const uint in_y = out_y >> 1u;
    const uint in_x = out_x >> 1u;
    const uint intra_tile = ((out_y & 1u) << 1u) | (out_x & 1u);
    const uint src_c = (oc * factor + temporal_offset + intra_tile) / repeats;

    const size_t src_index = ((((size_t)batch_idx * (size_t)in_h + (size_t)in_y)
        * (size_t)in_w + (size_t)in_x) * (size_t)in_c) + (size_t)src_c;
    const size_t dst_index = (((size_t)batch_idx * (size_t)out_pixels + (size_t)pixel)
        * (size_t)out_c) + (size_t)oc;
    upsampled[dst_index] = input[src_index];
