// Exact single-launch 11+11+10-bit radix-select top-K block index selector
// for Qwen 4 and Flash-Next sparse attention.
//
// Replaces MLX's full-row `argpartition_axis` sort over `[1, Q, B]` float32
// scores (`~8.2 ms` at `Q=512, B=28,800`) with one threadgroup per query row
// finding the exact K-th largest IEEE-754 float32 threshold in three histogram
// passes over 2048/2048/1024 buckets and emitting the exact `KEPT` indices.
//
// @input scores float
// @input block_count_input int32_t always-small
// @output kept_blocks uint32_t
// @template KEPT int
// @compile-with KEPT=512
// @compile-with KEPT=4
// @contract qwen4_exp::sparse_attention_prefill_kernels::sparse_attention_prefill_kernels_tests
// @probe none, the model compares it with the composed steps when it loads (proven_sparse_attention_kernels)

    constexpr uint TG_THREADS = 256u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint query_index = threadgroup_position_in_grid.y;
    const uint block_count = uint(block_count_input[0]);
    const uint row_base = query_index * block_count;
    const uint out_base = query_index * uint(KEPT);

    threadgroup metal::atomic_uint hist[2048];
    threadgroup uint group_sums[TG_THREADS];
    threadgroup uint shared_pivot;
    threadgroup uint shared_greater_count;

    uint prefix_mask = 0u;
    uint prefix_val = 0u;
    uint remaining = uint(KEPT);

    const uint shifts[3] = {21u, 10u, 0u};
    const uint bucket_counts[3] = {2048u, 2048u, 1024u};

    for (uint pass = 0u; pass < 3u; ++pass) {
        const uint shift = shifts[pass];
        const uint buckets = bucket_counts[pass];
        const uint bucket_mask = buckets - 1u;
        const uint buckets_per_thread = buckets / TG_THREADS;

        for (uint b = tid; b < buckets; b += TG_THREADS) {
            metal::atomic_store_explicit(&hist[b], 0u, metal::memory_order_relaxed);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint i = tid; i < block_count; i += TG_THREADS) {
            const uint bits = as_type<uint>(scores[row_base + i]);
            const uint key = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
            if ((key & prefix_mask) == prefix_val) {
                const uint bucket = (key >> shift) & bucket_mask;
                metal::atomic_fetch_add_explicit(&hist[bucket], 1u, metal::memory_order_relaxed);
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        uint local_sum = 0u;
        const uint g_start = tid * buckets_per_thread;
        for (uint offset = 0u; offset < buckets_per_thread; ++offset) {
            local_sum += metal::atomic_load_explicit(&hist[g_start + offset], metal::memory_order_relaxed);
        }
        group_sums[tid] = local_sum;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint running = 0u;
            uint win_group = 0u;
            for (int g = int(TG_THREADS) - 1; g >= 0; --g) {
                const uint gs = group_sums[uint(g)];
                if (running + gs >= remaining) {
                    win_group = uint(g);
                    break;
                }
                running += gs;
            }
            uint pivot = 0u;
            const uint b_hi = (win_group + 1u) * buckets_per_thread;
            const uint b_lo = win_group * buckets_per_thread;
            for (int b = int(b_hi) - 1; b >= int(b_lo); --b) {
                const uint bc = metal::atomic_load_explicit(&hist[uint(b)], metal::memory_order_relaxed);
                if (running + bc >= remaining) {
                    pivot = uint(b);
                    break;
                }
                running += bc;
            }
            shared_pivot = pivot;
            shared_greater_count = running;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        prefix_val |= (shared_pivot << shift);
        prefix_mask |= (bucket_mask << shift);
        remaining -= shared_greater_count;
    }

    const uint threshold_key = prefix_val;
    const uint gt_total = uint(KEPT) - remaining;
    threadgroup metal::atomic_uint emit_gt;
    threadgroup metal::atomic_uint emit_eq;
    if (tid == 0u) {
        metal::atomic_store_explicit(&emit_gt, 0u, metal::memory_order_relaxed);
        metal::atomic_store_explicit(&emit_eq, 0u, metal::memory_order_relaxed);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    for (uint i = tid; i < block_count; i += TG_THREADS) {
        const uint bits = as_type<uint>(scores[row_base + i]);
        const uint key = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
        if (key > threshold_key) {
            const uint slot = metal::atomic_fetch_add_explicit(&emit_gt, 1u, metal::memory_order_relaxed);
            if (slot < gt_total) {
                kept_blocks[out_base + slot] = i;
            }
        } else if (key == threshold_key) {
            const uint eq_slot = metal::atomic_fetch_add_explicit(&emit_eq, 1u, metal::memory_order_relaxed);
            if (eq_slot < remaining) {
                kept_blocks[out_base + gt_total + eq_slot] = i;
            }
        }
    }
