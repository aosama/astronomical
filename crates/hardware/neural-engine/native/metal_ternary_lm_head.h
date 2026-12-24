// Objective-C Metal bridge for the optional hybrid 2-bit ternary tied LM head
// (issue #3481). Uses only public Metal.framework APIs.

#ifndef ASTRONOMICAL_METAL_TERNARY_LM_HEAD_H
#define ASTRONOMICAL_METAL_TERNARY_LM_HEAD_H

#include <stdint.h>

void *astronomical_metal_lm_head_create(const char *shader_source, uint32_t row_count,
                                        uint32_t hidden_channels, uint32_t block_input_columns,
                                        const uint32_t *packed_codes, uint64_t packed_word_count,
                                        const uint16_t *fp16_scales, const uint16_t *fp16_biases,
                                        uint64_t block_count, char *error_message,
                                        uint32_t error_capacity);

int32_t astronomical_metal_lm_head_run(void *handle, const float *rotated_hidden_pairs_f32,
                                       uint32_t hidden_channels, const float *quad_x_sums_f32,
                                       uint32_t quad_count, char *error_message,
                                       uint32_t error_capacity);

const uint16_t *astronomical_metal_lm_head_logits_fp16(const void *handle);

void astronomical_metal_lm_head_release(void *handle);

#endif
