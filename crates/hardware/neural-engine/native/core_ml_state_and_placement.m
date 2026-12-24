// Core ML persistent MLState lifecycle, stateful prediction, and MLComputePlan
// placement reporting for `AstronomicalGraphProgram`.

#import "core_ml_graph_internal.h"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#import <stdlib.h>
#import <string.h>

void *astronomical_core_ml_state_create(const void *program_handle, char *error_message,
                                        uint32_t error_capacity) {
  if (program_handle == NULL) {
    astronomical_copy_error(error_message, error_capacity, @"program handle is null");
    return NULL;
  }
  @autoreleasepool {
    if (@available(macOS 15.0, *)) {
      AstronomicalGraphProgram *program = (__bridge AstronomicalGraphProgram *)program_handle;
      MLState *state = [program.model newState];
      if (state == nil) {
        astronomical_copy_error(error_message, error_capacity,
                                @"failed to allocate Core ML model state");
        return NULL;
      }
      return (__bridge_retained void *)state;
    }
    astronomical_copy_error(error_message, error_capacity, @"Core ML state requires macOS 15");
    return NULL;
  }
}

int32_t astronomical_core_ml_state_zero(void *state_handle, const char *const *state_names,
                                        int32_t state_count) {
  if (state_handle == NULL || (state_count > 0 && state_names == NULL) || state_count < 0) {
    return -1;
  }
  @autoreleasepool {
    if (@available(macOS 15.0, *)) {
      MLState *state = (__bridge MLState *)state_handle;
      for (int32_t state_index = 0; state_index < state_count; state_index++) {
        if (state_names[state_index] == NULL) {
          return -1;
        }
        NSString *name = [NSString stringWithUTF8String:state_names[state_index]];
        if (name == nil) {
          return -1;
        }
        [state getMultiArrayForStateNamed:name
                                  handler:^(MLMultiArray *buffer) {
                                    [buffer getMutableBytesWithHandler:^(
                                                void *mutable_bytes, NSInteger size,
                                                NSArray<NSNumber *> *strides) {
                                      (void)strides;
                                      if (mutable_bytes != NULL && size > 0) {
                                        memset(mutable_bytes, 0, (size_t)size);
                                      }
                                    }];
                                  }];
      }
      return 0;
    }
    return -1;
  }
}

int32_t astronomical_core_ml_state_read_fp16(const void *state_handle, const char *state_name,
                                             uint16_t *fp16_values, int32_t channel_count,
                                             int32_t width) {
  if (state_handle == NULL || state_name == NULL || fp16_values == NULL || channel_count <= 0
      || width <= 0) {
    return -1;
  }
  @autoreleasepool {
    if (@available(macOS 15.0, *)) {
      MLState *state = (__bridge MLState *)state_handle;
      NSString *name = [NSString stringWithUTF8String:state_name];
      if (name == nil) {
        return -1;
      }
      __block int32_t status = 0;
      [state getMultiArrayForStateNamed:name
                                handler:^(MLMultiArray *buffer) {
                                  if (buffer.shape.count != 4 || buffer.shape[0].intValue != 1
                                      || buffer.shape[1].intValue != channel_count
                                      || buffer.shape[2].intValue != 1
                                      || buffer.shape[3].intValue != width
                                      || buffer.dataType != MLMultiArrayDataTypeFloat16) {
                                    status = -1;
                                    return;
                                  }
                                  NSInteger channel_stride = buffer.strides[1].integerValue;
                                  NSInteger column_stride = buffer.strides[3].integerValue;
                                  [buffer getBytesWithHandler:^(const void *bytes, NSInteger size) {
                                    (void)size;
                                    const uint16_t *source = (const uint16_t *)bytes;
                                    for (int32_t row = 0; row < channel_count; row++) {
                                      const uint16_t *source_row =
                                          source + (size_t)row * (size_t)channel_stride;
                                      uint16_t *dest_row = fp16_values + (size_t)row * (size_t)width;
                                      if (column_stride == 1) {
                                        memcpy(dest_row, source_row,
                                               (size_t)width * sizeof(uint16_t));
                                      } else {
                                        for (int32_t col = 0; col < width; col++) {
                                          dest_row[col] =
                                              source_row[(size_t)col * (size_t)column_stride];
                                        }
                                      }
                                    }
                                  }];
                                }];
      return status;
    }
    return -1;
  }
}

int32_t astronomical_core_ml_state_write_fp16(void *state_handle, const char *state_name,
                                              const uint16_t *fp16_values, int32_t channel_count,
                                              int32_t width) {
  if (state_handle == NULL || state_name == NULL || fp16_values == NULL || channel_count <= 0
      || width <= 0) {
    return -1;
  }
  @autoreleasepool {
    if (@available(macOS 15.0, *)) {
      MLState *state = (__bridge MLState *)state_handle;
      NSString *name = [NSString stringWithUTF8String:state_name];
      if (name == nil) {
        return -1;
      }
      __block int32_t status = 0;
      [state getMultiArrayForStateNamed:name
                                handler:^(MLMultiArray *buffer) {
                                  if (buffer.shape.count != 4 || buffer.shape[0].intValue != 1
                                      || buffer.shape[1].intValue != channel_count
                                      || buffer.shape[2].intValue != 1
                                      || buffer.shape[3].intValue != width
                                      || buffer.dataType != MLMultiArrayDataTypeFloat16) {
                                    status = -1;
                                    return;
                                  }
                                  [buffer getMutableBytesWithHandler:^(
                                              void *mutable_bytes, NSInteger size,
                                              NSArray<NSNumber *> *strides) {
                                    (void)size;
                                    NSInteger channel_stride = strides[1].integerValue;
                                    NSInteger column_stride = strides[3].integerValue;
                                    uint16_t *destination = (uint16_t *)mutable_bytes;
                                    for (int32_t row = 0; row < channel_count; row++) {
                                      uint16_t *dest_row =
                                          destination + (size_t)row * (size_t)channel_stride;
                                      const uint16_t *source_row =
                                          fp16_values + (size_t)row * (size_t)width;
                                      if (column_stride == 1) {
                                        memcpy(dest_row, source_row,
                                               (size_t)width * sizeof(uint16_t));
                                      } else {
                                        for (int32_t col = 0; col < width; col++) {
                                          dest_row[(size_t)col * (size_t)column_stride] =
                                              source_row[col];
                                        }
                                      }
                                    }
                                  }];
                                }];
      return status;
    }
    return -1;
  }
}

// Applies the exact f32 algebraic WY DeltaNet state transition directly in place
// on an fp16 `rec_state_<L>` MLState buffer (`[1, head_count * value_dim, 1, key_dim]`):
//   S_a[h, dv, dk] = state_decays[h] * S_0[h, dv, dk]
//                  + sum_{s < a} corrected_values[h, dv, s] * decayed_keys[h, s, dk]
// Using ARM64 NEON fp16 <-> f32 conversion and FMA in place avoids copying the
// recurrent state twice and eliminates scalar software half conversion (~25x faster).
static void commit_deltanet_row_neon(uint16_t *state_row, int32_t key_dim, int32_t accepted_count,
                                     float decay, const float *k_head, const float *v_row) {
#if defined(__aarch64__)
  int32_t dk = 0;
  for (; dk + 8 <= key_dim; dk += 8) {
    float16x8_t half_vec = vld1q_f16((const __fp16 *)(state_row + dk));
    float32x4_t acc_lo = vmulq_n_f32(vcvt_f32_f16(vget_low_f16(half_vec)), decay);
    float32x4_t acc_hi = vmulq_n_f32(vcvt_f32_f16(vget_high_f16(half_vec)), decay);
    for (int32_t step = 0; step < accepted_count; step++) {
      float v_scalar = v_row[step];
      const float *k_step = k_head + (size_t)step * (size_t)key_dim + (size_t)dk;
      acc_lo = vfmaq_n_f32(acc_lo, vld1q_f32(k_step), v_scalar);
      acc_hi = vfmaq_n_f32(acc_hi, vld1q_f32(k_step + 4), v_scalar);
    }
    float16x8_t out_half = vcombine_f16(vcvt_f16_f32(acc_lo), vcvt_f16_f32(acc_hi));
    vst1q_f16((__fp16 *)(state_row + dk), out_half);
  }
  for (; dk < key_dim; dk++) {
    float acc = decay * (float)(*((const __fp16 *)(state_row + dk)));
    for (int32_t step = 0; step < accepted_count; step++) {
      acc += v_row[step] * k_head[(size_t)step * (size_t)key_dim + (size_t)dk];
    }
    *((__fp16 *)(state_row + dk)) = (__fp16)acc;
  }
#else
  for (int32_t dk = 0; dk < key_dim; dk++) {
    float acc = decay * (float)(*((const __fp16 *)(state_row + dk)));
    for (int32_t step = 0; step < accepted_count; step++) {
      acc += v_row[step] * k_head[(size_t)step * (size_t)key_dim + (size_t)dk];
    }
    *((__fp16 *)(state_row + dk)) = (__fp16)acc;
  }
#endif
}

int32_t astronomical_core_ml_state_commit_deltanet_recurrent_fp16(
    void *state_handle, const char *state_name, int32_t head_count, int32_t value_dim,
    int32_t key_dim, int32_t accepted_count, const float *state_decays, const float *decayed_keys,
    const float *corrected_values) {
  if (state_handle == NULL || state_name == NULL || state_decays == NULL || decayed_keys == NULL
      || corrected_values == NULL || head_count <= 0 || value_dim <= 0 || key_dim <= 0
      || accepted_count <= 0) {
    return -1;
  }
  @autoreleasepool {
    if (@available(macOS 15.0, *)) {
      MLState *state = (__bridge MLState *)state_handle;
      NSString *name = [NSString stringWithUTF8String:state_name];
      if (name == nil) {
        return -1;
      }
      int32_t expected_rows = head_count * value_dim;
      __block int32_t status = 0;
      [state
          getMultiArrayForStateNamed:name
                             handler:^(MLMultiArray *buffer) {
                               if (buffer.shape.count != 4 || buffer.shape[0].intValue != 1
                                   || buffer.shape[1].intValue != expected_rows
                                   || buffer.shape[2].intValue != 1
                                   || buffer.shape[3].intValue != key_dim
                                   || buffer.dataType != MLMultiArrayDataTypeFloat16) {
                                 status = -1;
                                 return;
                               }
                               [buffer
                                   getMutableBytesWithHandler:^(void *mutable_bytes, NSInteger size,
                                                                NSArray<NSNumber *> *strides) {
                                     (void)size;
                                     if (mutable_bytes == NULL) {
                                       status = -1;
                                       return;
                                     }
                                     NSInteger row_stride = strides[1].integerValue;
                                     NSInteger col_stride = strides[3].integerValue;
                                     if (col_stride != 1) {
                                       status = -1;
                                       return;
                                     }
                                     uint16_t *base = (uint16_t *)mutable_bytes;
                                     for (int32_t h = 0; h < head_count; h++) {
                                       float decay = state_decays[h];
                                       const float *k_head =
                                           decayed_keys
                                           + (size_t)h * (size_t)accepted_count * (size_t)key_dim;
                                       const float *v_head =
                                           corrected_values
                                           + (size_t)h * (size_t)value_dim * (size_t)accepted_count;
                                       for (int32_t dv = 0; dv < value_dim; dv++) {
                                         uint16_t *state_row =
                                             base
                                             + (size_t)(h * value_dim + dv) * (size_t)row_stride;
                                         const float *v_row =
                                             v_head + (size_t)dv * (size_t)accepted_count;
                                         commit_deltanet_row_neon(state_row, key_dim,
                                                                  accepted_count, decay, k_head,
                                                                  v_row);
                                       }
                                     }
                                   }];
                             }];
      return status;
    }
    return -1;
  }
}

// Copies `row_count` fp16 rows starting at `source_row_offset` from `src_array`
// into caller-allocated `destination_fp16` (`row_count * width` elements).
static int32_t read_fp16_state_rows_into(MLMultiArray *src_array, int32_t source_row_offset,
                                         int32_t row_count, int32_t expected_width,
                                         uint16_t *destination_fp16) {
  if (src_array.shape.count != 4 || src_array.shape[0].intValue != 1
      || src_array.shape[2].intValue != 1
      || src_array.dataType != MLMultiArrayDataTypeFloat16) {
    return -1;
  }
  int32_t total_rows = src_array.shape[1].intValue;
  int32_t width = src_array.shape[3].intValue;
  if (width != expected_width || source_row_offset < 0 || row_count <= 0
      || row_count > total_rows || source_row_offset > total_rows - row_count) {
    return -1;
  }
  NSInteger row_stride = src_array.strides[1].integerValue;
  NSInteger column_stride = src_array.strides[3].integerValue;
  __block int32_t status = 0;
  [src_array getBytesWithHandler:^(const void *bytes, NSInteger size) {
    (void)size;
    if (bytes == NULL) {
      status = -1;
      return;
    }
    const uint16_t *source = (const uint16_t *)bytes;
    if (column_stride == 1 && row_stride == width) {
      const uint16_t *start = source + (size_t)source_row_offset * (size_t)row_stride;
      memcpy(destination_fp16, start, (size_t)row_count * (size_t)width * sizeof(uint16_t));
      return;
    }
    for (int32_t row = 0; row < row_count; row++) {
      const uint16_t *source_row =
          source + (size_t)(source_row_offset + row) * (size_t)row_stride;
      uint16_t *dest_row = destination_fp16 + (size_t)row * (size_t)width;
      if (column_stride == 1) {
        memcpy(dest_row, source_row, (size_t)width * sizeof(uint16_t));
      } else {
        for (int32_t col = 0; col < width; col++) {
          dest_row[col] = source_row[(size_t)col * (size_t)column_stride];
        }
      }
    }
  }];
  return status;
}

// Copies `row_count` fp16 rows from `src_array` starting at `source_row_offset`
// into a packed staging buffer of `row_count * width` uint16_t elements.
static int32_t stage_fp16_state_rows(MLMultiArray *src_array, int32_t source_row_offset,
                                     int32_t row_count, uint16_t **staged_out,
                                     int32_t *width_out) {
  if (src_array.shape.count != 4 || row_count <= 0) {
    return -1;
  }
  int32_t width = src_array.shape[3].intValue;
  if (width <= 0) {
    return -1;
  }
  size_t total_elements = (size_t)row_count * (size_t)width;
  uint16_t *staging = (uint16_t *)malloc(total_elements * sizeof(uint16_t));
  if (staging == NULL) {
    return -1;
  }
  if (read_fp16_state_rows_into(src_array, source_row_offset, row_count, width, staging) != 0) {
    free(staging);
    return -1;
  }
  *staged_out = staging;
  *width_out = width;
  return 0;
}

// Writes `row_count * expected_width` packed fp16 values from `staged` into
// `dst_array` starting at `destination_row_offset`.
static int32_t write_staged_fp16_state_rows(MLMultiArray *dst_array, int32_t destination_row_offset,
                                            int32_t row_count, int32_t expected_width,
                                            const uint16_t *staged) {
  if (dst_array.shape.count != 4 || dst_array.shape[0].intValue != 1
      || dst_array.shape[2].intValue != 1
      || dst_array.dataType != MLMultiArrayDataTypeFloat16) {
    return -1;
  }
  int32_t total_rows = dst_array.shape[1].intValue;
  int32_t width = dst_array.shape[3].intValue;
  if (width != expected_width || destination_row_offset < 0 || row_count <= 0
      || row_count > total_rows || destination_row_offset > total_rows - row_count) {
    return -1;
  }
  __block int32_t status = 0;
  [dst_array getMutableBytesWithHandler:^(void *mutable_bytes, NSInteger dst_size,
                                          NSArray<NSNumber *> *dst_strides) {
    (void)dst_size;
    if (mutable_bytes == NULL) {
      status = -1;
      return;
    }
    NSInteger row_stride = dst_strides[1].integerValue;
    NSInteger column_stride = dst_strides[3].integerValue;
    uint16_t *destination = (uint16_t *)mutable_bytes;
    if (column_stride == 1 && row_stride == width) {
      uint16_t *start = destination + (size_t)destination_row_offset * (size_t)row_stride;
      memcpy(start, staged, (size_t)row_count * (size_t)width * sizeof(uint16_t));
      return;
    }
    for (int32_t row = 0; row < row_count; row++) {
      uint16_t *dest_row =
          destination + (size_t)(destination_row_offset + row) * (size_t)row_stride;
      const uint16_t *source_row = staged + (size_t)row * (size_t)width;
      if (column_stride == 1) {
        memcpy(dest_row, source_row, (size_t)width * sizeof(uint16_t));
      } else {
        for (int32_t col = 0; col < width; col++) {
          dest_row[(size_t)col * (size_t)column_stride] = source_row[col];
        }
      }
    }
  }];
  return status;
}

// Copies `row_count` fp16 rows from `state_name` starting at `row_offset` directly
// into caller-owned `fp16_values` (`row_count * expected_width` elements), avoiding
// full-buffer reads when capturing a single `astro_ssd_prompt_cache` block or tail.
int32_t astronomical_core_ml_state_read_fp16_rows(const void *state_handle, const char *state_name,
                                                  int32_t row_offset, int32_t row_count,
                                                  uint16_t *fp16_values, int32_t expected_width) {
  if (state_handle == NULL || state_name == NULL || fp16_values == NULL || row_offset < 0
      || row_count <= 0 || expected_width <= 0) {
    return -1;
  }
  @autoreleasepool {
    if (@available(macOS 15.0, *)) {
      MLState *state = (__bridge MLState *)state_handle;
      NSString *name = [NSString stringWithUTF8String:state_name];
      if (name == nil) {
        return -1;
      }
      __block int32_t status = 0;
      [state
          getMultiArrayForStateNamed:name
                             handler:^(MLMultiArray *src_array) {
                               status = read_fp16_state_rows_into(
                                   src_array, row_offset, row_count, expected_width, fp16_values);
                             }];
      return status;
    }
    return -1;
  }
}

// Writes `row_count * expected_width` packed fp16 values from `fp16_values` directly
// into `state_name` starting at `row_offset`, enabling direct restore into active and
// packed-pair archive KV banks without staging a whole 16K-row archive pair.
int32_t astronomical_core_ml_state_write_fp16_rows(void *state_handle, const char *state_name,
                                                   int32_t row_offset, int32_t row_count,
                                                   const uint16_t *fp16_values,
                                                   int32_t expected_width) {
  if (state_handle == NULL || state_name == NULL || fp16_values == NULL || row_offset < 0
      || row_count <= 0 || expected_width <= 0) {
    return -1;
  }
  @autoreleasepool {
    if (@available(macOS 15.0, *)) {
      MLState *state = (__bridge MLState *)state_handle;
      NSString *name = [NSString stringWithUTF8String:state_name];
      if (name == nil) {
        return -1;
      }
      __block int32_t status = 0;
      [state getMultiArrayForStateNamed:name
                                handler:^(MLMultiArray *dst_array) {
                                  status = write_staged_fp16_state_rows(
                                      dst_array, row_offset, row_count, expected_width,
                                      fp16_values);
                                }];
      return status;
    }
    return -1;
  }
}

// Copies `row_count` fp16 rows between two `MLState` buffers (either inside the
// same `MLState` for KV bank rollover into single/packed-pair archive banks or
// across two `MLState`s during dynamic tier promotion) without nesting
// `getMultiArrayForStateNamed:` handlers.
int32_t astronomical_core_ml_state_copy_rows(const void *source_state_handle,
                                             const char *source_name, int32_t source_row_offset,
                                             void *destination_state_handle,
                                             const char *destination_name,
                                             int32_t destination_row_offset, int32_t row_count) {
  if (source_state_handle == NULL || source_name == NULL || destination_state_handle == NULL
      || destination_name == NULL || row_count <= 0) {
    return -1;
  }
  @autoreleasepool {
    if (@available(macOS 15.0, *)) {
      MLState *src_state = (__bridge MLState *)source_state_handle;
      MLState *dst_state = (__bridge MLState *)destination_state_handle;
      NSString *src_key = [NSString stringWithUTF8String:source_name];
      NSString *dst_key = [NSString stringWithUTF8String:destination_name];
      if (src_key == nil || dst_key == nil) {
        return -1;
      }
      __block int32_t status = 0;
      __block uint16_t *staged = NULL;
      __block int32_t width = 0;
      [src_state getMultiArrayForStateNamed:src_key
                                    handler:^(MLMultiArray *src_array) {
                                      status = stage_fp16_state_rows(src_array, source_row_offset,
                                                                     row_count, &staged, &width);
                                    }];
      if (status != 0 || staged == NULL) {
        free(staged);
        return -1;
      }
      [dst_state
          getMultiArrayForStateNamed:dst_key
                             handler:^(MLMultiArray *dst_array) {
                               status = write_staged_fp16_state_rows(
                                   dst_array, destination_row_offset, row_count, width, staged);
                             }];
      free(staged);
      return status;
    }
    return -1;
  }
}

void astronomical_core_ml_state_release(void *state_handle) {
  if (state_handle == NULL) {
    return;
  }
  CFRelease(state_handle);
}

int32_t astronomical_core_ml_graph_predict_with_state(void *program_handle, void *state_handle,
                                                      uint64_t *elapsed_nanoseconds,
                                                      char *error_message,
                                                      uint32_t error_capacity) {
  if (program_handle == NULL || state_handle == NULL || elapsed_nanoseconds == NULL) {
    astronomical_copy_error(error_message, error_capacity,
                            @"invalid stateful prediction arguments");
    return -1;
  }
  AstronomicalGraphProgram *program = (__bridge AstronomicalGraphProgram *)program_handle;
  if (program.predictionInFlight) {
    astronomical_copy_error(error_message, error_capacity, @"a prediction is already in flight");
    return -1;
  }
  @autoreleasepool {
    if (@available(macOS 15.0, *)) {
      MLState *state = (__bridge MLState *)state_handle;
      NSError *error = nil;
      uint64_t started_at = astronomical_monotonic_nanoseconds();
      id<MLFeatureProvider> prediction =
          [program.model predictionFromFeatures:program.inputFeatures
                                     usingState:state
                                        options:program.predictionOptions
                                          error:&error];
      *elapsed_nanoseconds = astronomical_monotonic_nanoseconds() - started_at;
      if (prediction == nil
          || astronomical_verify_output_backings(program, prediction, &error) != 0) {
        astronomical_copy_error(
            error_message, error_capacity,
            astronomical_full_error_description(error, @"Core ML stateful prediction failed"));
        return -1;
      }
      return 0;
    }
    astronomical_copy_error(error_message, error_capacity,
                            @"Core ML stateful prediction requires macOS 15");
    return -1;
  }
}

static const char *astronomical_placement_label(int32_t placement) {
  switch (placement) {
    case ASTRONOMICAL_PLACEMENT_NEURAL_ENGINE:
      return "neural_engine";
    case ASTRONOMICAL_PLACEMENT_GPU:
      return "gpu";
    case ASTRONOMICAL_PLACEMENT_CPU:
      return "cpu";
    default:
      return "unknown";
  }
}

// One line per operation that does work:
// "<preferred device>\t<neural engine supported 0|1>\t<gpu supported 0|1>\t<cpu supported 0|1>\t<cost>\t<operator>\t<output>".
// Whether each compute device can run an operation is reported apart from where
// Core ML put it, because Core ML also keeps work the Neural Engine supports on
// the CPU when it judges the program too small to be worth the trip.
// `const` and `constexpr_*` operations report no usage and are left out, as
// they hold weights rather than run.
// Returns nil when the plan has no matching ML Program function, which must not
// read as a report with nothing off the Neural Engine.
API_AVAILABLE(macos(14.4))
static NSString *astronomical_graph_placement_lines(MLComputePlan *plan, NSString *function_name) {
  NSString *target_function = function_name ?: @"main";
  MLModelStructureProgramFunction *function =
      plan.modelStructure.program.functions[target_function];
  if (function == nil) {
    return nil;
  }
  NSMutableString *report = [NSMutableString string];
  for (MLModelStructureProgramOperation *operation in function.block.operations) {
    MLComputePlanDeviceUsage *usage = [plan computeDeviceUsageForMLProgramOperation:operation];
    if (usage == nil) {
      continue;
    }
    MLComputePlanCost *cost = [plan estimatedCostOfMLProgramOperation:operation];
    NSString *output_name = operation.outputs.firstObject.name ?: @"";
    int neural_engine_supported = 0;
    int gpu_supported = 0;
    int cpu_supported = 0;
    for (id<MLComputeDeviceProtocol> device in usage.supportedComputeDevices) {
      int32_t device_placement = astronomical_placement_of_device(device);
      neural_engine_supported |= device_placement == ASTRONOMICAL_PLACEMENT_NEURAL_ENGINE;
      gpu_supported |= device_placement == ASTRONOMICAL_PLACEMENT_GPU;
      cpu_supported |= device_placement == ASTRONOMICAL_PLACEMENT_CPU;
    }
    [report appendFormat:@"%s\t%d\t%d\t%d\t%.6f\t%@\t%@\n",
                         astronomical_placement_label(
                             astronomical_placement_of_device(usage.preferredComputeDevice)),
                         neural_engine_supported, gpu_supported, cpu_supported,
                         cost == nil ? 0.0 : cost.weight, operation.operatorName, output_name];
  }
  return report;
}

// Writes the placement of every working operation into `report`. Returns 0, -1
// when Core ML gave no plan (the reason is in `report`), or -2 when the report
// does not fit, with the needed size in `needed_capacity`.
int32_t astronomical_core_ml_graph_placement_report(void *program_handle, char *report,
                                                    uint32_t report_capacity,
                                                    uint64_t *needed_capacity) {
  if (program_handle == NULL || report == NULL || report_capacity == 0 || needed_capacity == NULL) {
    return -1;
  }
  @autoreleasepool {
    AstronomicalGraphProgram *program = (__bridge AstronomicalGraphProgram *)program_handle;
    if (@available(macOS 14.4, *)) {
      NSError *error = nil;
      MLComputePlan *plan =
          astronomical_load_compute_plan(program.loadedModelUrl, program.configuration, &error);
      if (plan == nil) {
        astronomical_copy_error(report, report_capacity, error.localizedDescription);
        return -1;
      }
      NSString *placement_lines =
          astronomical_graph_placement_lines(plan, program.functionName);
      if (placement_lines == nil) {
        astronomical_copy_error(report, report_capacity,
                                @"the compute plan has no matching ML Program function");
        return -1;
      }
      const char *report_text = placement_lines.UTF8String;
      *needed_capacity = (uint64_t)strlen(report_text) + 1;
      if (*needed_capacity > report_capacity) {
        return -2;
      }
      memcpy(report, report_text, (size_t)*needed_capacity);
      return 0;
    }
    astronomical_copy_error(report, report_capacity, @"compute plans need macOS 14.4");
    return -1;
  }
}

int32_t astronomical_core_ml_graph_write_input_rows(void *program_handle, int32_t input_index,
                                                    int32_t row_offset, int32_t row_count,
                                                    const uint16_t *fp16_values,
                                                    uint64_t element_count) {
  if (program_handle == NULL || row_offset < 0 || row_count < 0) {
    return -1;
  }
  AstronomicalGraphProgram *program = (__bridge AstronomicalGraphProgram *)program_handle;
  if (program.predictionInFlight || input_index < 0
      || (NSUInteger)input_index >= program.inputs.count) {
    return -1;
  }
  AstronomicalGraphFeature *input = program.inputs[(NSUInteger)input_index];
  if ((int64_t)row_offset + (int64_t)row_count > (int64_t)input.channelCount) {
    return -1;
  }
  uint64_t expected_elements = (uint64_t)row_count * (uint64_t)input.width;
  if (element_count != expected_elements) {
    return -1;
  }
  if (row_count == 0) {
    return 0;
  }
  if (fp16_values == NULL) {
    return -1;
  }
  if (CVPixelBufferLockBaseAddress(input.surface, 0) != kCVReturnSuccess) {
    return -1;
  }
  uint8_t *surface_base = CVPixelBufferGetBaseAddress(input.surface);
  size_t surface_row_bytes = CVPixelBufferGetBytesPerRow(input.surface);
  size_t host_row_bytes = (size_t)input.width * sizeof(uint16_t);
  for (int32_t row_index = 0; row_index < row_count; row_index++) {
    uint8_t *surface_row = surface_base + (size_t)(row_offset + row_index) * surface_row_bytes;
    const uint16_t *host_row = fp16_values + (size_t)row_index * (size_t)input.width;
    memcpy(surface_row, host_row, host_row_bytes);
  }
  CVPixelBufferUnlockBaseAddress(input.surface, 0);
  return 0;
}
