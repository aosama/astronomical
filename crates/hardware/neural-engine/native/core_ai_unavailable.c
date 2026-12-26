// Fallback C stub for targets or older macOS SDKs where Apple's macOS 27+
// CoreAI.framework is absent at build time.
//
// Exposes the exact same `astronomical_core_ai_*` C ABI as
// `native/core_ai_bridge.swift` so Rust callers compile unchanged everywhere
// and fall back cleanly to Core ML `.mlmodelc` loading.

#include <stdint.h>
#include <stdio.h>

static const char kCoreAiUnavailableMessage[] =
    "Apple CoreAI.framework requires macOS 27.0 or newer";

static void write_core_ai_unavailable(char *error_message, uint32_t error_capacity) {
  if (error_message != NULL && error_capacity > 0) {
    snprintf(error_message, error_capacity, "%s", kCoreAiUnavailableMessage);
  }
}

int32_t astronomical_core_ai_is_available(void) { return 0; }

int32_t astronomical_core_ai_has_neural_engine_compute(void) { return 0; }

int32_t astronomical_core_ai_device_architecture_name(char *buffer, uint32_t capacity) {
  if (buffer != NULL && capacity > 0) {
    buffer[0] = '\0';
  }
  return -1;
}

void *astronomical_core_ai_load_model(const char *model_path, int32_t prefer_neural_engine,
                                      char *error_message, uint32_t error_capacity) {
  (void)model_path;
  (void)prefer_neural_engine;
  write_core_ai_unavailable(error_message, error_capacity);
  return NULL;
}

void *astronomical_core_ai_specialize_model(const char *model_path, const char *app_group_id,
                                            int32_t persistent_policy, int32_t prefer_neural_engine,
                                            uint8_t *bookmark_buffer, uint32_t bookmark_capacity,
                                            uint64_t *bookmark_length_out, char *error_message,
                                            uint32_t error_capacity) {
  (void)model_path;
  (void)app_group_id;
  (void)persistent_policy;
  (void)prefer_neural_engine;
  (void)bookmark_buffer;
  (void)bookmark_capacity;
  if (bookmark_length_out != NULL) {
    *bookmark_length_out = 0;
  }
  write_core_ai_unavailable(error_message, error_capacity);
  return NULL;
}

void *astronomical_core_ai_resolve_bookmark(const uint8_t *bookmark_bytes, uint64_t bookmark_length,
                                            char *error_message, uint32_t error_capacity) {
  (void)bookmark_bytes;
  (void)bookmark_length;
  write_core_ai_unavailable(error_message, error_capacity);
  return NULL;
}

int32_t astronomical_core_ai_delete_cached_bookmark(const uint8_t *bookmark_bytes,
                                                    uint64_t bookmark_length, char *error_message,
                                                    uint32_t error_capacity) {
  (void)bookmark_bytes;
  (void)bookmark_length;
  write_core_ai_unavailable(error_message, error_capacity);
  return -1;
}

int32_t astronomical_core_ai_model_function_names_json(const void *model_handle, char *out_buffer,
                                                       uint32_t out_capacity,
                                                       uint64_t *needed_length_out) {
  (void)model_handle;
  (void)out_buffer;
  (void)out_capacity;
  if (needed_length_out != NULL) {
    *needed_length_out = 0;
  }
  return -1;
}

int32_t astronomical_core_ai_model_function_descriptor_json(const void *model_handle,
                                                            const char *function_name,
                                                            char *out_buffer, uint32_t out_capacity,
                                                            uint64_t *needed_length_out) {
  (void)model_handle;
  (void)function_name;
  (void)out_buffer;
  (void)out_capacity;
  if (needed_length_out != NULL) {
    *needed_length_out = 0;
  }
  return -1;
}

void astronomical_core_ai_model_release(void *model_handle) { (void)model_handle; }

void *astronomical_core_ai_function_load(const void *model_handle, const char *function_name,
                                         char *error_message, uint32_t error_capacity) {
  (void)model_handle;
  (void)function_name;
  write_core_ai_unavailable(error_message, error_capacity);
  return NULL;
}

int32_t astronomical_core_ai_function_reset_states(void *function_handle) {
  (void)function_handle;
  return -1;
}

int32_t astronomical_core_ai_function_run_fp16(
    void *function_handle, const char *const *input_names, const int64_t *input_shapes_flat,
    const uint32_t *input_ranks, const uint16_t *const *input_buffers,
    const uint64_t *input_element_counts, uint32_t input_count, const char *const *output_names,
    uint16_t *const *output_buffers, const uint64_t *output_element_counts, uint32_t output_count,
    uint64_t *elapsed_nanoseconds_out, char *error_message, uint32_t error_capacity) {
  (void)function_handle;
  (void)input_names;
  (void)input_shapes_flat;
  (void)input_ranks;
  (void)input_buffers;
  (void)input_element_counts;
  (void)input_count;
  (void)output_names;
  (void)output_buffers;
  (void)output_element_counts;
  (void)output_count;
  if (elapsed_nanoseconds_out != NULL) {
    *elapsed_nanoseconds_out = 0;
  }
  write_core_ai_unavailable(error_message, error_capacity);
  return -1;
}

void astronomical_core_ai_function_release(void *function_handle) { (void)function_handle; }
