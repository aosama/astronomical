// The Core ML bridge for targets without Core ML.
//
// Core ML, the Neural Engine and the system's wired-memory counter exist only
// on macOS. On every other target the crate links these definitions instead of
// core_ml_common.m, core_ml_graph_bridge.m and system_wired_memory.c, so its
// Rust API and every caller stay the same: the device report finds no Neural
// Engine, loading or compiling a program fails with a message saying why, and
// the wired-memory reading is zero, the value the Rust side already treats as
// "unavailable". No program can ever be loaded, so the per-program entry points
// are never reached; they return failure for completeness.

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static const char kCoreMlUnavailableMessage[] =
    "Core ML and the Neural Engine are available only on macOS";

typedef struct {
  int32_t neural_engine_count;
  int32_t neural_engine_core_count;
  int32_t gpu_count;
  int32_t cpu_count;
} AstronomicalComputeDeviceReport;

static void write_unavailable_message(char *error_message, uint32_t error_capacity) {
  if (error_message != NULL && error_capacity > 0) {
    snprintf(error_message, error_capacity, "%s", kCoreMlUnavailableMessage);
  }
}

int32_t astronomical_core_ml_report_compute_devices(AstronomicalComputeDeviceReport *report) {
  if (report != NULL) {
    memset(report, 0, sizeof(*report));
  }
  return -1;
}

int32_t astronomical_core_ml_compile_model_to(const char *package_path,
                                              const char *destination_path, char *error_message,
                                              uint32_t error_capacity) {
  (void)package_path;
  (void)destination_path;
  write_unavailable_message(error_message, error_capacity);
  return -1;
}

void *astronomical_core_ml_graph_load_function(
    const char *model_path, const char *function_name, int32_t compute_units_code,
    const char *const *feature_names, const int32_t *feature_channels,
    const int32_t *feature_widths, int32_t input_count, int32_t output_count,
    const char *const *int32_input_names, const int32_t *int32_input_lengths,
    int32_t int32_input_count, const char *const *state_names, const int32_t *state_channels,
    const int32_t *state_widths, int32_t state_count, char *error_message,
    uint32_t error_capacity) {
  (void)model_path;
  (void)function_name;
  (void)compute_units_code;
  (void)feature_names;
  (void)feature_channels;
  (void)feature_widths;
  (void)input_count;
  (void)output_count;
  (void)int32_input_names;
  (void)int32_input_lengths;
  (void)int32_input_count;
  (void)state_names;
  (void)state_channels;
  (void)state_widths;
  (void)state_count;
  write_unavailable_message(error_message, error_capacity);
  return NULL;
}

void *astronomical_core_ml_graph_load(const char *model_path, int32_t compute_units_code,
                                      const char *const *feature_names,
                                      const int32_t *feature_channels,
                                      const int32_t *feature_widths, int32_t input_count,
                                      int32_t output_count, char *error_message,
                                      uint32_t error_capacity) {
  (void)model_path;
  (void)compute_units_code;
  (void)feature_names;
  (void)feature_channels;
  (void)feature_widths;
  (void)input_count;
  (void)output_count;
  write_unavailable_message(error_message, error_capacity);
  return NULL;
}

int32_t astronomical_core_ml_graph_write_int32_input(void *program, int32_t int32_input_index,
                                                     const int32_t *int32_values,
                                                     uint64_t element_count) {
  (void)program;
  (void)int32_input_index;
  (void)int32_values;
  (void)element_count;
  return -1;
}

int32_t astronomical_core_ml_graph_alias_input_to_output(void *consumer,
                                                         int32_t consumer_input_index,
                                                         const void *producer,
                                                         int32_t producer_output_index) {
  (void)consumer;
  (void)consumer_input_index;
  (void)producer;
  (void)producer_output_index;
  return -1;
}

void *astronomical_core_ml_state_create(const void *program, char *error_message,
                                        uint32_t error_capacity) {
  (void)program;
  write_unavailable_message(error_message, error_capacity);
  return NULL;
}

int32_t astronomical_core_ml_state_zero(void *state, const char *const *state_names,
                                        int32_t state_count) {
  (void)state;
  (void)state_names;
  (void)state_count;
  return -1;
}

int32_t astronomical_core_ml_state_read_fp16(const void *state, const char *state_name,
                                             uint16_t *fp16_values, int32_t channel_count,
                                             int32_t width) {
  (void)state;
  (void)state_name;
  (void)fp16_values;
  (void)channel_count;
  (void)width;
  return -1;
}

int32_t astronomical_core_ml_state_write_fp16(void *state, const char *state_name,
                                              const uint16_t *fp16_values, int32_t channel_count,
                                              int32_t width) {
  (void)state;
  (void)state_name;
  (void)fp16_values;
  (void)channel_count;
  (void)width;
  return -1;
}

int32_t astronomical_core_ml_state_commit_deltanet_recurrent_fp16(
    void *state, const char *state_name, int32_t head_count, int32_t value_dim, int32_t key_dim,
    int32_t accepted_count, const float *state_decays, const float *decayed_keys,
    const float *corrected_values) {
  (void)state;
  (void)state_name;
  (void)head_count;
  (void)value_dim;
  (void)key_dim;
  (void)accepted_count;
  (void)state_decays;
  (void)decayed_keys;
  (void)corrected_values;
  return -1;
}

int32_t astronomical_core_ml_state_read_fp16_rows(const void *state, const char *state_name,
                                                  int32_t row_offset, int32_t row_count,
                                                  uint16_t *fp16_values, int32_t expected_width) {
  (void)state;
  (void)state_name;
  (void)row_offset;
  (void)row_count;
  (void)fp16_values;
  (void)expected_width;
  return -1;
}

int32_t astronomical_core_ml_state_write_fp16_rows(void *state, const char *state_name,
                                                   int32_t row_offset, int32_t row_count,
                                                   const uint16_t *fp16_values,
                                                   int32_t expected_width) {
  (void)state;
  (void)state_name;
  (void)row_offset;
  (void)row_count;
  (void)fp16_values;
  (void)expected_width;
  return -1;
}

int32_t astronomical_core_ml_state_copy_rows(const void *source_state, const char *source_name,
                                             int32_t source_row_offset, void *destination_state,
                                             const char *destination_name,
                                             int32_t destination_row_offset, int32_t row_count) {
  (void)source_state;
  (void)source_name;
  (void)source_row_offset;
  (void)destination_state;
  (void)destination_name;
  (void)destination_row_offset;
  (void)row_count;
  return -1;
}

void astronomical_core_ml_state_release(void *state) { (void)state; }

int32_t astronomical_core_ml_graph_predict_with_state(void *program, void *state,
                                                      uint64_t *elapsed_nanoseconds,
                                                      char *error_message,
                                                      uint32_t error_capacity) {
  (void)program;
  (void)state;
  (void)elapsed_nanoseconds;
  write_unavailable_message(error_message, error_capacity);
  return -1;
}

int32_t astronomical_core_ml_graph_write_input(void *program, int32_t input_index,
                                               const uint16_t *fp16_values,
                                               uint64_t element_count) {
  (void)program;
  (void)input_index;
  (void)fp16_values;
  (void)element_count;
  return -1;
}

int32_t astronomical_core_ml_graph_write_input_rows(void *program, int32_t input_index,
                                                    int32_t row_offset, int32_t row_count,
                                                    const uint16_t *fp16_values,
                                                    uint64_t element_count) {
  (void)program;
  (void)input_index;
  (void)row_offset;
  (void)row_count;
  (void)fp16_values;
  (void)element_count;
  return -1;
}

int32_t astronomical_core_ml_graph_read_output(const void *program, int32_t output_index,
                                               uint16_t *fp16_values, uint64_t element_count) {
  (void)program;
  (void)output_index;
  (void)fp16_values;
  (void)element_count;
  return -1;
}

int32_t astronomical_core_ml_graph_lock_output(const void *program, int32_t output_index,
                                               const void **base_address,
                                               uint64_t *bytes_per_row) {
  (void)program;
  (void)output_index;
  (void)base_address;
  (void)bytes_per_row;
  return -1;
}

void astronomical_core_ml_graph_unlock_output(const void *program, int32_t output_index) {
  (void)program;
  (void)output_index;
}

int32_t astronomical_core_ml_graph_predict(void *program, uint64_t *elapsed_nanoseconds,
                                           char *error_message, uint32_t error_capacity) {
  (void)program;
  (void)elapsed_nanoseconds;
  write_unavailable_message(error_message, error_capacity);
  return -1;
}

int32_t astronomical_core_ml_graph_begin_predict(void *program) {
  (void)program;
  return -1;
}

int32_t astronomical_core_ml_graph_finish_predict(void *program, uint64_t timeout_nanoseconds,
                                                  uint64_t *elapsed_nanoseconds) {
  (void)program;
  (void)timeout_nanoseconds;
  (void)elapsed_nanoseconds;
  return -1;
}

void astronomical_core_ml_graph_copy_asynchronous_error(const void *program, char *error_buffer,
                                                        uint32_t error_capacity) {
  (void)program;
  write_unavailable_message(error_buffer, error_capacity);
}

int32_t astronomical_core_ml_graph_compiled_model_path(const void *program, char *path_buffer,
                                                       uint32_t path_capacity) {
  (void)program;
  if (path_buffer != NULL && path_capacity > 0) {
    path_buffer[0] = '\0';
  }
  return -1;
}

void astronomical_core_ml_graph_discard_compiled_model(void *program) { (void)program; }

int32_t astronomical_core_ml_graph_placement_report(void *program, char *report,
                                                    uint32_t report_capacity,
                                                    uint64_t *needed_capacity) {
  (void)program;
  (void)needed_capacity;
  write_unavailable_message(report, report_capacity);
  return -1;
}

void *astronomical_core_ml_tiled_surfaces_create(const char *input_name, int32_t input_channels,
                                                 const char *output_name, int32_t output_channels,
                                                 int32_t width) {
  (void)input_name;
  (void)input_channels;
  (void)output_name;
  (void)output_channels;
  (void)width;
  return NULL;
}

void astronomical_core_ml_tiled_surfaces_release(void *surfaces_handle) { (void)surfaces_handle; }

void astronomical_core_ml_graph_release_default_surfaces(void *program_handle) {
  (void)program_handle;
}

int32_t astronomical_core_ml_graph_run_tiled_fp16(
    void *program_handle, void *surfaces_handle, const uint16_t *input_tiles,
    uint16_t *output_tiles, uint64_t tile_count, uint64_t *write_nanoseconds,
    uint64_t *predict_nanoseconds, uint64_t *read_nanoseconds, char *error_message,
    uint32_t error_capacity) {
  (void)program_handle;
  (void)surfaces_handle;
  (void)input_tiles;
  (void)output_tiles;
  (void)tile_count;
  (void)write_nanoseconds;
  (void)predict_nanoseconds;
  (void)read_nanoseconds;
  write_unavailable_message(error_message, error_capacity);
  return -1;
}

double astronomical_core_ml_graph_compile_seconds(const void *program) {
  (void)program;
  return 0.0;
}

double astronomical_core_ml_graph_model_load_seconds(const void *program) {
  (void)program;
  return 0.0;
}

void astronomical_core_ml_graph_release(void *program) { (void)program; }

uint64_t astronomical_system_wired_bytes(void) { return 0; }

void *astronomical_metal_lm_head_create(const char *shader_source, uint32_t row_count,
                                        uint32_t hidden_channels, uint32_t block_input_columns,
                                        const uint32_t *packed_codes, uint64_t packed_word_count,
                                        const uint16_t *fp16_scales, const uint16_t *fp16_biases,
                                        uint64_t block_count, char *error_message,
                                        uint32_t error_capacity) {
  (void)shader_source;
  (void)row_count;
  (void)hidden_channels;
  (void)block_input_columns;
  (void)packed_codes;
  (void)packed_word_count;
  (void)fp16_scales;
  (void)fp16_biases;
  (void)block_count;
  write_unavailable_message(error_message, error_capacity);
  return NULL;
}

int32_t astronomical_metal_lm_head_run(void *handle, const float *rotated_hidden_pairs_f32,
                                       uint32_t hidden_channels, const float *quad_x_sums_f32,
                                       uint32_t quad_count, char *error_message,
                                       uint32_t error_capacity) {
  (void)handle;
  (void)rotated_hidden_pairs_f32;
  (void)hidden_channels;
  (void)quad_x_sums_f32;
  (void)quad_count;
  write_unavailable_message(error_message, error_capacity);
  return -1;
}

const uint16_t *astronomical_metal_lm_head_logits_fp16(const void *handle) {
  (void)handle;
  return NULL;
}

void astronomical_metal_lm_head_release(void *handle) { (void)handle; }
