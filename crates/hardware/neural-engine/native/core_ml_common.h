// Helpers both Core ML bridges share: the single-feature projection bridge
// (core_ml_bridge.m) and the many-feature graph bridge (core_ml_graph_bridge.m).
//
// They live in one file so compiling a model, mapping compute units, reading a
// compute plan and moving fp16 rows in and out of an IOSurface are written once;
// each bridge keeps only the bookkeeping of its own program shape.

#ifndef ASTRONOMICAL_CORE_ML_COMMON_H
#define ASTRONOMICAL_CORE_ML_COMMON_H

#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <stdint.h>

enum {
  ASTRONOMICAL_PLACEMENT_UNKNOWN = 0,
  ASTRONOMICAL_PLACEMENT_CPU = 1,
  ASTRONOMICAL_PLACEMENT_GPU = 2,
  ASTRONOMICAL_PLACEMENT_NEURAL_ENGINE = 3,
};

uint64_t astronomical_monotonic_nanoseconds(void);

void astronomical_copy_error(char *error_message, uint32_t capacity, NSString *message);

NSError *astronomical_bridge_error(NSString *description);

NSURL *astronomical_file_url_from_utf8(const char *path, NSError **error_out);

int32_t astronomical_placement_of_device(id<MLComputeDeviceProtocol> device);

MLComputeUnits astronomical_compute_units(int32_t compute_units_code);

NSURL *astronomical_compile_model(NSURL *model_url, NSError **error_out);

API_AVAILABLE(macos(14.4))
MLComputePlan *astronomical_load_compute_plan(NSURL *compiled_url,
                                              MLModelConfiguration *configuration,
                                              NSError **error_out);

CVPixelBufferRef astronomical_create_fp16_surface(int32_t row_count, int32_t column_count);

MLMultiArray *astronomical_channels_by_tokens_array(CVPixelBufferRef pixel_buffer,
                                                    int32_t channel_count, int32_t token_count);

int32_t astronomical_copy_surface_rows(CVPixelBufferRef pixel_buffer, uint16_t *host_values,
                                       int32_t row_count, int32_t column_count,
                                       int32_t copy_into_surface);

#endif
