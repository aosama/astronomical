// Core ML bridge for the Neural Engine research crate (issue #161).
//
// Only public Core ML API is used. The projection's input and output live in
// IOSurface-backed fp16 pixel buffers because that is the layout the Neural
// Engine reads and writes directly; plain heap multi-arrays would add a
// conversion and copy inside every prediction and blur the timing.
//
// Compiling, compute plans and surface copies are shared with the graph bridge
// in core_ml_common.m.

#import "core_ml_common.h"

#import <stdint.h>
#import <stdlib.h>
#import <string.h>
#import <time.h>

typedef struct {
  int32_t neural_engine_count;
  int32_t neural_engine_core_count;
  int32_t gpu_count;
  int32_t cpu_count;
} AstronomicalComputeDeviceReport;

typedef struct {
  int32_t preferred_placement;
  int32_t neural_engine_supported;
  int32_t gpu_supported;
  int32_t cpu_supported;
  int32_t operations_off_neural_engine;
} AstronomicalLayerPlacement;

enum { ASTRONOMICAL_ASYNCHRONOUS_ERROR_CAPACITY = 256 };

typedef struct AstronomicalCoreMlProgram {
  MLModel *model;
  NSURL *compiled_model_url;
  double model_load_seconds;
  double placement_seconds;
  MLMultiArray *input_array;
  MLMultiArray *output_array;
  CVPixelBufferRef input_pixel_buffer;
  CVPixelBufferRef output_pixel_buffer;
  MLPredictionOptions *prediction_options;
  id<MLFeatureProvider> input_features;
  AstronomicalLayerPlacement placement;
  int32_t input_channels;
  int32_t output_channels;
  int32_t token_count;
  // Asynchronous prediction: one serial queue per projection, so a started
  // prediction runs off the caller's thread while the caller drives MLX.
  dispatch_queue_t prediction_queue;
  dispatch_semaphore_t prediction_finished;
  int32_t prediction_in_flight;
  // Written on the prediction queue and read after its semaphore, so never at once.
  char asynchronous_error[ASTRONOMICAL_ASYNCHRONOUS_ERROR_CAPACITY];
  int32_t asynchronous_status;
  uint64_t asynchronous_elapsed_nanoseconds;
} AstronomicalCoreMlProgram;

int32_t astronomical_core_ml_report_compute_devices(AstronomicalComputeDeviceReport *report) {
  if (report == NULL) {
    return -1;
  }
  memset(report, 0, sizeof(*report));
  @autoreleasepool {
    for (id<MLComputeDeviceProtocol> device in MLAllComputeDevices()) {
      switch (astronomical_placement_of_device(device)) {
        case ASTRONOMICAL_PLACEMENT_NEURAL_ENGINE:
          report->neural_engine_count += 1;
          report->neural_engine_core_count +=
              (int32_t)((MLNeuralEngineComputeDevice *)device).totalCoreCount;
          break;
        case ASTRONOMICAL_PLACEMENT_GPU:
          report->gpu_count += 1;
          break;
        case ASTRONOMICAL_PLACEMENT_CPU:
          report->cpu_count += 1;
          break;
        default:
          break;
      }
    }
  }
  return 0;
}

// The projection's work is its convolution, the first one of the ML Program.
// The compute plan names ML Program operations with their opset ("ios18.conv"),
// and its `const` and `constexpr_*` operations report no device usage.
API_AVAILABLE(macos(14.4))
static MLComputePlanDeviceUsage *astronomical_projection_device_usage(MLComputePlan *plan) {
  MLModelStructureProgramFunction *main_function = plan.modelStructure.program.functions[@"main"];
  for (MLModelStructureProgramOperation *operation in main_function.block.operations) {
    if ([operation.operatorName isEqualToString:@"conv"] || [operation.operatorName hasSuffix:@".conv"]) {
      return [plan computeDeviceUsageForMLProgramOperation:operation];
    }
  }
  return nil;
}

// A chain such as the whole MLP has work beyond its first convolution, and one
// activation left on the CPU would pass unnoticed by that convolution's verdict.
// `const` and `constexpr_*` operations report no usage, so they are not counted.
API_AVAILABLE(macos(14.4))
static int32_t astronomical_count_operations_off_neural_engine(MLComputePlan *plan) {
  MLModelStructureProgramFunction *main_function = plan.modelStructure.program.functions[@"main"];
  int32_t off_neural_engine_count = 0;
  for (MLModelStructureProgramOperation *operation in main_function.block.operations) {
    MLComputePlanDeviceUsage *usage = [plan computeDeviceUsageForMLProgramOperation:operation];
    if (usage != nil
        && astronomical_placement_of_device(usage.preferredComputeDevice)
               != ASTRONOMICAL_PLACEMENT_NEURAL_ENGINE) {
      off_neural_engine_count++;
    }
  }
  return off_neural_engine_count;
}

API_AVAILABLE(macos(14.4))
static void astronomical_record_layer_placement(MLComputePlan *plan, AstronomicalLayerPlacement *placement) {
  placement->operations_off_neural_engine = astronomical_count_operations_off_neural_engine(plan);
  MLComputePlanDeviceUsage *usage = astronomical_projection_device_usage(plan);
  if (usage == nil) {
    return;
  }
  placement->preferred_placement = astronomical_placement_of_device(usage.preferredComputeDevice);
  for (id<MLComputeDeviceProtocol> device in usage.supportedComputeDevices) {
    int32_t supported_placement = astronomical_placement_of_device(device);
    placement->neural_engine_supported |= supported_placement == ASTRONOMICAL_PLACEMENT_NEURAL_ENGINE;
    placement->gpu_supported |= supported_placement == ASTRONOMICAL_PLACEMENT_GPU;
    placement->cpu_supported |= supported_placement == ASTRONOMICAL_PLACEMENT_CPU;
  }
}

API_AVAILABLE(macos(14.4))
static int32_t astronomical_load_layer_placement(NSURL *compiled_url,
                                                 MLModelConfiguration *configuration,
                                                 AstronomicalLayerPlacement *placement,
                                                 NSError **error_out) {
  MLComputePlan *loaded_plan = astronomical_load_compute_plan(compiled_url, configuration, error_out);
  if (loaded_plan == nil) {
    return -1;
  }
  astronomical_record_layer_placement(loaded_plan, placement);
  return 0;
}

static int32_t astronomical_bind_surfaces(AstronomicalCoreMlProgram *projection, NSError **error_out) {
  projection->input_pixel_buffer =
      astronomical_create_fp16_surface(projection->input_channels, projection->token_count);
  projection->output_pixel_buffer =
      astronomical_create_fp16_surface(projection->output_channels, projection->token_count);
  if (projection->input_pixel_buffer == NULL || projection->output_pixel_buffer == NULL) {
    *error_out = astronomical_bridge_error(@"could not create the program's memory surfaces");
    return -1;
  }
  projection->input_array = astronomical_channels_by_tokens_array(
      projection->input_pixel_buffer, projection->input_channels, projection->token_count);
  projection->output_array = astronomical_channels_by_tokens_array(
      projection->output_pixel_buffer, projection->output_channels, projection->token_count);
  // A nil array would raise NSInvalidArgumentException inside the Objective-C
  // dictionary literal below and terminate the worker instead of falling back to the GPU.
  if (projection->input_array == nil || projection->output_array == nil) {
    *error_out = astronomical_bridge_error(@"could not wrap the program's memory surfaces");
    return -1;
  }
  projection->input_features = [[MLDictionaryFeatureProvider alloc]
      initWithDictionary:@{@"activations" : projection->input_array}
                   error:error_out];
  projection->prediction_options = [[MLPredictionOptions alloc] init];
  projection->prediction_options.outputBackings = @{@"projected" : projection->output_array};
  return projection->input_features == nil ? -1 : 0;
}

double astronomical_core_ml_program_model_load_seconds(
    const AstronomicalCoreMlProgram *projection) {
  return projection == NULL ? 0.0 : projection->model_load_seconds;
}

double astronomical_core_ml_program_placement_seconds(
    const AstronomicalCoreMlProgram *projection) {
  return projection == NULL ? 0.0 : projection->placement_seconds;
}

int32_t astronomical_core_ml_program_compiled_model_path(
    AstronomicalCoreMlProgram *projection, char *path_buffer, uint32_t path_capacity) {
  if (projection == NULL || projection->compiled_model_url == nil || path_capacity == 0) {
    return -1;
  }
  const char *compiled_path = projection->compiled_model_url.fileSystemRepresentation;
  if (compiled_path == NULL || strlen(compiled_path) >= path_capacity) {
    return -1;
  }
  strlcpy(path_buffer, compiled_path, path_capacity);
  return 0;
}

void astronomical_core_ml_program_discard_compiled_model(
    AstronomicalCoreMlProgram *projection) {
  if (projection == NULL || projection->compiled_model_url == nil) {
    return;
  }
  [[NSFileManager defaultManager] removeItemAtURL:projection->compiled_model_url error:nil];
  projection->compiled_model_url = nil;
}

void astronomical_core_ml_program_release(AstronomicalCoreMlProgram *projection) {
  if (projection == NULL) {
    return;
  }
  // A prediction still running would write into surfaces about to be freed.
  if (projection->prediction_in_flight) {
    dispatch_semaphore_wait(projection->prediction_finished, DISPATCH_TIME_FOREVER);
    projection->prediction_in_flight = 0;
  }
  projection->prediction_queue = nil;
  projection->prediction_finished = nil;
  if (projection->compiled_model_url != nil) {
    [[NSFileManager defaultManager] removeItemAtURL:projection->compiled_model_url error:nil];
  }
  CVPixelBufferRelease(projection->input_pixel_buffer);
  CVPixelBufferRelease(projection->output_pixel_buffer);
  // Reassigning the ARC-managed members to nil releases the Objective-C
  // objects before the C allocation that holds them is freed.
  projection->model = nil;
  projection->compiled_model_url = nil;
  projection->input_array = nil;
  projection->output_array = nil;
  projection->prediction_options = nil;
  projection->input_features = nil;
  free(projection);
}

static int32_t astronomical_load_model(AstronomicalCoreMlProgram *projection, NSURL *model_url,
                                       int32_t compute_units_code, int32_t checks_placement,
                                       NSError **error_out) {
  // An already compiled program belongs to whoever kept it, so it is loaded where it
  // is and `compiled_model_url` stays nil: release must not remove a copy held in the `astro_neural_engine_program_cache`.
  NSURL *compiled_url = model_url;
  if (![model_url.pathExtension isEqualToString:@"mlmodelc"]) {
    projection->compiled_model_url = astronomical_compile_model(model_url, error_out);
    if (projection->compiled_model_url == nil) {
      return -1;
    }
    compiled_url = projection->compiled_model_url;
  }
  MLModelConfiguration *configuration = [[MLModelConfiguration alloc] init];
  configuration.computeUnits = astronomical_compute_units(compute_units_code);
  CFAbsoluteTime model_load_started_at = CFAbsoluteTimeGetCurrent();
  projection->model = [MLModel modelWithContentsOfURL:compiled_url
                                        configuration:configuration
                                                error:error_out];
  projection->model_load_seconds = CFAbsoluteTimeGetCurrent() - model_load_started_at;
  if (projection->model == nil) {
    return -1;
  }
  // The compute plan compiles the program a second time, about a second for a large
  // layer, and on programs macOS already held it failed or came back empty for 17 of
  // 56 on one reload. A caller that proved placement on an earlier load skips it.
  if (checks_placement == 0) {
    return 0;
  }
  // Before 14.4 there is no compute plan, so placement stays unknown; callers
  // that need proof of Neural Engine placement refuse an unknown verdict.
  if (@available(macOS 14.4, *)) {
    CFAbsoluteTime placement_started_at = CFAbsoluteTimeGetCurrent();
    int32_t placement_status =
        astronomical_load_layer_placement(compiled_url, configuration, &projection->placement, error_out);
    projection->placement_seconds = CFAbsoluteTimeGetCurrent() - placement_started_at;
    return placement_status;
  }
  return 0;
}

AstronomicalCoreMlProgram *astronomical_core_ml_program_load(
    const char *model_path, int32_t compute_units_code, int32_t checks_placement,
    int32_t input_channels, int32_t output_channels, int32_t token_count, char *error_message,
    uint32_t error_capacity) {
  if (model_path == NULL || input_channels <= 0 || output_channels <= 0 || token_count <= 0) {
    astronomical_copy_error(error_message, error_capacity, @"invalid projection arguments");
    return NULL;
  }
  @autoreleasepool {
    NSError *error = nil;
    NSURL *model_url = astronomical_file_url_from_utf8(model_path, &error);
    if (model_url == nil) {
      astronomical_copy_error(error_message, error_capacity,
                              error.localizedDescription ?: @"invalid model path");
      return NULL;
    }
    AstronomicalCoreMlProgram *projection = calloc(1, sizeof(AstronomicalCoreMlProgram));
    if (projection == NULL) {
      astronomical_copy_error(error_message, error_capacity, @"out of memory");
      return NULL;
    }
    projection->input_channels = input_channels;
    projection->output_channels = output_channels;
    projection->token_count = token_count;
    projection->prediction_queue =
        dispatch_queue_create("astronomical.core-ml.projection", DISPATCH_QUEUE_SERIAL);
    projection->prediction_finished = dispatch_semaphore_create(0);
    if (astronomical_load_model(projection, model_url, compute_units_code, checks_placement, &error) != 0
        || astronomical_bind_surfaces(projection, &error) != 0) {
      astronomical_copy_error(error_message, error_capacity,
                              error.localizedDescription ?: @"failed to prepare the Core ML projection");
      astronomical_core_ml_program_release(projection);
      return NULL;
    }
    return projection;
  }
}

AstronomicalLayerPlacement astronomical_core_ml_program_placement(
    const AstronomicalCoreMlProgram *projection) {
  AstronomicalLayerPlacement unknown_placement = {0, 0, 0, 0, 0};
  return projection == NULL ? unknown_placement : projection->placement;
}

int32_t astronomical_core_ml_program_write_input(AstronomicalCoreMlProgram *projection,
                                                    const uint16_t *fp16_activations,
                                                    uint64_t element_count) {
  if (projection == NULL || fp16_activations == NULL || projection->prediction_in_flight
      || element_count != (uint64_t)projection->input_channels * (uint64_t)projection->token_count) {
    return -1;
  }
  return astronomical_copy_surface_rows(projection->input_pixel_buffer, (uint16_t *)fp16_activations,
                                        projection->input_channels, projection->token_count, 1);
}

int32_t astronomical_core_ml_program_read_output(const AstronomicalCoreMlProgram *projection,
                                                    uint16_t *fp16_projected,
                                                    uint64_t element_count) {
  if (projection == NULL || fp16_projected == NULL || projection->prediction_in_flight
      || element_count != (uint64_t)projection->output_channels * (uint64_t)projection->token_count) {
    return -1;
  }
  return astronomical_copy_surface_rows(projection->output_pixel_buffer, fp16_projected,
                                        projection->output_channels, projection->token_count, 0);
}

int32_t astronomical_core_ml_program_lock_output(const AstronomicalCoreMlProgram *projection,
                                                    const void **base_address,
                                                    uint64_t *bytes_per_row) {
  if (projection == NULL || base_address == NULL || bytes_per_row == NULL
      || projection->prediction_in_flight) {
    return -1;
  }
  if (CVPixelBufferLockBaseAddress(projection->output_pixel_buffer, kCVPixelBufferLock_ReadOnly)
      != kCVReturnSuccess) {
    return -1;
  }
  *base_address = CVPixelBufferGetBaseAddress(projection->output_pixel_buffer);
  *bytes_per_row = (uint64_t)CVPixelBufferGetBytesPerRow(projection->output_pixel_buffer);
  return 0;
}

void astronomical_core_ml_program_unlock_output(const AstronomicalCoreMlProgram *projection) {
  if (projection == NULL) {
    return;
  }
  CVPixelBufferUnlockBaseAddress(projection->output_pixel_buffer, kCVPixelBufferLock_ReadOnly);
}

static int32_t astronomical_run_prediction(AstronomicalCoreMlProgram *projection,
                                           uint64_t *elapsed_nanoseconds, NSError **error_out) {
  uint64_t started_at = astronomical_monotonic_nanoseconds();
  id<MLFeatureProvider> prediction = [projection->model predictionFromFeatures:projection->input_features
                                                                       options:projection->prediction_options
                                                                         error:error_out];
  *elapsed_nanoseconds = astronomical_monotonic_nanoseconds() - started_at;
  if (prediction == nil) {
    return -1;
  }
  // Core ML may decline an output backing and hand back an array of its own;
  // reading the surface would then return the previous prediction's values.
  MLMultiArray *returned_array = [prediction featureValueForName:@"projected"].multiArrayValue;
  if (returned_array == nil || returned_array.pixelBuffer != projection->output_pixel_buffer) {
    *error_out = astronomical_bridge_error(@"Core ML did not write projected into its surface");
    return -1;
  }
  return 0;
}

int32_t astronomical_core_ml_program_predict(AstronomicalCoreMlProgram *projection,
                                                uint64_t *elapsed_nanoseconds,
                                                char *error_message, uint32_t error_capacity) {
  if (projection == NULL || elapsed_nanoseconds == NULL || projection->prediction_in_flight) {
    astronomical_copy_error(error_message, error_capacity, @"invalid prediction arguments");
    return -1;
  }
  @autoreleasepool {
    NSError *error = nil;
    if (astronomical_run_prediction(projection, elapsed_nanoseconds, &error) != 0) {
      astronomical_copy_error(error_message, error_capacity,
                              error.localizedDescription ?: @"Core ML prediction failed");
      return -1;
    }
    return 0;
  }
}

// Runs on the projection's serial queue; dispatch_async_f takes a plain C
// function and a context pointer, so no block is needed here.
static void astronomical_run_asynchronous_prediction(void *context) {
  AstronomicalCoreMlProgram *projection = context;
  @autoreleasepool {
    NSError *error = nil;
    projection->asynchronous_error[0] = '\0';
    projection->asynchronous_status =
        astronomical_run_prediction(projection, &projection->asynchronous_elapsed_nanoseconds, &error);
    if (projection->asynchronous_status != 0) {
      astronomical_copy_error(projection->asynchronous_error,
                              sizeof(projection->asynchronous_error),
                              error.localizedDescription ?: @"Core ML prediction failed");
    }
  }
  dispatch_semaphore_signal(projection->prediction_finished);
}

void astronomical_core_ml_program_copy_asynchronous_error(
    const AstronomicalCoreMlProgram *projection, char *error_buffer, uint32_t error_capacity) {
  if (projection != NULL && error_buffer != NULL && error_capacity > 0) {
    strlcpy(error_buffer, projection->asynchronous_error, error_capacity);
  }
}

int32_t astronomical_core_ml_program_begin_predict(AstronomicalCoreMlProgram *projection) {
  if (projection == NULL || projection->prediction_in_flight) {
    return -1;
  }
  projection->prediction_in_flight = 1;
  dispatch_async_f(projection->prediction_queue, projection, astronomical_run_asynchronous_prediction);
  return 0;
}

// Returns 0 when the started prediction succeeded, -1 when it failed, and -2
// when it is still running after the timeout (it stays in flight).
int32_t astronomical_core_ml_program_finish_predict(AstronomicalCoreMlProgram *projection,
                                                       uint64_t timeout_nanoseconds,
                                                       uint64_t *elapsed_nanoseconds) {
  if (projection == NULL || elapsed_nanoseconds == NULL || !projection->prediction_in_flight) {
    return -1;
  }
  // A timeout beyond the signed range means "wait without limit"; casting it
  // would wrap negative and time out immediately.
  dispatch_time_t deadline = timeout_nanoseconds > (uint64_t)INT64_MAX
                                 ? DISPATCH_TIME_FOREVER
                                 : dispatch_time(DISPATCH_TIME_NOW, (int64_t)timeout_nanoseconds);
  if (dispatch_semaphore_wait(projection->prediction_finished, deadline) != 0) {
    return -2;
  }
  projection->prediction_in_flight = 0;
  *elapsed_nanoseconds = projection->asynchronous_elapsed_nanoseconds;
  return projection->asynchronous_status;
}

// Compiles a package and leaves the result at `destination_path` without loading
// it. macOS keeps its own Neural Engine compilation keyed by the compiled model's
// path, so a program meant to be kept must be loaded for the first time where it
// will stay; loading it from the temporary directory first would pay that cost
// twice.
int32_t astronomical_core_ml_compile_model_to(const char *package_path, const char *destination_path,
                                              char *error_message, uint32_t error_capacity) {
  @autoreleasepool {
    NSError *error = nil;
    NSURL *package_url = astronomical_file_url_from_utf8(package_path, &error);
    NSURL *destination_url =
        package_url == nil ? nil : astronomical_file_url_from_utf8(destination_path, &error);
    if (package_url == nil || destination_url == nil) {
      astronomical_copy_error(error_message, error_capacity,
                              error.localizedDescription ?: @"invalid model path");
      return -1;
    }
    NSURL *compiled_url = astronomical_compile_model(package_url, &error);
    if (compiled_url == nil) {
      astronomical_copy_error(error_message, error_capacity,
                              error.localizedDescription ?: @"failed to compile the Core ML model");
      return -1;
    }
    NSFileManager *file_manager = [NSFileManager defaultManager];
    [file_manager removeItemAtURL:destination_url error:nil];
    if (![file_manager moveItemAtURL:compiled_url toURL:destination_url error:&error]) {
      // Only the compiled model is ours to remove: Core ML chooses the folder it
      // sits in, and that folder can be shared with everything else in the
      // temporary directory.
      [file_manager removeItemAtURL:compiled_url error:nil];
      astronomical_copy_error(error_message, error_capacity,
                              error.localizedDescription ?: @"failed to keep the compiled model");
      return -1;
    }
    return 0;
  }
}

