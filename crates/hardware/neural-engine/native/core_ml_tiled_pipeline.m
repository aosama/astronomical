// Two-slot ping-pong IOSurface pair and pipelined multi-tile execution for
// single-input, single-output Core ML ANE programs (issue #3661).
//
// Overlaps host IOSurface memcpy (`write_input(tile k+1)` +
// `read_output(tile k-1)`) with asynchronous ANE `predictionFromFeatures` on
// `tile k` using strictly public Core ML APIs and only two shared surface pairs
// across all 40 layers (12 MiB total instead of per-layer duplicates). Only one
// prediction is ever in flight on `program.model` at a time.

#import "core_ml_graph_internal.h"

#import <stdint.h>
#import <string.h>

@interface AstronomicalTiledSurfacePair : NSObject
@property(nonatomic, copy) NSString *inputName;
@property(nonatomic, copy) NSString *outputName;
@property(nonatomic) int32_t inputChannels;
@property(nonatomic) int32_t outputChannels;
@property(nonatomic) int32_t width;
@property(nonatomic) CVPixelBufferRef inputSurface0;
@property(nonatomic) CVPixelBufferRef inputSurface1;
@property(nonatomic) CVPixelBufferRef outputSurface0;
@property(nonatomic) CVPixelBufferRef outputSurface1;
@property(nonatomic, strong) id<MLFeatureProvider> inputFeatures0;
@property(nonatomic, strong) id<MLFeatureProvider> inputFeatures1;
@property(nonatomic, strong) MLPredictionOptions *options0;
@property(nonatomic, strong) MLPredictionOptions *options1;
@end

@implementation AstronomicalTiledSurfacePair
- (void)dealloc {
  CVPixelBufferRelease(_inputSurface0);
  CVPixelBufferRelease(_inputSurface1);
  CVPixelBufferRelease(_outputSurface0);
  CVPixelBufferRelease(_outputSurface1);
}
@end

static BOOL bind_ping_pong_slot(NSString *input_name, int32_t input_channels,
                                NSString *output_name, int32_t output_channels, int32_t width,
                                CVPixelBufferRef *input_surface_out,
                                CVPixelBufferRef *output_surface_out,
                                id<MLFeatureProvider> __strong *input_features_out,
                                MLPredictionOptions *__strong *options_out) {
  CVPixelBufferRef in_surface = astronomical_create_fp16_surface(input_channels, width);
  if (in_surface == NULL) {
    return NO;
  }
  CVPixelBufferRef out_surface = astronomical_create_fp16_surface(output_channels, width);
  if (out_surface == NULL) {
    CVPixelBufferRelease(in_surface);
    return NO;
  }
  MLMultiArray *in_array =
      astronomical_channels_by_tokens_array(in_surface, input_channels, width);
  MLMultiArray *out_array =
      astronomical_channels_by_tokens_array(out_surface, output_channels, width);
  if (in_array == nil || out_array == nil) {
    CVPixelBufferRelease(in_surface);
    CVPixelBufferRelease(out_surface);
    return NO;
  }
  NSError *error = nil;
  MLDictionaryFeatureProvider *provider = [[MLDictionaryFeatureProvider alloc]
      initWithDictionary:@{input_name : [MLFeatureValue featureValueWithMultiArray:in_array]}
                   error:&error];
  if (provider == nil) {
    CVPixelBufferRelease(in_surface);
    CVPixelBufferRelease(out_surface);
    return NO;
  }
  MLPredictionOptions *options = [[MLPredictionOptions alloc] init];
  options.outputBackings = @{output_name : out_array};
  *input_surface_out = in_surface;
  *output_surface_out = out_surface;
  *input_features_out = provider;
  *options_out = options;
  return YES;
}

void *astronomical_core_ml_tiled_surfaces_create(const char *input_name, int32_t input_channels,
                                                 const char *output_name, int32_t output_channels,
                                                 int32_t width) {
  if (input_name == NULL || output_name == NULL || input_channels <= 0 || output_channels <= 0
      || width <= 0) {
    return NULL;
  }
  @autoreleasepool {
    NSString *in_name = [NSString stringWithUTF8String:input_name];
    NSString *out_name = [NSString stringWithUTF8String:output_name];
    if (in_name == nil || out_name == nil) {
      return NULL;
    }
    AstronomicalTiledSurfacePair *pair = [[AstronomicalTiledSurfacePair alloc] init];
    pair.inputName = in_name;
    pair.outputName = out_name;
    pair.inputChannels = input_channels;
    pair.outputChannels = output_channels;
    pair.width = width;
    CVPixelBufferRef in0 = NULL, out0 = NULL, in1 = NULL, out1 = NULL;
    id<MLFeatureProvider> feat0 = nil, feat1 = nil;
    MLPredictionOptions *opt0 = nil, *opt1 = nil;
    if (!bind_ping_pong_slot(in_name, input_channels, out_name, output_channels, width, &in0, &out0,
                             &feat0, &opt0)) {
      return NULL;
    }
    pair.inputSurface0 = in0;
    pair.outputSurface0 = out0;
    pair.inputFeatures0 = feat0;
    pair.options0 = opt0;
    if (!bind_ping_pong_slot(in_name, input_channels, out_name, output_channels, width, &in1, &out1,
                             &feat1, &opt1)) {
      return NULL;
    }
    pair.inputSurface1 = in1;
    pair.outputSurface1 = out1;
    pair.inputFeatures1 = feat1;
    pair.options1 = opt1;
    return (__bridge_retained void *)pair;
  }
}

void astronomical_core_ml_tiled_surfaces_release(void *surfaces_handle) {
  if (surfaces_handle != NULL) {
    CFRelease(surfaces_handle);
  }
}

void astronomical_core_ml_graph_release_default_surfaces(void *program_handle) {
  if (program_handle == NULL) {
    return;
  }
  AstronomicalGraphProgram *program = (__bridge AstronomicalGraphProgram *)program_handle;
  if (program.predictionInFlight) {
    return;
  }
  @autoreleasepool {
    program.inputFeatures = nil;
    program.predictionOptions = nil;
    for (AstronomicalGraphFeature *feature in program.inputs) {
      if (feature.surface != NULL) {
        CVPixelBufferRelease(feature.surface);
        feature.surface = NULL;
      }
      feature.surfaceArray = nil;
    }
    for (AstronomicalGraphFeature *feature in program.outputs) {
      if (feature.surface != NULL) {
        CVPixelBufferRelease(feature.surface);
        feature.surface = NULL;
      }
      feature.surfaceArray = nil;
    }
  }
}

typedef struct {
  __unsafe_unretained MLModel *model;
  __unsafe_unretained id<MLFeatureProvider> input_features;
  __unsafe_unretained MLPredictionOptions *options;
  __unsafe_unretained NSString *output_name;
  CVPixelBufferRef expected_output_surface;
  dispatch_semaphore_t finished;
  int32_t status;
  uint64_t elapsed_nanoseconds;
  char error_message[256];
} AstronomicalTiledJob;

static void run_tiled_prediction_job(void *context) {
  AstronomicalTiledJob *job = (AstronomicalTiledJob *)context;
  @autoreleasepool {
    NSError *error = nil;
    uint64_t started_at = astronomical_monotonic_nanoseconds();
    id<MLFeatureProvider> prediction = [job->model predictionFromFeatures:job->input_features
                                                                  options:job->options
                                                                    error:&error];
    job->elapsed_nanoseconds = astronomical_monotonic_nanoseconds() - started_at;
    if (prediction == nil) {
      job->status = -1;
      astronomical_copy_error(
          job->error_message, sizeof(job->error_message),
          astronomical_full_error_description(error, @"Core ML tiled prediction failed"));
    } else {
      MLMultiArray *returned = [prediction featureValueForName:job->output_name].multiArrayValue;
      if (returned == nil || returned.pixelBuffer != job->expected_output_surface) {
        job->status = -1;
        astronomical_copy_error(job->error_message, sizeof(job->error_message),
                                @"Core ML did not write tiled output into its IOSurface");
      } else {
        job->status = 0;
      }
    }
  }
  dispatch_semaphore_signal(job->finished);
}

static void launch_slot_job(AstronomicalGraphProgram *program, AstronomicalTiledSurfacePair *pair,
                            int slot, AstronomicalTiledJob *job) {
  job->model = program.model;
  job->input_features = (slot == 0) ? pair.inputFeatures0 : pair.inputFeatures1;
  job->options = (slot == 0) ? pair.options0 : pair.options1;
  job->output_name = pair.outputName;
  job->expected_output_surface = (slot == 0) ? pair.outputSurface0 : pair.outputSurface1;
  job->finished = program.predictionFinished;
  job->status = 0;
  job->elapsed_nanoseconds = 0;
  job->error_message[0] = '\0';
  dispatch_async_f(program.predictionQueue, job, run_tiled_prediction_job);
}

int32_t astronomical_core_ml_graph_run_tiled_fp16(
    void *program_handle, void *surfaces_handle, const uint16_t *input_tiles,
    uint16_t *output_tiles, uint64_t tile_count, uint64_t *write_nanoseconds,
    uint64_t *predict_nanoseconds, uint64_t *read_nanoseconds, char *error_message,
    uint32_t error_capacity) {
  if (program_handle == NULL || surfaces_handle == NULL || input_tiles == NULL
      || output_tiles == NULL) {
    astronomical_copy_error(error_message, error_capacity, @"invalid tiled execution arguments");
    return -1;
  }
  if (tile_count == 0) {
    if (write_nanoseconds) *write_nanoseconds = 0;
    if (predict_nanoseconds) *predict_nanoseconds = 0;
    if (read_nanoseconds) *read_nanoseconds = 0;
    return 0;
  }
  AstronomicalGraphProgram *program = (__bridge AstronomicalGraphProgram *)program_handle;
  AstronomicalTiledSurfacePair *pair = (__bridge AstronomicalTiledSurfacePair *)surfaces_handle;
  if (program.predictionInFlight) {
    astronomical_copy_error(error_message, error_capacity, @"a prediction is already in flight");
    return -1;
  }

  size_t in_tile_elems = (size_t)pair.inputChannels * (size_t)pair.width;
  size_t out_tile_elems = (size_t)pair.outputChannels * (size_t)pair.width;
  uint64_t total_write_ns = 0;
  uint64_t total_predict_ns = 0;
  uint64_t total_read_ns = 0;

  // Prime slot 0 with tile 0 before entering the overlapped ping-pong loop.
  uint64_t t0 = astronomical_monotonic_nanoseconds();
  if (astronomical_copy_surface_rows(pair.inputSurface0, (uint16_t *)input_tiles,
                                     pair.inputChannels, pair.width, 1)
      != 0) {
    astronomical_copy_error(error_message, error_capacity, @"failed to copy tile 0 input");
    return -1;
  }
  total_write_ns += astronomical_monotonic_nanoseconds() - t0;

  AstronomicalTiledJob job;
  launch_slot_job(program, pair, 0, &job);

  for (uint64_t next_tile = 1; next_tile < tile_count; next_tile++) {
    int next_slot = (int)(next_tile & 1);
    CVPixelBufferRef idle_in = (next_slot == 0) ? pair.inputSurface0 : pair.inputSurface1;
    CVPixelBufferRef idle_out = (next_slot == 0) ? pair.outputSurface0 : pair.outputSurface1;

    // While ANE runs `next_tile - 1` on `next_slot ^ 1`, CPU drains `next_tile - 2`
    // and fills `next_tile` on the idle slot `next_slot`.
    if (next_tile >= 2) {
      uint64_t read_t0 = astronomical_monotonic_nanoseconds();
      uint16_t *dst = output_tiles + (size_t)(next_tile - 2) * out_tile_elems;
      if (astronomical_copy_surface_rows(idle_out, dst, pair.outputChannels, pair.width, 0) != 0) {
        dispatch_semaphore_wait(program.predictionFinished, DISPATCH_TIME_FOREVER);
        astronomical_copy_error(error_message, error_capacity, @"failed to read completed tile");
        return -1;
      }
      total_read_ns += astronomical_monotonic_nanoseconds() - read_t0;
    }

    uint64_t write_t0 = astronomical_monotonic_nanoseconds();
    const uint16_t *src = input_tiles + (size_t)next_tile * in_tile_elems;
    if (astronomical_copy_surface_rows(idle_in, (uint16_t *)src, pair.inputChannels, pair.width, 1)
        != 0) {
      dispatch_semaphore_wait(program.predictionFinished, DISPATCH_TIME_FOREVER);
      astronomical_copy_error(error_message, error_capacity, @"failed to copy next tile input");
      return -1;
    }
    total_write_ns += astronomical_monotonic_nanoseconds() - write_t0;

    dispatch_semaphore_wait(program.predictionFinished, DISPATCH_TIME_FOREVER);
    total_predict_ns += job.elapsed_nanoseconds;
    if (job.status != 0) {
      if (error_message != NULL && error_capacity > 0) {
        strlcpy(error_message, job.error_message, error_capacity);
      }
      return -1;
    }
    launch_slot_job(program, pair, next_slot, &job);
  }

  // Drain `tile_count - 2` while ANE finishes the final tile `tile_count - 1`.
  int last_slot = (int)((tile_count - 1) & 1);
  if (tile_count >= 2) {
    CVPixelBufferRef prev_out = (last_slot == 0) ? pair.outputSurface1 : pair.outputSurface0;
    uint64_t read_t0 = astronomical_monotonic_nanoseconds();
    uint16_t *dst = output_tiles + (size_t)(tile_count - 2) * out_tile_elems;
    if (astronomical_copy_surface_rows(prev_out, dst, pair.outputChannels, pair.width, 0) != 0) {
      dispatch_semaphore_wait(program.predictionFinished, DISPATCH_TIME_FOREVER);
      astronomical_copy_error(error_message, error_capacity, @"failed to read penultimate tile");
      return -1;
    }
    total_read_ns += astronomical_monotonic_nanoseconds() - read_t0;
  }

  dispatch_semaphore_wait(program.predictionFinished, DISPATCH_TIME_FOREVER);
  total_predict_ns += job.elapsed_nanoseconds;
  if (job.status != 0) {
    if (error_message != NULL && error_capacity > 0) {
      strlcpy(error_message, job.error_message, error_capacity);
    }
    return -1;
  }

  CVPixelBufferRef last_out = (last_slot == 0) ? pair.outputSurface0 : pair.outputSurface1;
  uint64_t final_read_t0 = astronomical_monotonic_nanoseconds();
  uint16_t *final_dst = output_tiles + (size_t)(tile_count - 1) * out_tile_elems;
  if (astronomical_copy_surface_rows(last_out, final_dst, pair.outputChannels, pair.width, 0)
      != 0) {
    astronomical_copy_error(error_message, error_capacity, @"failed to read final tile output");
    return -1;
  }
  total_read_ns += astronomical_monotonic_nanoseconds() - final_read_t0;

  if (write_nanoseconds) *write_nanoseconds = total_write_ns;
  if (predict_nanoseconds) *predict_nanoseconds = total_predict_ns;
  if (read_nanoseconds) *read_nanoseconds = total_read_ns;
  return 0;
}
