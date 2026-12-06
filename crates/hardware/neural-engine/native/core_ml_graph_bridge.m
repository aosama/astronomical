// Unified Core ML bridge for single-feature and many-feature programs
// (issues #161, #2900, #2999).
//
// Only public Core ML API is used. Every input and output feature is an fp16
// [1, channels, 1, width] tensor backed by its own IOSurface, the layout the
// Neural Engine reads and writes directly without host conversions.
//
// The program is an Objective-C object handed to Rust as a retained opaque
// pointer, so ARC owns the model, its surface wrappers, its feature
// dictionaries and its asynchronous prediction queue; only the CVPixelBuffers
// need releasing by hand.

#import "core_ml_graph_internal.h"

#import <stdint.h>
#import <string.h>

@implementation AstronomicalGraphFeature
- (void)dealloc {
  CVPixelBufferRelease(_surface);
}
@end

@implementation AstronomicalGraphInt32Input
@end

@implementation AstronomicalGraphStateSpec
@end

@implementation AstronomicalGraphProgram
- (instancetype)init {
  self = [super init];
  if (self != nil) {
    _predictionQueue =
        dispatch_queue_create("astronomical.core-ml.program", DISPATCH_QUEUE_SERIAL);
    _predictionFinished = dispatch_semaphore_create(0);
  }
  return self;
}

- (void)dealloc {
  // A prediction still running would write into surfaces about to be freed.
  if (_predictionInFlight) {
    dispatch_semaphore_wait(_predictionFinished, DISPATCH_TIME_FOREVER);
    _predictionInFlight = 0;
  }
  // A compiled copy made from a package belongs to this program alone.
  if (_compiledModelUrl != nil) {
    [[NSFileManager defaultManager] removeItemAtURL:_compiledModelUrl error:nil];
  }
}
@end

static NSArray<AstronomicalGraphFeature *> *astronomical_graph_features(
    const char *const *feature_names, const int32_t *feature_channels,
    const int32_t *feature_widths, int32_t first_index, int32_t feature_count,
    NSError **error_out) {
  NSMutableArray<AstronomicalGraphFeature *> *features = [NSMutableArray array];
  for (int32_t feature_index = first_index; feature_index < first_index + feature_count;
       feature_index++) {
    AstronomicalGraphFeature *feature = [[AstronomicalGraphFeature alloc] init];
    if (feature_names[feature_index] == NULL) {
      *error_out = astronomical_bridge_error(@"graph feature name is null");
      return nil;
    }
    feature.featureName = [NSString stringWithUTF8String:feature_names[feature_index]];
    if (feature.featureName == nil) {
      *error_out = astronomical_bridge_error(@"graph feature name is not valid UTF-8");
      return nil;
    }
    feature.channelCount = feature_channels[feature_index];
    feature.width = feature_widths[feature_index];
    feature.surface = astronomical_create_fp16_surface(feature.channelCount, feature.width);
    if (feature.surface == NULL) {
      *error_out = astronomical_bridge_error(
          [NSString stringWithFormat:@"could not create the surface for %@", feature.featureName]);
      return nil;
    }
    feature.surfaceArray = astronomical_channels_by_tokens_array(
        feature.surface, feature.channelCount, feature.width);
    // A nil array would silently drop out of the input or output dictionary,
    // and the prediction would then fail far from the cause, or not at all.
    if (feature.surfaceArray == nil) {
      *error_out = astronomical_bridge_error(
          [NSString stringWithFormat:@"could not wrap the surface for %@", feature.featureName]);
      return nil;
    }
    [features addObject:feature];
  }
  return features;
}

static NSArray<AstronomicalGraphInt32Input *> *astronomical_graph_int32_inputs(
    const char *const *input_names, const int32_t *input_lengths, int32_t input_count,
    NSError **error_out) {
  NSMutableArray<AstronomicalGraphInt32Input *> *inputs = [NSMutableArray array];
  for (int32_t input_index = 0; input_index < input_count; input_index++) {
    if (input_names[input_index] == NULL) {
      *error_out = astronomical_bridge_error(@"int32 input name is null");
      return nil;
    }
    NSString *name = [NSString stringWithUTF8String:input_names[input_index]];
    if (name == nil) {
      *error_out = astronomical_bridge_error(@"int32 input name is not valid UTF-8");
      return nil;
    }
    int32_t length = input_lengths[input_index];
    MLMultiArray *array = [[MLMultiArray alloc] initWithShape:@[ @(length) ]
                                                     dataType:MLMultiArrayDataTypeInt32
                                                        error:error_out];
    if (array == nil) {
      return nil;
    }
    AstronomicalGraphInt32Input *entry = [[AstronomicalGraphInt32Input alloc] init];
    entry.featureName = name;
    entry.length = length;
    entry.array = array;
    [inputs addObject:entry];
  }
  return inputs;
}

static NSArray<AstronomicalGraphStateSpec *> *astronomical_graph_state_specs(
    const char *const *state_names, const int32_t *state_channels, const int32_t *state_widths,
    int32_t state_count, NSError **error_out) {
  NSMutableArray<AstronomicalGraphStateSpec *> *specs = [NSMutableArray array];
  for (int32_t state_index = 0; state_index < state_count; state_index++) {
    if (state_names[state_index] == NULL) {
      *error_out = astronomical_bridge_error(@"state name is null");
      return nil;
    }
    NSString *name = [NSString stringWithUTF8String:state_names[state_index]];
    if (name == nil) {
      *error_out = astronomical_bridge_error(@"state name is not valid UTF-8");
      return nil;
    }
    AstronomicalGraphStateSpec *spec = [[AstronomicalGraphStateSpec alloc] init];
    spec.stateName = name;
    spec.channelCount = state_channels[state_index];
    spec.width = state_widths[state_index];
    [specs addObject:spec];
  }
  return specs;
}

// The caller's interface is checked against the model's own description at
// load, so a wrong name or shape is reported here rather than at the first
// prediction, or worse, as a surface Core ML never reads.
static BOOL astronomical_graph_feature_matches(MLFeatureDescription *description,
                                               AstronomicalGraphFeature *feature) {
  NSArray<NSNumber *> *shape = description.multiArrayConstraint.shape;
  return description.type == MLFeatureTypeMultiArray && shape.count == 4
         && shape[0].intValue == 1 && shape[1].intValue == feature.channelCount
         && shape[2].intValue == 1 && shape[3].intValue == feature.width
         && description.multiArrayConstraint.dataType == MLMultiArrayDataTypeFloat16;
}

static BOOL astronomical_graph_int32_matches(MLFeatureDescription *description,
                                             AstronomicalGraphInt32Input *input) {
  NSArray<NSNumber *> *shape = description.multiArrayConstraint.shape;
  return description.type == MLFeatureTypeMultiArray && shape.count == 1
         && shape[0].intValue == input.length
         && description.multiArrayConstraint.dataType == MLMultiArrayDataTypeInt32;
}

static int32_t astronomical_graph_check_states(AstronomicalGraphProgram *program,
                                               MLModelDescription *model_description,
                                               NSError **error_out) {
  if (program.states.count == 0) {
    if (@available(macOS 15.0, *)) {
      if (model_description.stateDescriptionsByName.count != 0) {
        *error_out = astronomical_bridge_error(@"the model declares states that were not expected");
        return -1;
      }
    }
    return 0;
  }
  if (@available(macOS 15.0, *)) {
    NSDictionary<NSString *, MLFeatureDescription *> *state_descriptions =
        model_description.stateDescriptionsByName;
    if (state_descriptions.count != program.states.count) {
      *error_out = astronomical_bridge_error(@"the model declares a different number of states");
      return -1;
    }
    for (AstronomicalGraphStateSpec *spec in program.states) {
      MLFeatureDescription *description = state_descriptions[spec.stateName];
      NSArray<NSNumber *> *shape = description.stateConstraint.bufferShape;
      BOOL matches = description.type == MLFeatureTypeState && shape.count == 4
                     && shape[0].intValue == 1 && shape[1].intValue == spec.channelCount
                     && shape[2].intValue == 1 && shape[3].intValue == spec.width
                     && description.stateConstraint.dataType == MLMultiArrayDataTypeFloat16;
      if (!matches) {
        *error_out = astronomical_bridge_error([NSString
            stringWithFormat:@"the model has no fp16 state %@ of the given shape", spec.stateName]);
        return -1;
      }
    }
    return 0;
  }
  *error_out = astronomical_bridge_error(@"stateful Core ML programs require macOS 15");
  return -1;
}

static int32_t astronomical_graph_check_interface(AstronomicalGraphProgram *program,
                                                  NSError **error_out) {
  MLModelDescription *model_description = program.model.modelDescription;
  NSUInteger expected_input_count = program.inputs.count + program.int32Inputs.count;
  if (model_description.inputDescriptionsByName.count != expected_input_count
      || model_description.outputDescriptionsByName.count != program.outputs.count) {
    *error_out = astronomical_bridge_error(@"the model declares a different number of features");
    return -1;
  }
  for (AstronomicalGraphFeature *input in program.inputs) {
    if (!astronomical_graph_feature_matches(
            model_description.inputDescriptionsByName[input.featureName], input)) {
      *error_out = astronomical_bridge_error(
          [NSString stringWithFormat:@"the model has no fp16 input %@ of the given shape",
                                     input.featureName]);
      return -1;
    }
  }
  for (AstronomicalGraphInt32Input *int32_input in program.int32Inputs) {
    if (!astronomical_graph_int32_matches(
            model_description.inputDescriptionsByName[int32_input.featureName], int32_input)) {
      *error_out = astronomical_bridge_error(
          [NSString stringWithFormat:@"the model has no int32 input %@ of the given length",
                                     int32_input.featureName]);
      return -1;
    }
  }
  for (AstronomicalGraphFeature *output in program.outputs) {
    if (!astronomical_graph_feature_matches(
            model_description.outputDescriptionsByName[output.featureName], output)) {
      *error_out = astronomical_bridge_error(
          [NSString stringWithFormat:@"the model has no fp16 output %@ of the given shape",
                                     output.featureName]);
      return -1;
    }
  }
  return astronomical_graph_check_states(program, model_description, error_out);
}

static int32_t astronomical_graph_bind_features(AstronomicalGraphProgram *program,
                                                NSError **error_out) {
  NSMutableDictionary<NSString *, id> *input_arrays = [NSMutableDictionary dictionary];
  for (AstronomicalGraphFeature *input in program.inputs) {
    input_arrays[input.featureName] = input.surfaceArray;
  }
  for (AstronomicalGraphInt32Input *int32_input in program.int32Inputs) {
    input_arrays[int32_input.featureName] = int32_input.array;
  }
  NSMutableDictionary<NSString *, id> *output_backings = [NSMutableDictionary dictionary];
  for (AstronomicalGraphFeature *output in program.outputs) {
    output_backings[output.featureName] = output.surfaceArray;
  }
  program.inputFeatures = [[MLDictionaryFeatureProvider alloc] initWithDictionary:input_arrays
                                                                            error:error_out];
  program.predictionOptions = [[MLPredictionOptions alloc] init];
  program.predictionOptions.outputBackings = output_backings;
  return program.inputFeatures == nil ? -1 : 0;
}

static int32_t astronomical_graph_load_model(AstronomicalGraphProgram *program, NSURL *model_url,
                                             const char *function_name, int32_t compute_units_code,
                                             NSError **error_out) {
  // An already compiled program belongs to whoever kept it, so it is loaded
  // where it is and `compiledModelUrl` stays nil: release must not remove a
  // copy held in the `astro_neural_engine_program_cache`.
  NSURL *compiled_url = model_url;
  if (![model_url.pathExtension isEqualToString:@"mlmodelc"]) {
    CFAbsoluteTime compile_started_at = CFAbsoluteTimeGetCurrent();
    program.compiledModelUrl = astronomical_compile_model(model_url, error_out);
    program.compileSeconds = CFAbsoluteTimeGetCurrent() - compile_started_at;
    if (program.compiledModelUrl == nil) {
      return -1;
    }
    compiled_url = program.compiledModelUrl;
  }
  program.loadedModelUrl = compiled_url;
  program.configuration = [[MLModelConfiguration alloc] init];
  program.configuration.computeUnits = astronomical_compute_units(compute_units_code);
  if (function_name != NULL && function_name[0] != '\0') {
    NSString *resolved_function_name = [NSString stringWithUTF8String:function_name];
    if (resolved_function_name == nil) {
      *error_out = astronomical_bridge_error(@"function name is not valid UTF-8");
      return -1;
    }
    if (@available(macOS 15.0, *)) {
      program.configuration.functionName = resolved_function_name;
      program.functionName = resolved_function_name;
    } else {
      *error_out = astronomical_bridge_error(@"multifunction Core ML models require macOS 15");
      return -1;
    }
  }
  CFAbsoluteTime load_started_at = CFAbsoluteTimeGetCurrent();
  program.model = [MLModel modelWithContentsOfURL:compiled_url
                                    configuration:program.configuration
                                            error:error_out];
  program.modelLoadSeconds = CFAbsoluteTimeGetCurrent() - load_started_at;
  return program.model == nil ? -1 : 0;
}

void *astronomical_core_ml_graph_load_function(
    const char *model_path, const char *function_name, int32_t compute_units_code,
    const char *const *feature_names, const int32_t *feature_channels,
    const int32_t *feature_widths, int32_t input_count, int32_t output_count,
    const char *const *int32_input_names, const int32_t *int32_input_lengths,
    int32_t int32_input_count, const char *const *state_names, const int32_t *state_channels,
    const int32_t *state_widths, int32_t state_count, char *error_message,
    uint32_t error_capacity) {
  if (model_path == NULL || feature_names == NULL || feature_channels == NULL
      || feature_widths == NULL || input_count < 0 || output_count <= 0 || int32_input_count < 0
      || (input_count == 0 && int32_input_count == 0) || state_count < 0
      || (int32_input_count > 0 && (int32_input_names == NULL || int32_input_lengths == NULL))
      || (state_count > 0
          && (state_names == NULL || state_channels == NULL || state_widths == NULL))) {
    astronomical_copy_error(error_message, error_capacity, @"invalid graph program arguments");
    return NULL;
  }
  @autoreleasepool {
    AstronomicalGraphProgram *program = [[AstronomicalGraphProgram alloc] init];
    NSError *error = nil;
    NSURL *model_url = astronomical_file_url_from_utf8(model_path, &error);
    if (model_url != nil
        && astronomical_graph_load_model(program, model_url, function_name, compute_units_code,
                                         &error)
               == 0) {
      program.inputs = astronomical_graph_features(feature_names, feature_channels, feature_widths,
                                                   0, input_count, &error);
      if (program.inputs != nil) {
        program.outputs = astronomical_graph_features(
            feature_names, feature_channels, feature_widths, input_count, output_count, &error);
      }
      if (program.outputs != nil) {
        program.int32Inputs = astronomical_graph_int32_inputs(
            int32_input_names, int32_input_lengths, int32_input_count, &error);
      }
      if (program.int32Inputs != nil) {
        program.states = astronomical_graph_state_specs(state_names, state_channels, state_widths,
                                                        state_count, &error);
      }
    }
    if (program.inputs == nil || program.outputs == nil || program.int32Inputs == nil
        || program.states == nil || astronomical_graph_check_interface(program, &error) != 0
        || astronomical_graph_bind_features(program, &error) != 0) {
      astronomical_copy_error(
          error_message, error_capacity,
          astronomical_full_error_description(error, @"failed to prepare the graph program"));
      return NULL;
    }
    return (__bridge_retained void *)program;
  }
}

void *astronomical_core_ml_graph_load(const char *model_path, int32_t compute_units_code,
                                      const char *const *feature_names,
                                      const int32_t *feature_channels,
                                      const int32_t *feature_widths, int32_t input_count,
                                      int32_t output_count, char *error_message,
                                      uint32_t error_capacity) {
  return astronomical_core_ml_graph_load_function(
      model_path, NULL, compute_units_code, feature_names, feature_channels, feature_widths,
      input_count, output_count, NULL, NULL, 0, NULL, NULL, NULL, 0, error_message, error_capacity);
}

static AstronomicalGraphFeature *astronomical_graph_feature_at(
    NSArray<AstronomicalGraphFeature *> *features, int32_t feature_index, uint64_t element_count) {
  if (feature_index < 0 || (NSUInteger)feature_index >= features.count) {
    return nil;
  }
  AstronomicalGraphFeature *feature = features[(NSUInteger)feature_index];
  uint64_t expected_count = (uint64_t)feature.channelCount * (uint64_t)feature.width;
  return expected_count == element_count ? feature : nil;
}

static AstronomicalGraphFeature *astronomical_graph_output_at(
    AstronomicalGraphProgram *program, int32_t output_index) {
  if (output_index < 0 || (NSUInteger)output_index >= program.outputs.count) {
    return nil;
  }
  return program.outputs[(NSUInteger)output_index];
}

int32_t astronomical_core_ml_graph_write_input(void *program_handle, int32_t input_index,
                                               const uint16_t *fp16_values,
                                               uint64_t element_count) {
  if (program_handle == NULL || fp16_values == NULL) {
    return -1;
  }
  AstronomicalGraphProgram *program = (__bridge AstronomicalGraphProgram *)program_handle;
  if (program.predictionInFlight) {
    return -1;
  }
  AstronomicalGraphFeature *input =
      astronomical_graph_feature_at(program.inputs, input_index, element_count);
  if (input == nil) {
    return -1;
  }
  return astronomical_copy_surface_rows(input.surface, (uint16_t *)fp16_values, input.channelCount,
                                        input.width, 1);
}

int32_t astronomical_core_ml_graph_read_output(const void *program_handle, int32_t output_index,
                                               uint16_t *fp16_values, uint64_t element_count) {
  if (program_handle == NULL || fp16_values == NULL) {
    return -1;
  }
  AstronomicalGraphProgram *program = (__bridge AstronomicalGraphProgram *)program_handle;
  if (program.predictionInFlight) {
    return -1;
  }
  AstronomicalGraphFeature *output =
      astronomical_graph_feature_at(program.outputs, output_index, element_count);
  if (output == nil) {
    return -1;
  }
  return astronomical_copy_surface_rows(output.surface, fp16_values, output.channelCount,
                                        output.width, 0);
}

int32_t astronomical_core_ml_graph_lock_output(const void *program_handle, int32_t output_index,
                                               const void **base_address,
                                               uint64_t *bytes_per_row) {
  if (program_handle == NULL || base_address == NULL || bytes_per_row == NULL) {
    return -1;
  }
  AstronomicalGraphProgram *program = (__bridge AstronomicalGraphProgram *)program_handle;
  if (program.predictionInFlight) {
    return -1;
  }
  AstronomicalGraphFeature *output = astronomical_graph_output_at(program, output_index);
  if (output == nil) {
    return -1;
  }
  if (CVPixelBufferLockBaseAddress(output.surface, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) {
    return -1;
  }
  *base_address = CVPixelBufferGetBaseAddress(output.surface);
  *bytes_per_row = (uint64_t)CVPixelBufferGetBytesPerRow(output.surface);
  return 0;
}

void astronomical_core_ml_graph_unlock_output(const void *program_handle, int32_t output_index) {
  if (program_handle == NULL) {
    return;
  }
  AstronomicalGraphProgram *program = (__bridge AstronomicalGraphProgram *)program_handle;
  AstronomicalGraphFeature *output = astronomical_graph_output_at(program, output_index);
  if (output == nil) {
    return;
  }
  CVPixelBufferUnlockBaseAddress(output.surface, kCVPixelBufferLock_ReadOnly);
}

int32_t astronomical_core_ml_graph_write_int32_input(void *program_handle,
                                                     int32_t int32_input_index,
                                                     const int32_t *int32_values,
                                                     uint64_t element_count) {
  if (program_handle == NULL || int32_values == NULL) {
    return -1;
  }
  AstronomicalGraphProgram *program = (__bridge AstronomicalGraphProgram *)program_handle;
  if (program.predictionInFlight || int32_input_index < 0
      || (NSUInteger)int32_input_index >= program.int32Inputs.count) {
    return -1;
  }
  AstronomicalGraphInt32Input *entry = program.int32Inputs[(NSUInteger)int32_input_index];
  if ((uint64_t)entry.length != element_count) {
    return -1;
  }
  __block int32_t copy_status = 0;
  [entry.array getMutableBytesWithHandler:^(void *mutable_bytes, NSInteger size,
                                            NSArray<NSNumber *> *strides) {
    (void)strides;
    size_t required_bytes = (size_t)element_count * sizeof(int32_t);
    if ((size_t)size < required_bytes) {
      copy_status = -1;
      return;
    }
    memcpy(mutable_bytes, int32_values, required_bytes);
  }];
  return copy_status;
}

int32_t astronomical_core_ml_graph_alias_input_to_output(void *consumer_handle,
                                                         int32_t consumer_input_index,
                                                         const void *producer_handle,
                                                         int32_t producer_output_index) {
  if (consumer_handle == NULL || producer_handle == NULL) {
    return -1;
  }
  AstronomicalGraphProgram *consumer = (__bridge AstronomicalGraphProgram *)consumer_handle;
  AstronomicalGraphProgram *producer = (__bridge AstronomicalGraphProgram *)producer_handle;
  if (consumer.predictionInFlight || producer.predictionInFlight || consumer_input_index < 0
      || (NSUInteger)consumer_input_index >= consumer.inputs.count || producer_output_index < 0
      || (NSUInteger)producer_output_index >= producer.outputs.count) {
    return -1;
  }
  AstronomicalGraphFeature *consumer_input = consumer.inputs[(NSUInteger)consumer_input_index];
  AstronomicalGraphFeature *producer_output = producer.outputs[(NSUInteger)producer_output_index];
  if (consumer_input.channelCount != producer_output.channelCount
      || consumer_input.width != producer_output.width) {
    return -1;
  }
  // Retain before release so aliasing a surface onto itself remains valid.
  CVPixelBufferRetain(producer_output.surface);
  CVPixelBufferRelease(consumer_input.surface);
  consumer_input.surface = producer_output.surface;
  consumer_input.surfaceArray = producer_output.surfaceArray;
  @autoreleasepool {
    NSError *error = nil;
    return astronomical_graph_bind_features(consumer, &error);
  }
}

int32_t astronomical_verify_output_backings(AstronomicalGraphProgram *program,
                                            id<MLFeatureProvider> prediction,
                                            NSError **error_out) {
  // Core ML may decline an output backing and hand back an array of its own;
  // reading the surface would then return the previous prediction's values.
  for (AstronomicalGraphFeature *output in program.outputs) {
    MLMultiArray *returned_array =
        [prediction featureValueForName:output.featureName].multiArrayValue;
    if (returned_array == nil || returned_array.pixelBuffer != output.surface) {
      *error_out = astronomical_bridge_error(
          [NSString stringWithFormat:@"Core ML did not write %@ into its surface",
                                     output.featureName]);
      return -1;
    }
  }
  return 0;
}

static int32_t astronomical_run_graph_prediction(AstronomicalGraphProgram *program,
                                                 uint64_t *elapsed_nanoseconds,
                                                 NSError **error_out) {
  uint64_t started_at = astronomical_monotonic_nanoseconds();
  id<MLFeatureProvider> prediction = [program.model predictionFromFeatures:program.inputFeatures
                                                                   options:program.predictionOptions
                                                                     error:error_out];
  *elapsed_nanoseconds = astronomical_monotonic_nanoseconds() - started_at;
  if (prediction == nil) {
    return -1;
  }
  return astronomical_verify_output_backings(program, prediction, error_out);
}

int32_t astronomical_core_ml_graph_predict(void *program_handle, uint64_t *elapsed_nanoseconds,
                                           char *error_message, uint32_t error_capacity) {
  if (program_handle == NULL || elapsed_nanoseconds == NULL) {
    astronomical_copy_error(error_message, error_capacity, @"invalid prediction arguments");
    return -1;
  }
  AstronomicalGraphProgram *program = (__bridge AstronomicalGraphProgram *)program_handle;
  if (program.predictionInFlight) {
    astronomical_copy_error(error_message, error_capacity, @"a prediction is already in flight");
    return -1;
  }
  @autoreleasepool {
    NSError *error = nil;
    if (astronomical_run_graph_prediction(program, elapsed_nanoseconds, &error) != 0) {
      astronomical_copy_error(
          error_message, error_capacity,
          astronomical_full_error_description(error, @"Core ML prediction failed"));
      return -1;
    }
    return 0;
  }
}

// Runs on the program's serial queue; dispatch_async_f takes a plain C function
// and a context pointer, so no block is needed here.
static void astronomical_run_asynchronous_graph_prediction(void *context) {
  AstronomicalGraphProgram *program = (__bridge AstronomicalGraphProgram *)context;
  @autoreleasepool {
    NSError *error = nil;
    uint64_t elapsed_nanoseconds = 0;
    program.asynchronousError = nil;
    program.asynchronousStatus =
        astronomical_run_graph_prediction(program, &elapsed_nanoseconds, &error);
    program.asynchronousElapsedNanoseconds = elapsed_nanoseconds;
    if (program.asynchronousStatus != 0) {
      program.asynchronousError = error.localizedDescription ?: @"Core ML prediction failed";
    }
  }
  dispatch_semaphore_signal(program.predictionFinished);
}

int32_t astronomical_core_ml_graph_begin_predict(void *program_handle) {
  if (program_handle == NULL) {
    return -1;
  }
  AstronomicalGraphProgram *program = (__bridge AstronomicalGraphProgram *)program_handle;
  if (program.predictionInFlight || program.predictionQueue == nil
      || program.predictionFinished == nil) {
    return -1;
  }
  program.predictionInFlight = 1;
  dispatch_async_f(program.predictionQueue, program_handle,
                   astronomical_run_asynchronous_graph_prediction);
  return 0;
}

// Returns 0 when the started prediction succeeded, -1 when it failed, and -2
// when it is still running after the timeout (it stays in flight).
int32_t astronomical_core_ml_graph_finish_predict(void *program_handle,
                                                  uint64_t timeout_nanoseconds,
                                                  uint64_t *elapsed_nanoseconds) {
  if (program_handle == NULL || elapsed_nanoseconds == NULL) {
    return -1;
  }
  AstronomicalGraphProgram *program = (__bridge AstronomicalGraphProgram *)program_handle;
  if (!program.predictionInFlight) {
    return -1;
  }
  // A timeout beyond the signed range means "wait without limit"; casting it
  // would wrap negative and time out immediately.
  dispatch_time_t deadline = timeout_nanoseconds > (uint64_t)INT64_MAX
                                 ? DISPATCH_TIME_FOREVER
                                 : dispatch_time(DISPATCH_TIME_NOW, (int64_t)timeout_nanoseconds);
  if (dispatch_semaphore_wait(program.predictionFinished, deadline) != 0) {
    return -2;
  }
  program.predictionInFlight = 0;
  *elapsed_nanoseconds = program.asynchronousElapsedNanoseconds;
  return program.asynchronousStatus;
}

void astronomical_core_ml_graph_copy_asynchronous_error(const void *program_handle,
                                                        char *error_buffer,
                                                        uint32_t error_capacity) {
  if (program_handle == NULL || error_buffer == NULL || error_capacity == 0) {
    return;
  }
  AstronomicalGraphProgram *program = (__bridge AstronomicalGraphProgram *)program_handle;
  astronomical_copy_error(error_buffer, error_capacity,
                          program.asynchronousError ?: @"Core ML prediction failed");
}

int32_t astronomical_core_ml_graph_compiled_model_path(const void *program_handle,
                                                       char *path_buffer, uint32_t path_capacity) {
  if (program_handle == NULL || path_buffer == NULL || path_capacity == 0) {
    return -1;
  }
  AstronomicalGraphProgram *program = (__bridge AstronomicalGraphProgram *)program_handle;
  if (program.compiledModelUrl == nil) {
    return -1;
  }
  const char *compiled_path = program.compiledModelUrl.fileSystemRepresentation;
  if (compiled_path == NULL || strlen(compiled_path) >= path_capacity) {
    return -1;
  }
  strlcpy(path_buffer, compiled_path, path_capacity);
  return 0;
}

void astronomical_core_ml_graph_discard_compiled_model(void *program_handle) {
  if (program_handle == NULL) {
    return;
  }
  @autoreleasepool {
    AstronomicalGraphProgram *program = (__bridge AstronomicalGraphProgram *)program_handle;
    if (program.compiledModelUrl == nil) {
      return;
    }
    [[NSFileManager defaultManager] removeItemAtURL:program.compiledModelUrl error:nil];
    program.compiledModelUrl = nil;
  }
}

double astronomical_core_ml_graph_compile_seconds(const void *program_handle) {
  return program_handle == NULL
             ? 0.0
             : ((__bridge AstronomicalGraphProgram *)program_handle).compileSeconds;
}

double astronomical_core_ml_graph_model_load_seconds(const void *program_handle) {
  return program_handle == NULL
             ? 0.0
             : ((__bridge AstronomicalGraphProgram *)program_handle).modelLoadSeconds;
}

void astronomical_core_ml_graph_release(void *program_handle) {
  if (program_handle == NULL) {
    return;
  }
  // Balances the retain in astronomical_core_ml_graph_load; ARC frees the
  // program, its features and their surfaces here.
  CFRelease(program_handle);
}
