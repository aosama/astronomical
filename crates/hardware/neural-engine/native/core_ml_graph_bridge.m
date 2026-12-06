// Core ML bridge for programs with many named inputs and outputs (issue #2900).
//
// Unlike the projection bridge, this one has no in-flight guard: it offers no
// asynchronous prediction, and the Rust owner takes `&mut self` for every call,
// so two calls on one program can never overlap.
//
// The projection bridge in core_ml_bridge.m serves a program with one
// `activations` input and one `projected` output. A whole decoder layer needs
// more: the hidden states, its recurrent state, its key/value store and a mask
// come in, and the new hidden states and new state go out. Every feature here
// is still an fp16 [1, channels, 1, width] tensor on its own IOSurface, the
// layout the Neural Engine reads and writes without a conversion.
//
// The program is an Objective-C object handed to Rust as a retained opaque
// pointer, so ARC owns the model, its surfaces' wrappers and the feature
// dictionaries; only the CVPixelBuffers need releasing by hand.

#import "core_ml_common.h"

#import <stdint.h>
#import <string.h>

@interface AstronomicalGraphFeature : NSObject
@property(nonatomic, copy) NSString *featureName;
@property(nonatomic) int32_t channelCount;
@property(nonatomic) int32_t width;
@property(nonatomic) CVPixelBufferRef surface;
@property(nonatomic, strong) MLMultiArray *surfaceArray;
@end

@implementation AstronomicalGraphFeature
- (void)dealloc {
  CVPixelBufferRelease(_surface);
}
@end

@interface AstronomicalGraphProgram : NSObject
@property(nonatomic, strong) MLModel *model;
@property(nonatomic, strong) MLModelConfiguration *configuration;
// Set only when this program compiled a package itself, so the copy is removed
// with it; an `.mlmodelc` handed in belongs to the caller.
@property(nonatomic, strong) NSURL *compiledModelUrl;
// The compiled model actually loaded, which the compute plan reads again.
@property(nonatomic, strong) NSURL *loadedModelUrl;
@property(nonatomic, strong) NSArray<AstronomicalGraphFeature *> *inputs;
@property(nonatomic, strong) NSArray<AstronomicalGraphFeature *> *outputs;
@property(nonatomic, strong) id<MLFeatureProvider> inputFeatures;
@property(nonatomic, strong) MLPredictionOptions *predictionOptions;
@property(nonatomic) double compileSeconds;
@property(nonatomic) double modelLoadSeconds;
@end

@implementation AstronomicalGraphProgram
- (void)dealloc {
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

static int32_t astronomical_graph_check_interface(AstronomicalGraphProgram *program,
                                                  NSError **error_out) {
  MLModelDescription *model_description = program.model.modelDescription;
  if (model_description.inputDescriptionsByName.count != program.inputs.count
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
  for (AstronomicalGraphFeature *output in program.outputs) {
    if (!astronomical_graph_feature_matches(
            model_description.outputDescriptionsByName[output.featureName], output)) {
      *error_out = astronomical_bridge_error(
          [NSString stringWithFormat:@"the model has no fp16 output %@ of the given shape",
                                     output.featureName]);
      return -1;
    }
  }
  return 0;
}

static int32_t astronomical_graph_bind_features(AstronomicalGraphProgram *program,
                                                NSError **error_out) {
  NSMutableDictionary<NSString *, id> *input_arrays = [NSMutableDictionary dictionary];
  for (AstronomicalGraphFeature *input in program.inputs) {
    input_arrays[input.featureName] = input.surfaceArray;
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
                                             int32_t compute_units_code, NSError **error_out) {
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
  CFAbsoluteTime load_started_at = CFAbsoluteTimeGetCurrent();
  program.model = [MLModel modelWithContentsOfURL:compiled_url
                                    configuration:program.configuration
                                            error:error_out];
  program.modelLoadSeconds = CFAbsoluteTimeGetCurrent() - load_started_at;
  return program.model == nil ? -1 : 0;
}

void *astronomical_core_ml_graph_load(const char *model_path, int32_t compute_units_code,
                                      const char *const *feature_names,
                                      const int32_t *feature_channels,
                                      const int32_t *feature_widths, int32_t input_count,
                                      int32_t output_count, char *error_message,
                                      uint32_t error_capacity) {
  if (model_path == NULL || feature_names == NULL || feature_channels == NULL
      || feature_widths == NULL || input_count <= 0 || output_count <= 0) {
    astronomical_copy_error(error_message, error_capacity, @"invalid graph program arguments");
    return NULL;
  }
  @autoreleasepool {
    AstronomicalGraphProgram *program = [[AstronomicalGraphProgram alloc] init];
    NSError *error = nil;
    NSURL *model_url = astronomical_file_url_from_utf8(model_path, &error);
    if (model_url != nil
        && astronomical_graph_load_model(program, model_url, compute_units_code, &error) == 0) {
      program.inputs = astronomical_graph_features(feature_names, feature_channels, feature_widths,
                                                   0, input_count, &error);
      if (program.inputs != nil) {
        program.outputs = astronomical_graph_features(
            feature_names, feature_channels, feature_widths, input_count, output_count, &error);
      }
    }
    if (program.inputs == nil || program.outputs == nil
        || astronomical_graph_check_interface(program, &error) != 0
        || astronomical_graph_bind_features(program, &error) != 0) {
      astronomical_copy_error(error_message, error_capacity,
                              error.localizedDescription ?: @"failed to prepare the graph program");
      return NULL;
    }
    return (__bridge_retained void *)program;
  }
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

int32_t astronomical_core_ml_graph_write_input(void *program_handle, int32_t input_index,
                                               const uint16_t *fp16_values,
                                               uint64_t element_count) {
  if (program_handle == NULL || fp16_values == NULL) {
    return -1;
  }
  AstronomicalGraphProgram *program = (__bridge AstronomicalGraphProgram *)program_handle;
  AstronomicalGraphFeature *input =
      astronomical_graph_feature_at(program.inputs, input_index, element_count);
  if (input == nil) {
    return -1;
  }
  return astronomical_copy_surface_rows(input.surface, (uint16_t *)fp16_values, input.channelCount,
                                        input.width, 1);
}

int32_t astronomical_core_ml_graph_read_output(void *program_handle, int32_t output_index,
                                               uint16_t *fp16_values, uint64_t element_count) {
  if (program_handle == NULL || fp16_values == NULL) {
    return -1;
  }
  AstronomicalGraphProgram *program = (__bridge AstronomicalGraphProgram *)program_handle;
  AstronomicalGraphFeature *output =
      astronomical_graph_feature_at(program.outputs, output_index, element_count);
  if (output == nil) {
    return -1;
  }
  return astronomical_copy_surface_rows(output.surface, fp16_values, output.channelCount,
                                        output.width, 0);
}

int32_t astronomical_core_ml_graph_predict(void *program_handle, uint64_t *elapsed_nanoseconds,
                                           char *error_message, uint32_t error_capacity) {
  if (program_handle == NULL || elapsed_nanoseconds == NULL) {
    astronomical_copy_error(error_message, error_capacity, @"invalid prediction arguments");
    return -1;
  }
  @autoreleasepool {
    AstronomicalGraphProgram *program = (__bridge AstronomicalGraphProgram *)program_handle;
    NSError *error = nil;
    uint64_t started_at = astronomical_monotonic_nanoseconds();
    id<MLFeatureProvider> prediction = [program.model predictionFromFeatures:program.inputFeatures
                                                                     options:program.predictionOptions
                                                                       error:&error];
    *elapsed_nanoseconds = astronomical_monotonic_nanoseconds() - started_at;
    if (prediction == nil) {
      astronomical_copy_error(error_message, error_capacity,
                              error.localizedDescription ?: @"Core ML prediction failed");
      return -1;
    }
    // Core ML may decline an output backing and hand back an array of its own;
    // reading the surface would then return the previous prediction's values.
    for (AstronomicalGraphFeature *output in program.outputs) {
      MLMultiArray *returned_array =
          [prediction featureValueForName:output.featureName].multiArrayValue;
      if (returned_array.pixelBuffer != output.surface) {
        astronomical_copy_error(
            error_message, error_capacity,
            [NSString stringWithFormat:@"Core ML did not write %@ into its surface",
                                       output.featureName]);
        return -1;
      }
    }
    return 0;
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
// "<preferred device>\t<neural engine supported 0|1>\t<cost>\t<operator>\t<output>".
// Whether the Neural Engine could run an operation is reported apart from where
// Core ML put it, because Core ML also keeps work the Neural Engine supports on
// the CPU when it judges the program too small to be worth the trip.
// `const` and `constexpr_*` operations report no usage and are left out, as
// they hold weights rather than run.
// Returns nil when the plan has no ML Program `main`, which must not read as a
// report with nothing off the Neural Engine.
API_AVAILABLE(macos(14.4))
static NSString *astronomical_graph_placement_lines(MLComputePlan *plan) {
  MLModelStructureProgramFunction *function = plan.modelStructure.program.functions[@"main"];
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
    for (id<MLComputeDeviceProtocol> device in usage.supportedComputeDevices) {
      neural_engine_supported |=
          astronomical_placement_of_device(device) == ASTRONOMICAL_PLACEMENT_NEURAL_ENGINE;
    }
    [report appendFormat:@"%s\t%d\t%.6f\t%@\t%@\n",
                         astronomical_placement_label(
                             astronomical_placement_of_device(usage.preferredComputeDevice)),
                         neural_engine_supported, cost == nil ? 0.0 : cost.weight,
                         operation.operatorName, output_name];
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
      NSString *placement_lines = astronomical_graph_placement_lines(plan);
      if (placement_lines == nil) {
        astronomical_copy_error(report, report_capacity,
                                @"the compute plan has no ML Program main function");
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

double astronomical_core_ml_graph_compile_seconds(void *program_handle) {
  return program_handle == NULL
             ? 0.0
             : ((__bridge AstronomicalGraphProgram *)program_handle).compileSeconds;
}

double astronomical_core_ml_graph_model_load_seconds(void *program_handle) {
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
