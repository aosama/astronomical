// Shared Objective-C types and helpers used across the Core ML graph bridge
// translation units (`core_ml_graph_bridge.m` and `core_ml_state_and_placement.m`).

#import "core_ml_common.h"

#import <stdint.h>

@interface AstronomicalGraphFeature : NSObject
@property(nonatomic, copy) NSString *featureName;
@property(nonatomic) int32_t channelCount;
@property(nonatomic) int32_t width;
@property(nonatomic) CVPixelBufferRef surface;
@property(nonatomic, strong) MLMultiArray *surfaceArray;
@end

@interface AstronomicalGraphInt32Input : NSObject
@property(nonatomic, copy) NSString *featureName;
@property(nonatomic) int32_t length;
@property(nonatomic, strong) MLMultiArray *array;
@end

@interface AstronomicalGraphStateSpec : NSObject
@property(nonatomic, copy) NSString *stateName;
@property(nonatomic) int32_t channelCount;
@property(nonatomic) int32_t width;
@end

@interface AstronomicalGraphProgram : NSObject
@property(nonatomic, strong) MLModel *model;
@property(nonatomic, strong) MLModelConfiguration *configuration;
@property(nonatomic, copy) NSString *functionName;
// Set only when this program compiled a package itself, so the copy is removed
// with it; an `.mlmodelc` handed in belongs to the caller.
@property(nonatomic, strong) NSURL *compiledModelUrl;
// The compiled model actually loaded, which the compute plan reads again.
@property(nonatomic, strong) NSURL *loadedModelUrl;
@property(nonatomic, strong) NSArray<AstronomicalGraphFeature *> *inputs;
@property(nonatomic, strong) NSArray<AstronomicalGraphInt32Input *> *int32Inputs;
@property(nonatomic, strong) NSArray<AstronomicalGraphStateSpec *> *states;
@property(nonatomic, strong) NSArray<AstronomicalGraphFeature *> *outputs;
@property(nonatomic, strong) id<MLFeatureProvider> inputFeatures;
@property(nonatomic, strong) MLPredictionOptions *predictionOptions;
@property(nonatomic) double compileSeconds;
@property(nonatomic) double modelLoadSeconds;
// Asynchronous prediction: one serial queue per program, so a started
// prediction runs off the caller's thread while the caller drives MLX.
@property(nonatomic, strong) dispatch_queue_t predictionQueue;
@property(nonatomic, strong) dispatch_semaphore_t predictionFinished;
@property(nonatomic) int32_t predictionInFlight;
// Written on the prediction queue before signaling predictionFinished and read
// only after waiting on that semaphore, so accesses never overlap.
@property(nonatomic, copy) NSString *asynchronousError;
@property(nonatomic) int32_t asynchronousStatus;
@property(nonatomic) uint64_t asynchronousElapsedNanoseconds;
@end

int32_t astronomical_verify_output_backings(AstronomicalGraphProgram *program,
                                            id<MLFeatureProvider> prediction,
                                            NSError **error_out);
