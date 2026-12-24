// Objective-C Metal bridge for the optional hybrid 2-bit ternary tied LM head
// (issue #3481). Compiles `metal_ternary_lm_head.metal` once at load, uploads
// the 2-bit packed ternary vocabulary into shared Apple Silicon unified memory,
// and dispatches one SIMD-group GEMV per token (~0.5-0.8 ms for 248K vocab).

#import "metal_ternary_lm_head.h"
#import "core_ml_common.h"

#import <Metal/Metal.h>
#import <string.h>

typedef struct {
  uint32_t row_count;
  uint32_t hidden_channels;
  uint32_t words_per_row;
  uint32_t blocks_per_row;
  uint32_t quads_per_block;
} AstronomicalMetalLmHeadParams;

@interface AstronomicalMetalLmHead : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLCommandQueue> commandQueue;
@property(nonatomic, strong) id<MTLComputePipelineState> pipeline;
@property(nonatomic, strong) id<MTLBuffer> packedCodesBuffer;
@property(nonatomic, strong) id<MTLBuffer> fp16ScalesBuffer;
@property(nonatomic, strong) id<MTLBuffer> fp16BiasesBuffer;
@property(nonatomic, strong) id<MTLBuffer> rotatedHiddenBuffer;
@property(nonatomic, strong) id<MTLBuffer> quadSumsBuffer;
@property(nonatomic, strong) id<MTLBuffer> logitsFp16Buffer;
@property(nonatomic) AstronomicalMetalLmHeadParams params;
@end

@implementation AstronomicalMetalLmHead
@end

static id<MTLComputePipelineState> astronomical_compile_lm_head_pipeline(id<MTLDevice> device,
                                                                         const char *shader_source,
                                                                         NSError **error_out) {
  NSString *source = [NSString stringWithUTF8String:shader_source];
  if (source == nil) {
    *error_out = astronomical_bridge_error(@"Metal LM head shader source is not valid UTF-8");
    return nil;
  }
  MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
  id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:error_out];
  if (library == nil) {
    return nil;
  }
  id<MTLFunction> function = [library newFunctionWithName:@"astro_ane_ternary_lm_head_fp16"];
  if (function == nil) {
    *error_out = astronomical_bridge_error(
        @"Metal LM head library does not define astro_ane_ternary_lm_head_fp16");
    return nil;
  }
  MTLComputePipelineDescriptor *descriptor = [[MTLComputePipelineDescriptor alloc] init];
  descriptor.computeFunction = function;
  descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
  return [device newComputePipelineStateWithDescriptor:descriptor
                                               options:MTLPipelineOptionNone
                                            reflection:nil
                                                 error:error_out];
}

void *astronomical_metal_lm_head_create(const char *shader_source, uint32_t row_count,
                                        uint32_t hidden_channels, uint32_t block_input_columns,
                                        const uint32_t *packed_codes, uint64_t packed_word_count,
                                        const uint16_t *fp16_scales, const uint16_t *fp16_biases,
                                        uint64_t block_count, char *error_message,
                                        uint32_t error_capacity) {
  @autoreleasepool {
    if (shader_source == NULL || packed_codes == NULL || fp16_scales == NULL ||
        fp16_biases == NULL) {
      astronomical_copy_error(error_message, error_capacity,
                              @"Metal LM head received a null buffer pointer");
      return NULL;
    }
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
      astronomical_copy_error(error_message, error_capacity,
                              @"No Metal GPU device is available on this host");
      return NULL;
    }
    NSError *error = nil;
    id<MTLComputePipelineState> pipeline =
        astronomical_compile_lm_head_pipeline(device, shader_source, &error);
    if (pipeline == nil) {
      astronomical_copy_error(
          error_message, error_capacity,
          astronomical_full_error_description(error, @"failed to compile Metal LM head pipeline"));
      return NULL;
    }
    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (queue == nil) {
      astronomical_copy_error(error_message, error_capacity,
                              @"failed to allocate Metal command queue");
      return NULL;
    }

    // Use MTLResourceStorageModeShared so CPU and Apple GPU share unified
    // memory without host-to-device blits; `newBufferWithBytes` guarantees
    // Metal alignment without requiring custom page-aligned Rust allocations.
    const MTLResourceOptions shared = MTLResourceStorageModeShared;
    id<MTLBuffer> codesBuf = [device newBufferWithBytes:packed_codes
                                                 length:(NSUInteger)(packed_word_count * 4ULL)
                                                options:shared];
    id<MTLBuffer> scalesBuf = [device newBufferWithBytes:fp16_scales
                                                  length:(NSUInteger)(block_count * 2ULL)
                                                 options:shared];
    id<MTLBuffer> biasesBuf = [device newBufferWithBytes:fp16_biases
                                                  length:(NSUInteger)(block_count * 2ULL)
                                                 options:shared];
    id<MTLBuffer> hiddenBuf = [device newBufferWithLength:(NSUInteger)(hidden_channels * 4ULL)
                                                  options:shared];
    id<MTLBuffer> quadSumsBuf =
        [device newBufferWithLength:(NSUInteger)((hidden_channels / 64u) * 4ULL) options:shared];
    id<MTLBuffer> logitsBuf = [device newBufferWithLength:(NSUInteger)(row_count * 2ULL)
                                                  options:shared];
    if (codesBuf == nil || scalesBuf == nil || biasesBuf == nil || hiddenBuf == nil ||
        quadSumsBuf == nil || logitsBuf == nil) {
      astronomical_copy_error(error_message, error_capacity,
                              @"failed to allocate Metal shared buffers for ternary LM head");
      return NULL;
    }

    AstronomicalMetalLmHead *head = [[AstronomicalMetalLmHead alloc] init];
    head.device = device;
    head.commandQueue = queue;
    head.pipeline = pipeline;
    head.packedCodesBuffer = codesBuf;
    head.fp16ScalesBuffer = scalesBuf;
    head.fp16BiasesBuffer = biasesBuf;
    head.rotatedHiddenBuffer = hiddenBuf;
    head.quadSumsBuffer = quadSumsBuf;
    head.logitsFp16Buffer = logitsBuf;
    AstronomicalMetalLmHeadParams params = {
        .row_count = row_count,
        .hidden_channels = hidden_channels,
        .words_per_row = hidden_channels / 16u,
        .blocks_per_row = hidden_channels / block_input_columns,
        .quads_per_block = block_input_columns / 64u,
    };
    head.params = params;
    return (__bridge_retained void *)head;
  }
}

int32_t astronomical_metal_lm_head_run(void *handle, const float *rotated_hidden_pairs_f32,
                                       uint32_t hidden_channels, const float *quad_x_sums_f32,
                                       uint32_t quad_count, char *error_message,
                                       uint32_t error_capacity) {
  @autoreleasepool {
    if (handle == NULL || rotated_hidden_pairs_f32 == NULL || quad_x_sums_f32 == NULL) {
      astronomical_copy_error(error_message, error_capacity,
                              @"Metal LM head run received null pointer");
      return -1;
    }
    AstronomicalMetalLmHead *head = (__bridge AstronomicalMetalLmHead *)handle;
    if (hidden_channels != head.params.hidden_channels || quad_count != hidden_channels / 64u) {
      astronomical_copy_error(error_message, error_capacity,
                              @"Metal LM head hidden_channels mismatch");
      return -1;
    }
    memcpy(head.rotatedHiddenBuffer.contents, rotated_hidden_pairs_f32,
           (size_t)hidden_channels * sizeof(float));
    memcpy(head.quadSumsBuffer.contents, quad_x_sums_f32, (size_t)quad_count * sizeof(float));

    id<MTLCommandBuffer> commandBuffer = [head.commandQueue commandBuffer];
    if (commandBuffer == nil) {
      astronomical_copy_error(error_message, error_capacity,
                              @"failed to create Metal command buffer");
      return -1;
    }
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    if (encoder == nil) {
      astronomical_copy_error(error_message, error_capacity,
                              @"failed to create Metal compute command encoder");
      return -1;
    }
    AstronomicalMetalLmHeadParams params = head.params;
    [encoder setComputePipelineState:head.pipeline];
    [encoder setBuffer:head.packedCodesBuffer offset:0 atIndex:0];
    [encoder setBuffer:head.fp16ScalesBuffer offset:0 atIndex:1];
    [encoder setBuffer:head.fp16BiasesBuffer offset:0 atIndex:2];
    [encoder setBuffer:head.rotatedHiddenBuffer offset:0 atIndex:3];
    [encoder setBuffer:head.quadSumsBuffer offset:0 atIndex:4];
    [encoder setBuffer:head.logitsFp16Buffer offset:0 atIndex:5];
    [encoder setBytes:&params length:sizeof(params) atIndex:6];

    const NSUInteger threadsPerGroup = 256; // 8 SIMD groups * 4 rows = 32 rows/group
    const NSUInteger rowsPerGroup = 32;
    const NSUInteger groupCount = ((NSUInteger)params.row_count + rowsPerGroup - 1) / rowsPerGroup;
    [encoder dispatchThreadgroups:MTLSizeMake(groupCount, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threadsPerGroup, 1, 1)];
    [encoder endEncoding];
    [commandBuffer commit];
    [commandBuffer waitUntilCompleted];
    if (commandBuffer.status == MTLCommandBufferStatusError) {
      astronomical_copy_error(
          error_message, error_capacity,
          astronomical_full_error_description(commandBuffer.error,
                                              @"Metal LM head command buffer failed"));
      return -1;
    }
    return 0;
  }
}

const uint16_t *astronomical_metal_lm_head_logits_fp16(const void *handle) {
  if (handle == NULL) {
    return NULL;
  }
  AstronomicalMetalLmHead *head = (__bridge AstronomicalMetalLmHead *)handle;
  return (const uint16_t *)head.logitsFp16Buffer.contents;
}

void astronomical_metal_lm_head_release(void *handle) {
  if (handle != NULL) {
    @autoreleasepool {
      AstronomicalMetalLmHead *head = (__bridge_transfer AstronomicalMetalLmHead *)handle;
      (void)head;
    }
  }
}
