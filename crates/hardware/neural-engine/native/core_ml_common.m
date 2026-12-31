// Shared Core ML bridge helpers and standalone utilities; see core_ml_common.h.
//
// Apple exposes model compilation and compute-plan loading only through
// completion handlers, so those two calls use a block plus a semaphore to
// present a synchronous C function. No other blocks are used.

#import "core_ml_common.h"

#import <string.h>
#import <time.h>

// Compiling one program, or building its compute plan for a large 4B/9B 128K
// multi-bank chunk under parallel specialization, can take slightly over a
// minute; three minutes catches real hangs without timing out valid plans.
static const int64_t ASTRONOMICAL_NATIVE_WAIT_SECONDS = 180;

uint64_t astronomical_monotonic_nanoseconds(void) {
  return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

void astronomical_copy_error(char *error_message, uint32_t capacity, NSString *message) {
  if (error_message == NULL || capacity == 0) {
    return;
  }
  const char *utf8_message = message.UTF8String ?: "Core ML bridge failed";
  strncpy(error_message, utf8_message, capacity - 1);
  error_message[capacity - 1] = '\0';
}

NSString *astronomical_full_error_description(NSError *error, NSString *fallback) {
  if (error == nil) {
    return fallback;
  }
  NSMutableString *full = [NSMutableString stringWithString:error.localizedDescription ?: fallback];
  NSError *underlying = error.userInfo[NSUnderlyingErrorKey];
  while (underlying != nil) {
    if (underlying.localizedDescription != nil) {
      [full appendFormat:@" | %@", underlying.localizedDescription];
    }
    underlying = underlying.userInfo[NSUnderlyingErrorKey];
  }
  return full;
}

NSError *astronomical_bridge_error(NSString *description) {
  return [NSError errorWithDomain:@"AstronomicalCoreMl"
                             code:1
                         userInfo:@{NSLocalizedDescriptionKey : description}];
}

// Guards NSString/NSURL construction so a null, empty, or invalid UTF-8 C path
// becomes a typed NSError instead of raising an uncaught NSInvalidArgumentException.
NSURL *astronomical_file_url_from_utf8(const char *path, NSError **error_out) {
  if (path == NULL || path[0] == '\0') {
    if (error_out != NULL) {
      *error_out = astronomical_bridge_error(@"model path is empty or null");
    }
    return nil;
  }
  NSString *path_string = [NSString stringWithUTF8String:path];
  if (path_string == nil) {
    if (error_out != NULL) {
      *error_out = astronomical_bridge_error(@"model path is not valid UTF-8");
    }
    return nil;
  }
  return [NSURL fileURLWithPath:path_string];
}

int32_t astronomical_placement_of_device(id<MLComputeDeviceProtocol> device) {
  if ([(id)device isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
    return ASTRONOMICAL_PLACEMENT_NEURAL_ENGINE;
  }
  if ([(id)device isKindOfClass:[MLGPUComputeDevice class]]) {
    return ASTRONOMICAL_PLACEMENT_GPU;
  }
  if ([(id)device isKindOfClass:[MLCPUComputeDevice class]]) {
    return ASTRONOMICAL_PLACEMENT_CPU;
  }
  return ASTRONOMICAL_PLACEMENT_UNKNOWN;
}

MLComputeUnits astronomical_compute_units(int32_t compute_units_code) {
  switch (compute_units_code) {
    case 0:
      return MLComputeUnitsCPUOnly;
    case 1:
      return MLComputeUnitsCPUAndGPU;
    case 2:
      return MLComputeUnitsCPUAndNeuralEngine;
    default:
      return MLComputeUnitsAll;
  }
}

NSURL *astronomical_compile_model(NSURL *model_url, NSError **error_out) {
  dispatch_semaphore_t completion = dispatch_semaphore_create(0);
  __block NSURL *compiled_url = nil;
  __block NSError *compile_error = nil;
  [MLModel compileModelAtURL:model_url
           completionHandler:^(NSURL *_Nullable compiled_model_url, NSError *_Nullable error) {
             compiled_url = compiled_model_url;
             compile_error = error;
             dispatch_semaphore_signal(completion);
           }];
  long timed_out = dispatch_semaphore_wait(
      completion, dispatch_time(DISPATCH_TIME_NOW, ASTRONOMICAL_NATIVE_WAIT_SECONDS * NSEC_PER_SEC));
  if (timed_out != 0) {
    *error_out = astronomical_bridge_error(@"model compilation timed out");
    return nil;
  }
  *error_out = compile_error;
  return compiled_url;
}

API_AVAILABLE(macos(14.4))
MLComputePlan *astronomical_load_compute_plan(NSURL *compiled_url,
                                              MLModelConfiguration *configuration,
                                              NSError **error_out) {
  dispatch_semaphore_t completion = dispatch_semaphore_create(0);
  __block MLComputePlan *loaded_plan = nil;
  __block NSError *plan_error = nil;
  [MLComputePlan loadContentsOfURL:compiled_url
                     configuration:configuration
                 completionHandler:^(MLComputePlan *_Nullable plan, NSError *_Nullable error) {
                   plan_error = error;
                   loaded_plan = plan;
                   dispatch_semaphore_signal(completion);
                 }];
  long timed_out = dispatch_semaphore_wait(
      completion, dispatch_time(DISPATCH_TIME_NOW, ASTRONOMICAL_NATIVE_WAIT_SECONDS * NSEC_PER_SEC));
  // The model itself has already loaded by now, so the reason names the plan:
  // without it a caller's log cannot tell a failed placement check from a
  // failed load.
  if (timed_out != 0) {
    *error_out = astronomical_bridge_error(@"the compute plan timed out");
    return nil;
  }
  if (loaded_plan == nil) {
    *error_out = plan_error ?: astronomical_bridge_error(@"the compute plan gave no plan and no error");
  }
  return loaded_plan;
}

CVPixelBufferRef astronomical_create_fp16_surface(int32_t row_count, int32_t column_count) {
  NSDictionary *attributes = @{(NSString *)kCVPixelBufferIOSurfacePropertiesKey : @{}};
  CVPixelBufferRef pixel_buffer = NULL;
  CVReturn status = CVPixelBufferCreate(kCFAllocatorDefault, (size_t)column_count, (size_t)row_count,
                                        kCVPixelFormatType_OneComponent16Half,
                                        (__bridge CFDictionaryRef)attributes, &pixel_buffer);
  return status == kCVReturnSuccess ? pixel_buffer : NULL;
}

MLMultiArray *astronomical_channels_by_tokens_array(CVPixelBufferRef pixel_buffer,
                                                    int32_t channel_count, int32_t token_count) {
  // Shape [batch 1, channels, height 1, tokens]: the pixel buffer's rows are
  // channels and its columns are tokens, exactly the 1x1-convolution layout.
  return [[MLMultiArray alloc] initWithPixelBuffer:pixel_buffer
                                             shape:@[ @1, @(channel_count), @1, @(token_count) ]];
}

int32_t astronomical_copy_surface_rows(CVPixelBufferRef pixel_buffer, uint16_t *host_values,
                                       int32_t row_count, int32_t column_count,
                                       int32_t copy_into_surface) {
  CVPixelBufferLockFlags lock_flags = copy_into_surface ? 0 : kCVPixelBufferLock_ReadOnly;
  if (CVPixelBufferLockBaseAddress(pixel_buffer, lock_flags) != kCVReturnSuccess) {
    return -1;
  }
  uint8_t *surface_base = CVPixelBufferGetBaseAddress(pixel_buffer);
  // Rows are padded to the surface's alignment, so each row is copied on its
  // own instead of as one contiguous block.
  size_t surface_row_bytes = CVPixelBufferGetBytesPerRow(pixel_buffer);
  size_t host_row_bytes = (size_t)column_count * sizeof(uint16_t);
  if (surface_row_bytes == host_row_bytes) {
    // When width aligns to the IOSurface stride (true for every multiple-of-32
    // fp16 tile such as T=512, 1024, 2048), copy the whole surface in one shot
    // instead of looping across thousands of channels (#3661).
    size_t total_bytes = (size_t)row_count * host_row_bytes;
    if (copy_into_surface) {
      memcpy(surface_base, host_values, total_bytes);
    } else {
      memcpy(host_values, surface_base, total_bytes);
    }
  } else {
    for (int32_t row_index = 0; row_index < row_count; row_index++) {
      uint8_t *surface_row = surface_base + (size_t)row_index * surface_row_bytes;
      uint16_t *host_row = host_values + (size_t)row_index * (size_t)column_count;
      if (copy_into_surface) {
        memcpy(surface_row, host_row, host_row_bytes);
      } else {
        memcpy(host_row, surface_row, host_row_bytes);
      }
    }
  }
  CVPixelBufferUnlockBaseAddress(pixel_buffer, lock_flags);
  return 0;
}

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
