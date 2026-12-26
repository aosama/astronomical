// Weak-linked macOS 27+ Swift bridge to Apple's public `CoreAI.framework`
// (issue #3544).
//
// Compiled with `-target <arch>-apple-macosx14.0` and `@_weakLinked import CoreAI`
// so Astronomical keeps a single macOS 14.0+ deployment target while unlocking
// ahead-of-time `.aimodelc` loading, persistent `AIModelCache` specialization,
// `AIModel.bookmarkData` resolution, and `InferenceFunction` execution on
// macOS 27+.

import Darwin
import Dispatch
import Foundation
@_weakLinked import CoreAI

private func writeError(_ message: String, to buffer: UnsafeMutablePointer<CChar>?, capacity: UInt32) {
    guard let buffer, capacity > 0 else { return }
    let maxBytes = Int(capacity) - 1
    message.withCString { source in
        _ = strncpy(buffer, source, maxBytes)
    }
    buffer[maxBytes] = 0
}

private func writeSizedJson(
    _ jsonObject: Any,
    to outBuffer: UnsafeMutablePointer<CChar>?,
    capacity: UInt32,
    neededLengthOut: UnsafeMutablePointer<UInt64>?
) -> Int32 {
    guard JSONSerialization.isValidJSONObject(jsonObject),
          let data = try? JSONSerialization.data(withJSONObject: jsonObject, options: [.sortedKeys])
    else {
        neededLengthOut?.pointee = 0
        return -1
    }
    let requiredBytes = UInt64(data.count + 1)
    neededLengthOut?.pointee = requiredBytes
    guard let outBuffer, UInt64(capacity) >= requiredBytes else {
        return -2
    }
    data.withUnsafeBytes { rawBytes in
        if let base = rawBytes.baseAddress, data.count > 0 {
            memcpy(outBuffer, base, data.count)
        }
    }
    outBuffer[data.count] = 0
    return 0
}

private func runBlockingAsync<T: Sendable>(_ operation: @Sendable @escaping () async throws -> T) throws -> T {
    let semaphore = DispatchSemaphore(value: 0)
    nonisolated(unsafe) var outcome: Result<T, any Error>?
    Task.detached {
        do {
            let value = try await operation()
            outcome = .success(value)
        } catch {
            outcome = .failure(error)
        }
        semaphore.signal()
    }
    semaphore.wait()
    return try outcome!.get()
}

private func isCoreAiFrameworkLoaded() -> Bool {
    if #available(macOS 27.0, *) {
        return dlopen("/System/Library/Frameworks/CoreAI.framework/CoreAI", RTLD_NOLOAD | RTLD_LAZY) != nil
            || dlopen("/System/Library/Frameworks/CoreAI.framework/CoreAI", RTLD_LAZY) != nil
    }
    return false
}

@_cdecl("astronomical_core_ai_is_available")
public func astronomicalCoreAiIsAvailable() -> Int32 {
    return isCoreAiFrameworkLoaded() ? 1 : 0
}

@_cdecl("astronomical_core_ai_has_neural_engine_compute")
public func astronomicalCoreAiHasNeuralEngineCompute() -> Int32 {
    guard isCoreAiFrameworkLoaded() else { return 0 }
    if #available(macOS 27.0, *) {
        return ComputeUnitKind.availableKinds.contains(.neuralEngine) ? 1 : 0
    }
    return 0
}

@_cdecl("astronomical_core_ai_device_architecture_name")
public func astronomicalCoreAiDeviceArchitectureName(
    _ buffer: UnsafeMutablePointer<CChar>?,
    _ capacity: UInt32
) -> Int32 {
    guard isCoreAiFrameworkLoaded() else { return -1 }
    if #available(macOS 27.0, *) {
        let architecture = AIModel.deviceArchitectureName
        guard !architecture.isEmpty, let buffer, capacity > UInt32(architecture.utf8.count) else {
            return -1
        }
        architecture.withCString { source in
            _ = strcpy(buffer, source)
        }
        return 0
    }
    return -1
}

@available(macOS 27.0, *)
private final class CoreAiModelBox: @unchecked Sendable {
    let model: AIModel
    init(_ model: AIModel) {
        self.model = model
    }
}

@available(macOS 27.0, *)
private final class PersistentStateSlot {
    let name: String
    let shape: [Int]
    let scalarType: NDArray.ScalarType
    let byteCount: Int
    let storage: UnsafeMutableRawPointer

    init(name: String, descriptor: NDArrayDescriptor) {
        self.name = name
        self.shape = descriptor.shape
        self.scalarType = descriptor.scalarType
        self.byteCount = max(descriptor.minimumByteCount, 2)
        self.storage = UnsafeMutableRawPointer.allocate(byteCount: self.byteCount, alignment: 64)
        memset(self.storage, 0, self.byteCount)
    }

    func zero() {
        memset(storage, 0, byteCount)
    }

    deinit {
        storage.deallocate()
    }
}

@available(macOS 27.0, *)
private final class CoreAiFunctionBox: @unchecked Sendable {
    let function: InferenceFunction
    let states: [PersistentStateSlot]

    init(function: InferenceFunction) {
        self.function = function
        var allocatedStates: [PersistentStateSlot] = []
        for stateName in function.descriptor.stateNames {
            if case let .ndArray(ndDesc)? = function.descriptor.stateDescriptor(of: stateName) {
                allocatedStates.append(PersistentStateSlot(name: stateName, descriptor: ndDesc))
            }
        }
        self.states = allocatedStates
    }
}

@available(macOS 27.0, *)
private func makeSpecializationOptions(preferNeuralEngine: Int32) -> SpecializationOptions {
    if preferNeuralEngine != 0 {
        return SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
    }
    return .default
}

@_cdecl("astronomical_core_ai_load_model")
public func astronomicalCoreAiLoadModel(
    _ modelPath: UnsafePointer<CChar>?,
    _ preferNeuralEngine: Int32,
    _ errorMessage: UnsafeMutablePointer<CChar>?,
    _ errorCapacity: UInt32
) -> UnsafeMutableRawPointer? {
    guard isCoreAiFrameworkLoaded(), #available(macOS 27.0, *) else {
        writeError("Apple CoreAI.framework requires macOS 27.0 or newer", to: errorMessage, capacity: errorCapacity)
        return nil
    }
    guard let modelPath else {
        writeError("model_path is null", to: errorMessage, capacity: errorCapacity)
        return nil
    }
    let pathString = String(cString: modelPath)
    guard FileManager.default.fileExists(atPath: pathString) else {
        writeError("CoreAI model path does not exist: \(pathString)", to: errorMessage, capacity: errorCapacity)
        return nil
    }
    let url = URL(fileURLWithPath: pathString)
    let options = makeSpecializationOptions(preferNeuralEngine: preferNeuralEngine)
    do {
        let loaded = try runBlockingAsync {
            try await AIModel(contentsOf: url, options: options)
        }
        return Unmanaged.passRetained(CoreAiModelBox(loaded)).toOpaque()
    } catch {
        writeError("CoreAI failed to load \(url.lastPathComponent): \(error)", to: errorMessage, capacity: errorCapacity)
        return nil
    }
}

@_cdecl("astronomical_core_ai_specialize_model")
public func astronomicalCoreAiSpecializeModel(
    _ modelPath: UnsafePointer<CChar>?,
    _ appGroupId: UnsafePointer<CChar>?,
    _ persistentPolicy: Int32,
    _ preferNeuralEngine: Int32,
    _ bookmarkBuffer: UnsafeMutablePointer<UInt8>?,
    _ bookmarkCapacity: UInt32,
    _ bookmarkLengthOut: UnsafeMutablePointer<UInt64>?,
    _ errorMessage: UnsafeMutablePointer<CChar>?,
    _ errorCapacity: UInt32
) -> UnsafeMutableRawPointer? {
    bookmarkLengthOut?.pointee = 0
    guard isCoreAiFrameworkLoaded(), #available(macOS 27.0, *) else {
        writeError("Apple CoreAI.framework requires macOS 27.0 or newer", to: errorMessage, capacity: errorCapacity)
        return nil
    }
    guard let modelPath else {
        writeError("model_path is null", to: errorMessage, capacity: errorCapacity)
        return nil
    }
    let pathString = String(cString: modelPath)
    guard FileManager.default.fileExists(atPath: pathString) else {
        writeError("CoreAI source model path does not exist: \(pathString)", to: errorMessage, capacity: errorCapacity)
        return nil
    }
    let cache: AIModelCache
    if let appGroupId, appGroupId.pointee != 0 {
        let groupString = String(cString: appGroupId)
        guard let groupCache = AIModelCache(appGroup: groupString) else {
            writeError("CoreAI could not open AIModelCache for app group \(groupString)", to: errorMessage, capacity: errorCapacity)
            return nil
        }
        cache = groupCache
    } else {
        cache = .default
    }
    let policy: AIModelCache.Policy = (persistentPolicy != 0) ? .persistent : .default
    let options = makeSpecializationOptions(preferNeuralEngine: preferNeuralEngine)
    let url = URL(fileURLWithPath: pathString)
    do {
        let specialized = try runBlockingAsync {
            try await AIModel.specialize(contentsOf: url, options: options, cache: cache, cachePolicy: policy)
        }
        let bookmark = specialized.bookmarkData
        bookmarkLengthOut?.pointee = UInt64(bookmark.count)
        if let bookmarkBuffer, bookmark.count > 0 {
            guard UInt64(bookmarkCapacity) >= UInt64(bookmark.count) else {
                writeError("bookmark buffer capacity \(bookmarkCapacity) is smaller than \(bookmark.count)", to: errorMessage, capacity: errorCapacity)
                return nil
            }
            bookmark.copyBytes(to: bookmarkBuffer, count: bookmark.count)
        }
        return Unmanaged.passRetained(CoreAiModelBox(specialized)).toOpaque()
    } catch {
        writeError("CoreAI failed to specialize \(url.lastPathComponent): \(error)", to: errorMessage, capacity: errorCapacity)
        return nil
    }
}

@_cdecl("astronomical_core_ai_resolve_bookmark")
public func astronomicalCoreAiResolveBookmark(
    _ bookmarkBytes: UnsafePointer<UInt8>?,
    _ bookmarkLength: UInt64,
    _ errorMessage: UnsafeMutablePointer<CChar>?,
    _ errorCapacity: UInt32
) -> UnsafeMutableRawPointer? {
    guard isCoreAiFrameworkLoaded(), #available(macOS 27.0, *) else {
        writeError("Apple CoreAI.framework requires macOS 27.0 or newer", to: errorMessage, capacity: errorCapacity)
        return nil
    }
    guard let bookmarkBytes, bookmarkLength > 0 else {
        writeError("CoreAI bookmark data is empty", to: errorMessage, capacity: errorCapacity)
        return nil
    }
    let data = Data(bytes: bookmarkBytes, count: Int(bookmarkLength))
    do {
        guard let resolved = try AIModel(resolvingBookmark: data) else {
            writeError("CoreAI bookmark no longer resolves to a cached specialization", to: errorMessage, capacity: errorCapacity)
            return nil
        }
        return Unmanaged.passRetained(CoreAiModelBox(resolved)).toOpaque()
    } catch {
        writeError("CoreAI failed to resolve bookmark: \(error)", to: errorMessage, capacity: errorCapacity)
        return nil
    }
}

@_cdecl("astronomical_core_ai_delete_cached_bookmark")
public func astronomicalCoreAiDeleteCachedBookmark(
    _ bookmarkBytes: UnsafePointer<UInt8>?,
    _ bookmarkLength: UInt64,
    _ errorMessage: UnsafeMutablePointer<CChar>?,
    _ errorCapacity: UInt32
) -> Int32 {
    guard isCoreAiFrameworkLoaded(), #available(macOS 27.0, *) else {
        writeError("Apple CoreAI.framework requires macOS 27.0 or newer", to: errorMessage, capacity: errorCapacity)
        return -1
    }
    guard let bookmarkBytes, bookmarkLength > 0 else {
        writeError("CoreAI bookmark data is empty", to: errorMessage, capacity: errorCapacity)
        return -1
    }
    let data = Data(bytes: bookmarkBytes, count: Int(bookmarkLength))
    do {
        try AIModelCache.deleteEntry(referencedBy: data)
        return 0
    } catch {
        writeError("CoreAI failed to delete cached bookmark: \(error)", to: errorMessage, capacity: errorCapacity)
        return -1
    }
}

@_cdecl("astronomical_core_ai_model_function_names_json")
public func astronomicalCoreAiModelFunctionNamesJson(
    _ modelHandle: UnsafeRawPointer?,
    _ outBuffer: UnsafeMutablePointer<CChar>?,
    _ outCapacity: UInt32,
    _ neededLengthOut: UnsafeMutablePointer<UInt64>?
) -> Int32 {
    guard isCoreAiFrameworkLoaded(), #available(macOS 27.0, *), let modelHandle else {
        neededLengthOut?.pointee = 0
        return -1
    }
    let box = Unmanaged<CoreAiModelBox>.fromOpaque(modelHandle).takeUnretainedValue()
    return writeSizedJson(box.model.functionNames, to: outBuffer, capacity: outCapacity, neededLengthOut: neededLengthOut)
}

@available(macOS 27.0, *)
private func describeValue(_ descriptor: InferenceValue.Descriptor?) -> [String: Any] {
    guard let descriptor else { return ["kind": "unknown"] }
    switch descriptor {
    case .ndArray(let arrayDesc):
        return [
            "kind": "nd_array",
            "scalar_type": String(describing: arrayDesc.scalarType),
            "shape": arrayDesc.shape,
            "has_dynamic_shape": arrayDesc.hasDynamicShape,
        ]
    case .image(let imageDesc):
        return [
            "kind": "image",
            "width": imageDesc.width,
            "height": imageDesc.height,
            "pixel_format": Int(imageDesc.pixelFormatType),
        ]
    @unknown default:
        return ["kind": "unknown"]
    }
}

@_cdecl("astronomical_core_ai_model_function_descriptor_json")
public func astronomicalCoreAiModelFunctionDescriptorJson(
    _ modelHandle: UnsafeRawPointer?,
    _ functionName: UnsafePointer<CChar>?,
    _ outBuffer: UnsafeMutablePointer<CChar>?,
    _ outCapacity: UInt32,
    _ neededLengthOut: UnsafeMutablePointer<UInt64>?
) -> Int32 {
    guard isCoreAiFrameworkLoaded(), #available(macOS 27.0, *), let modelHandle, let functionName else {
        neededLengthOut?.pointee = 0
        return -1
    }
    let box = Unmanaged<CoreAiModelBox>.fromOpaque(modelHandle).takeUnretainedValue()
    let nameString = String(cString: functionName)
    guard let desc = box.model.functionDescriptor(for: nameString) else {
        neededLengthOut?.pointee = 0
        return -1
    }
    let inputs = desc.inputNames.map { inputName -> [String: Any] in
        var item = describeValue(desc.inputDescriptor(of: inputName))
        item["name"] = inputName
        return item
    }
    let states = desc.stateNames.map { stateName -> [String: Any] in
        var item = describeValue(desc.stateDescriptor(of: stateName))
        item["name"] = stateName
        return item
    }
    let outputs = desc.outputNames.map { outputName -> [String: Any] in
        var item = describeValue(desc.outputDescriptor(of: outputName))
        item["name"] = outputName
        return item
    }
    let payload: [String: Any] = [
        "name": desc.name,
        "inputs": inputs,
        "states": states,
        "outputs": outputs,
    ]
    return writeSizedJson(payload, to: outBuffer, capacity: outCapacity, neededLengthOut: neededLengthOut)
}

@_cdecl("astronomical_core_ai_model_release")
public func astronomicalCoreAiModelRelease(_ modelHandle: UnsafeMutableRawPointer?) {
    guard isCoreAiFrameworkLoaded(), #available(macOS 27.0, *), let modelHandle else { return }
    Unmanaged<CoreAiModelBox>.fromOpaque(modelHandle).release()
}

@_cdecl("astronomical_core_ai_function_load")
public func astronomicalCoreAiFunctionLoad(
    _ modelHandle: UnsafeRawPointer?,
    _ functionName: UnsafePointer<CChar>?,
    _ errorMessage: UnsafeMutablePointer<CChar>?,
    _ errorCapacity: UInt32
) -> UnsafeMutableRawPointer? {
    guard isCoreAiFrameworkLoaded(), #available(macOS 27.0, *), let modelHandle, let functionName else {
        writeError("CoreAI model handle or function name is invalid", to: errorMessage, capacity: errorCapacity)
        return nil
    }
    let box = Unmanaged<CoreAiModelBox>.fromOpaque(modelHandle).takeUnretainedValue()
    let nameString = String(cString: functionName)
    do {
        guard let fn = try box.model.loadFunction(named: nameString) else {
            writeError("CoreAI model has no function named \(nameString)", to: errorMessage, capacity: errorCapacity)
            return nil
        }
        return Unmanaged.passRetained(CoreAiFunctionBox(function: fn)).toOpaque()
    } catch {
        writeError("CoreAI failed to load function \(nameString): \(error)", to: errorMessage, capacity: errorCapacity)
        return nil
    }
}

@available(macOS 27.0, *)
private func invokeWithPersistentStates(
    function: InferenceFunction,
    inputs: [String: NDArray],
    states: [PersistentStateSlot],
    index: Int,
    stateViews: consuming InferenceFunction.MutableViews
) async throws -> [String: Data] {
    if index < states.count {
        let slot = states[index]
        let rawBuf = UnsafeMutableRawBufferPointer(start: slot.storage, count: slot.byteCount)
        let span = MutableRawSpan(_unsafeBytes: rawBuf)
        let rawView = NDArray.MutableRawView(
            mutableBytes: span,
            scalarType: slot.scalarType,
            shape: slot.shape
        )
        var nextViews = stateViews
        nextViews.insert(rawView, for: slot.name)
        return try await invokeWithPersistentStates(
            function: function,
            inputs: inputs,
            states: states,
            index: index + 1,
            stateViews: nextViews
        )
    }
    var outputs = try await function.run(inputs: inputs, states: stateViews)
    var extracted: [String: Data] = [:]
    for outName in function.descriptor.outputNames {
        if let value = outputs.remove(outName), let ndArray = value.ndArray {
            var data = Data()
            ndArray.rawView().withUnsafeBytes { rawPtr, shapeSpan, _ in
                var count = 1
                for axisIndex in 0..<shapeSpan.count {
                    count *= shapeSpan[axisIndex]
                }
                let byteCount = count * MemoryLayout<UInt16>.stride
                if byteCount > 0 {
                    data = Data(bytes: rawPtr, count: byteCount)
                }
            }
            extracted[outName] = data
        }
    }
    return extracted
}
@_cdecl("astronomical_core_ai_function_reset_states")
public func astronomicalCoreAiFunctionResetStates(_ functionHandle: UnsafeMutableRawPointer?) -> Int32 {
    guard isCoreAiFrameworkLoaded(), #available(macOS 27.0, *), let functionHandle else { return -1 }
    let fnBox = Unmanaged<CoreAiFunctionBox>.fromOpaque(functionHandle).takeUnretainedValue()
    for state in fnBox.states {
        state.zero()
    }
    return 0
}

@_cdecl("astronomical_core_ai_function_run_fp16")
public func astronomicalCoreAiFunctionRunFp16(
    _ functionHandle: UnsafeMutableRawPointer?,
    _ inputNames: UnsafePointer<UnsafePointer<CChar>?>?,
    _ inputShapesFlat: UnsafePointer<Int64>?,
    _ inputRanks: UnsafePointer<UInt32>?,
    _ inputBuffers: UnsafePointer<UnsafePointer<UInt16>?>?,
    _ inputElementCounts: UnsafePointer<UInt64>?,
    _ inputCount: UInt32,
    _ outputNames: UnsafePointer<UnsafePointer<CChar>?>?,
    _ outputBuffers: UnsafePointer<UnsafeMutablePointer<UInt16>?>?,
    _ outputElementCounts: UnsafePointer<UInt64>?,
    _ outputCount: UInt32,
    _ elapsedNanosecondsOut: UnsafeMutablePointer<UInt64>?,
    _ errorMessage: UnsafeMutablePointer<CChar>?,
    _ errorCapacity: UInt32
) -> Int32 {
    guard isCoreAiFrameworkLoaded(), #available(macOS 27.0, *), let functionHandle else {
        writeError("CoreAI function handle is invalid", to: errorMessage, capacity: errorCapacity)
        return -1
    }
    let fnBox = Unmanaged<CoreAiFunctionBox>.fromOpaque(functionHandle).takeUnretainedValue()
    var inputsDict: [String: NDArray] = [:]
    var shapeOffset = 0
    for idx in 0..<Int(inputCount) {
        guard let cName = inputNames?[idx],
              let srcPtr = inputBuffers?[idx],
              let rank = inputRanks?[idx],
              let elemCount = inputElementCounts?[idx]
        else {
            writeError("CoreAI input \(idx) has null buffer or metadata", to: errorMessage, capacity: errorCapacity)
            return -1
        }
        var shape: [Int] = []
        shape.reserveCapacity(Int(rank))
        for axis in 0..<Int(rank) {
            shape.append(Int(inputShapesFlat![shapeOffset + axis]))
        }
        shapeOffset += Int(rank)
        var array = NDArray(shape: shape, scalarType: .float16)
        let copyBytes = Int(elemCount) * MemoryLayout<UInt16>.stride
        array.mutableRawView().withUnsafeMutableBytes { dstPtr, _, _ in
            if copyBytes > 0 {
                memcpy(dstPtr, srcPtr, copyBytes)
            }
        }
        inputsDict[String(cString: cName)] = array
    }

    let frozenInputs = inputsDict
    let startedNanos = DispatchTime.now().uptimeNanoseconds
    do {
        let copiedOutputs: [String: Data] = try runBlockingAsync {
            try await invokeWithPersistentStates(
                function: fnBox.function,
                inputs: frozenInputs,
                states: fnBox.states,
                index: 0,
                stateViews: InferenceFunction.MutableViews()
            )
        }
        elapsedNanosecondsOut?.pointee = DispatchTime.now().uptimeNanoseconds - startedNanos
        for idx in 0..<Int(outputCount) {
            guard let cName = outputNames?[idx],
                  let dstPtr = outputBuffers?[idx],
                  let expectedElems = outputElementCounts?[idx]
            else {
                writeError("CoreAI output \(idx) has null destination buffer", to: errorMessage, capacity: errorCapacity)
                return -1
            }
            let outName = String(cString: cName)
            guard let outData = copiedOutputs[outName] else {
                writeError("CoreAI function did not produce output \(outName)", to: errorMessage, capacity: errorCapacity)
                return -1
            }
            let expectedBytes = Int(expectedElems) * MemoryLayout<UInt16>.stride
            guard outData.count == expectedBytes else {
                writeError("CoreAI output \(outName) produced \(outData.count) bytes, expected \(expectedBytes)", to: errorMessage, capacity: errorCapacity)
                return -1
            }
            if expectedBytes > 0 {
                _ = outData.withUnsafeBytes { rawBytes in
                    memcpy(dstPtr, rawBytes.baseAddress!, expectedBytes)
                }
            }
        }
        return 0
    } catch {
        writeError("CoreAI function execution failed: \(error)", to: errorMessage, capacity: errorCapacity)
        return -1
    }
}

@_cdecl("astronomical_core_ai_function_release")
public func astronomicalCoreAiFunctionRelease(_ functionHandle: UnsafeMutableRawPointer?) {
    guard isCoreAiFrameworkLoaded(), #available(macOS 27.0, *), let functionHandle else { return }
    Unmanaged<CoreAiFunctionBox>.fromOpaque(functionHandle).release()
}
