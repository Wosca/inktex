// ONNX Runtime C API for the Swift layer in Inference/ORT.
// These headers ship inside the same onnxruntime.xcframework that OnnxRuntimeBindings links,
// so the C layer and the Objective-C bindings share one copy of the library.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdocumentation"
#include <onnxruntime/onnxruntime_c_api.h>
#pragma clang diagnostic pop
