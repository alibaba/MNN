//
//  MetalShaderSource.hpp
//  MNN
//

#ifndef MetalShaderSource_hpp
#define MetalShaderSource_hpp

// A shader can serve both FP8 and ordinary pipelines. Omit optional source
// before embedding it, including in uncompressed Xcode and CocoaPods builds.
// generate_compressed_shaders.py applies the same choice when packing sources.
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
// Mark standalone FP8 entries for the packer, even in files shared with regular shaders.
#define MNN_METAL_FP8_SHADER MNN_METAL_SHADER
#define MNN_METAL_FP8_SOURCE(source, fallback) source
#else
#define MNN_METAL_FP8_SOURCE(source, fallback) fallback
#endif

#ifdef MNN_METAL_COMPRESS_SHADER_SOURCE
#include <cstddef>
#include "MetalShaderSourceData.hpp"

namespace MNN {

class MetalShaderSource {
public:
    static const char* get(size_t offset);
};

} // namespace MNN

#define MNN_METAL_SHADER(name, source) \
    const char* name() { return ::MNN::MetalShaderSource::get(::MNN::MetalShaderData::name##Offset); }
#else
#define MNN_METAL_SHADER(name, source) const char* name() { return source; }
#endif

#endif // MetalShaderSource_hpp
