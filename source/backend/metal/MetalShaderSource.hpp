//
//  MetalShaderSource.hpp
//  MNN
//

#ifndef MetalShaderSource_hpp
#define MetalShaderSource_hpp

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
