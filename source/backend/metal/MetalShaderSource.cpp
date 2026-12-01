//
//  MetalShaderSource.cpp
//  MNN
//

#include "MetalShaderSource.hpp"

#ifdef MNN_METAL_COMPRESS_SHADER_SOURCE

#include <memory>
#include <mutex>

#ifdef MNN_METAL_SHADER_ZLIB
#include <zlib.h>
// A standalone static framework does not carry CMake's link interface.
__asm__(".linker_option \"-lz\"");
#else
#include "core/EmbeddedSourceLz4.hpp"
#endif
#include "core/Macro.h"

namespace MNN {
namespace {

struct DecodedMetalShaders {
    std::once_flag decodeFlag;
    std::unique_ptr<char[]> data;
};

static DecodedMetalShaders& decodedMetalShaders() {
    static DecodedMetalShaders shaders;
    return shaders;
}

} // namespace

const char* MetalShaderSource::get(size_t offset) {
    auto& shaders = decodedMetalShaders();
    std::call_once(shaders.decodeFlag, [&shaders]() {
        const size_t originalSize = MetalShaderData::gMetalShaderSourcesOriginalSize;
        std::unique_ptr<char[]> data(new char[originalSize]);
#ifdef MNN_METAL_SHADER_ZLIB
        uLongf decodedSize = originalSize;
        if (uncompress(reinterpret_cast<Bytef*>(data.get()), &decodedSize,
                       MetalShaderData::gMetalShaderSourcesCompressed,
                       MetalShaderData::gMetalShaderSourcesCompressedSize) != Z_OK || decodedSize != originalSize) {
#else
        if (!EmbeddedSource::decodeLz4Block(MetalShaderData::gMetalShaderSourcesCompressed,
                                           MetalShaderData::gMetalShaderSourcesCompressedSize,
                                           reinterpret_cast<uint8_t*>(data.get()), originalSize)) {
#endif
            MNN_ERROR("Invalid compressed Metal shader sources\n");
            return;
        }
        shaders.data.swap(data);
    });
    if (!shaders.data || offset >= MetalShaderData::gMetalShaderSourcesOriginalSize) {
        return "";
    }
    return shaders.data.get() + offset;
}

} // namespace MNN

#endif // MNN_METAL_COMPRESS_SHADER_SOURCE
