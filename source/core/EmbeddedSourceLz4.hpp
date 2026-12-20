//
//  EmbeddedSourceLz4.hpp
//  MNN
//

#ifndef MNN_EMBEDDED_SOURCE_LZ4_HPP
#define MNN_EMBEDDED_SOURCE_LZ4_HPP

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace MNN {
namespace EmbeddedSource {
namespace Detail {

inline bool addLength(const std::uint8_t* source, std::size_t sourceSize,
                      std::size_t& sourceOffset, std::size_t& length) {
    std::uint8_t value = 255;
    while (value == 255) {
        if (sourceOffset >= sourceSize) {
            return false;
        }
        value = source[sourceOffset++];
        if (length > std::numeric_limits<std::size_t>::max() - value) {
            return false;
        }
        length += value;
    }
    return true;
}

} // namespace Detail

// Decode a block from pack_embedded_sources.py into a separate, exactly sized buffer.
// A false result means the output may be partially written and must not be used.
inline bool decodeLz4Block(const std::uint8_t* source, std::size_t sourceSize,
                           std::uint8_t* destination, std::size_t destinationSize) {
    if (!source || (destinationSize && !destination)) {
        return false;
    }
    std::size_t sourceOffset = 0;
    std::size_t destinationOffset = 0;
    while (sourceOffset < sourceSize) {
        const std::uint8_t token = source[sourceOffset++];
        std::size_t literalLength = token >> 4;
        if (literalLength == 15 && !Detail::addLength(source, sourceSize, sourceOffset, literalLength)) {
            return false;
        }
        if (literalLength > sourceSize - sourceOffset || literalLength > destinationSize - destinationOffset) {
            return false;
        }
        if (literalLength != 0) {
            std::memcpy(destination + destinationOffset, source + sourceOffset, literalLength);
        }
        sourceOffset += literalLength;
        destinationOffset += literalLength;
        if (sourceOffset == sourceSize) {
            return destinationOffset == destinationSize;
        }
        if (sourceSize - sourceOffset < 2) {
            return false;
        }
        const std::size_t matchOffset = source[sourceOffset] |
                                        (static_cast<std::size_t>(source[sourceOffset + 1]) << 8);
        sourceOffset += 2;
        if (matchOffset == 0 || matchOffset > destinationOffset) {
            return false;
        }
        std::size_t matchLength = (token & 0x0F) + 4;
        if ((token & 0x0F) == 15 && !Detail::addLength(source, sourceSize, sourceOffset, matchLength)) {
            return false;
        }
        if (matchLength > destinationSize - destinationOffset) {
            return false;
        }
        for (std::size_t i = 0; i < matchLength; ++i) {
            destination[destinationOffset + i] = destination[destinationOffset + i - matchOffset];
        }
        destinationOffset += matchLength;
    }
    return false; // A block must end with a literal-only sequence (which may be empty).
}

} // namespace EmbeddedSource
} // namespace MNN

#endif
