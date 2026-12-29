//
//  IndexedLinearCommon.cpp
//  MNN
//
//  Created by MNN on 2026/09/29.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#include "core/IndexedLinearCommon.hpp"
#include "core/FileLoader.hpp"
#include "core/OffloadWeights.hpp"
#include <MNN/MNNDefine.h>
#include <algorithm>
#include <climits>
#include <cstring>

namespace MNN {

namespace {
bool convShapeValid(const Convolution2DCommon* c) {
    return c->inputCount() > 0 && c->outputCount() > 0 && c->outputCount() <= INT_MAX / 2;
}

bool convIs1x1(const Convolution2DCommon* c) {
    return c->kernelX() == 1 && c->kernelY() == 1 && c->strideX() == 1 && c->strideY() == 1 &&
           c->dilateX() == 1 && c->dilateY() == 1 && c->padX() == 0 && c->padY() == 0 &&
           !(c->pads() && c->pads()->size()) && c->group() == 1;
}

bool convHasNoActivation(const Convolution2DCommon* c) {
    return !c->relu() && !c->relu6() && !c->hasOutputShape();
}

bool convQuantIsPlain(const Convolution2D* conv) {
    return !conv->symmetricQuan() && !(conv->quanParameter() && conv->quanParameter()->has_scaleInt());
}

bool denseGateUpDims(const FusedLinearParam* param, int& inputChannels, int& outputChannels) {
    if (!param || param->row_mul() || !param->convs() || param->convs()->size() != 2) {
        return false;
    }
    inputChannels = outputChannels = 0;
    for (auto conv : *param->convs()) {
        auto c = conv ? conv->common() : nullptr;
        if (!c || !convShapeValid(c) || !convIs1x1(c) || !convHasNoActivation(c) || !convQuantIsPlain(conv)) {
            return false;
        }
        if (inputChannels && (inputChannels != c->inputCount() || outputChannels != 2 * c->outputCount())) {
            return false;
        }
        inputChannels = c->inputCount();
        outputChannels = 2 * c->outputCount();
    }
    return true;
}
} // namespace

bool IndexedLinearCommon::dimensions(const Op* op, int& experts, int& inputChannels, int& outputChannels) {
    if (!op) {
        return false;
    }
    if (op->main_type() == OpParameter_FusedLinearParam) {
        auto param = op->main_as_FusedLinearParam();
        if (!param || !param->act_silu_mul() || !denseGateUpDims(param, inputChannels, outputChannels)) {
            return false;
        }
        experts = 1;
        return true;
    }
    if (op->main_type() != OpParameter_IndexedLinearParam) {
        return false;
    }
    auto param = op->main_as_IndexedLinearParam();
    if (!param || !param->linears() || param->linears()->size() == 0 ||
        (param->inputMode() != 0 && param->inputMode() != 1) ||
        (param->fusedActivation() != -1 && param->fusedActivation() != UnaryOpOperation_SILU)) {
        return false;
    }
    experts = param->linears()->size();
    inputChannels = outputChannels = 0;
    for (auto expert : *param->linears()) {
        auto c = expert ? expert->common() : nullptr;
        if (!c || c->inputCount() <= 0 || c->outputCount() <= 0 || c->kernelX() != 1 || c->kernelY() != 1 ||
            c->group() != 1 || c->relu() || c->relu6()) {
            return false;
        }
        if (inputChannels && (inputChannels != c->inputCount() || outputChannels != c->outputCount())) {
            return false;
        }
        inputChannels = c->inputCount();
        outputChannels = c->outputCount();
    }
    if (param->fusedActivation() != -1 && outputChannels % 2) {
        return false;
    }
    return true;
}

namespace {
std::shared_ptr<ConvolutionCommon::Int8Common> loadProjection(const Op* op, const Convolution2D* conv, Backend* backend,
                                                              bool forceFloat) {
    const int inputChannels = conv->common()->inputCount(), outputChannels = conv->common()->outputCount();
    if ((int64_t)inputChannels * outputChannels > INT_MAX) {
        return nullptr;
    }
    if (!conv->quanParameter() && conv->weight() && conv->weight()->size() == inputChannels * outputChannels) {
        std::shared_ptr<ConvolutionCommon::Int8Common> result(new ConvolutionCommon::Int8Common);
        result->quan = nullptr;
        result->asymmetric = false;
        result->alphaSize = 0;
        result->weightFloat.reset(inputChannels * outputChannels);
        if (!result->weightFloat.get()) {
            return nullptr;
        }
        ::memcpy(result->weightFloat.get(), conv->weight()->data(), result->weightFloat.size() * sizeof(float));
        return result;
    }
    std::unique_ptr<Convolution2DT> param(conv->UnPack());
    if (!param->quanParameter) {
        if (param->external.size() < 3 || !op->externalPath()) {
            return nullptr;
        }
        param->quanParameter.reset(new IDSTQuanT);
        param->quanParameter->type = 8; // Existing external FP32 weight representation.
    }
    flatbuffers::FlatBufferBuilder builder;
    auto weight = Convolution2D::Pack(builder, param.get());
    auto path = op->externalPath() ? builder.CreateString(op->externalPath()->str())
                                   : flatbuffers::Offset<flatbuffers::String>();
    OpBuilder opBuilder(builder);
    opBuilder.add_type(OpType_Convolution);
    opBuilder.add_main_type(OpParameter_Convolution2D);
    opBuilder.add_main(weight.Union());
    opBuilder.add_externalPath(path);
    builder.Finish(opBuilder.Finish());
    // Indexed banks own their static resources. Read the source file even when the
    // ordinary convolution backend uses an architecture-specific mmap cache.
    auto result = ConvolutionCommon::load(flatbuffers::GetRoot<Op>(builder.GetBufferPointer()), nullptr, forceFloat,
                                          !forceFloat, nullptr, true);
    if (result && result->weightFloat.get() && result->weightFloat.size() != (int64_t)inputChannels * outputChannels) {
        if (backend != nullptr) {
            MNN_ERROR("IndexedLinear: invalid floating weight length: %d, expected %d\n", result->weightFloat.size(),
                      inputChannels * outputChannels);
        }
        return nullptr;
    }
    if (result) {
        result->quan = conv->quanParameter();
    }
    return result;
}

bool loadProjectionBias(const Op* op, const Convolution2D* conv, std::vector<float>& bias) {
    const int outputChannels = conv->common()->outputCount();
    bias.assign(outputChannels, 0.0f);
    if (conv->bias() && conv->bias()->size()) {
        if (conv->bias()->size() != outputChannels) {
            return false;
        }
        ::memcpy(bias.data(), conv->bias()->data(), outputChannels * sizeof(float));
        return true;
    }
    auto external = conv->external();
    const int biasIndex = conv->quanParameter() ? 3 : 2;
    if (!external || external->size() <= biasIndex || external->Get(biasIndex) == 0) {
        return true;
    }
    if (!op->externalPath() || external->Get(biasIndex) != (int64_t)outputChannels * sizeof(float)) {
        return false;
    }
    int64_t offset = external->Get(0);
    for (int i = 1; i < biasIndex; ++i) {
        auto size = external->Get(i);
        if (offset < 0 || size < 0 || offset > INT64_MAX - size) {
            return false;
        }
        offset += size;
    }
    FileLoader loader(op->externalPath()->c_str(), true);
    return offset >= 0 && loader.valid() && loader.offset(offset) == 0 &&
           loader.read(reinterpret_cast<char*>(bias.data()), outputChannels * sizeof(float));
}

// Fused banks serialize the gate and up rows apart; pair them as gate0, up0, gate1, up1, ... This is
// a lossless reorder, not a new quantization, and pairs stay inside every backend's output tile.
std::shared_ptr<ConvolutionCommon::Int8Common>
pairProjection(const std::shared_ptr<ConvolutionCommon::Int8Common>& gate,
               const std::shared_ptr<ConvolutionCommon::Int8Common>& up, bool dense, int inputChannels,
               int outputChannels) {
    if (!up || up->canUseInt2 || up->canUseInt3 || bool(up->weightFloat.get()) != bool(gate->weightFloat.get()) ||
        (!gate->weightFloat.get() && (up->canUseInt4 != gate->canUseInt4 || up->asymmetric != gate->asymmetric ||
                                      up->alphaSize != gate->alphaSize))) {
        return nullptr;
    }
    const int channels = outputChannels / 2;
    const int sourceOutputs = dense ? channels : outputChannels;
    const bool floating = gate->weightFloat.get() != nullptr;
    const int components = !floating && gate->asymmetric ? 2 : 1;
    const int gateComponents = components;
    const int groups = floating ? 0 : gate->alphaSize / sourceOutputs / gateComponents;
    const bool halfAlpha = !floating && gate->alphaIsFp16 && gate->alphaHalf.get() && !gate->alpha.get() &&
                          up->alphaIsFp16 && up->alphaHalf.get() && !up->alpha.get();
    if ((int64_t)outputChannels * groups * components > INT_MAX)
        return nullptr;
    if (!floating &&
        (groups <= 0 || inputChannels % groups || gate->alphaSize != sourceOutputs * groups * gateComponents ||
         (!halfAlpha && (!gate->getAlphaFloat() || !up->getAlphaFloat())))) {
        return nullptr;
    }
    std::shared_ptr<ConvolutionCommon::Int8Common> result(new ConvolutionCommon::Int8Common);
    result->quan = gate->quan;
    result->asymmetric = components == 2;
    result->canUseInt4 = gate->canUseInt4;
    result->alphaSize = outputChannels * groups * components;
    const int elements = inputChannels * outputChannels;
    const int bits = result->canUseInt4 ? 4 : 8;
    if (floating) {
        result->weightFloat.reset(elements);
        if (!result->weightFloat.get())
            return nullptr;
    } else {
        const int64_t sourceBytes = ((int64_t)sourceOutputs * inputChannels * bits + 7) / 8;
        if (!gate->weight.get() || gate->weight.size() < sourceBytes || !up->weight.get() ||
            up->weight.size() < sourceBytes)
            return nullptr;
        result->weight.reset(elements * (int64_t)bits / 8);
        result->alphaIsFp16 = halfAlpha;
        if (halfAlpha) {
            result->alphaHalf.reset(result->alphaSize);
        } else {
            result->alpha.reset(result->alphaSize);
        }
        if (!result->weight.get() || (halfAlpha ? !result->alphaHalf.get() : !result->alpha.get()))
            return nullptr;
        if (bits == 4 && (inputChannels % 2) != 0) {
            ::memset(result->weight.get(), 0, result->weight.size());
        }
    }
    const bool byteAlignedRows = !floating && (bits == 8 || (bits == 4 && (inputChannels % 2) == 0));
    const size_t weightRowBytes = bits == 4 ? (size_t)inputChannels / 2 : (size_t)inputChannels;
    for (int channel = 0; channel < channels; ++channel) {
        for (int projection = 0; projection < 2; ++projection) {
            const auto& source = projection == 0 ? gate : up;
            const int sourceChannel = dense ? channel : channel + projection * channels;
            const int targetChannel = channel * 2 + projection;
            if (floating) {
                ::memcpy(result->weightFloat.get() + (size_t)targetChannel * inputChannels,
                         source->weightFloat.get() + (size_t)sourceChannel * inputChannels,
                         (size_t)inputChannels * sizeof(float));
                continue;
            }
            if (byteAlignedRows) {
                ::memcpy(reinterpret_cast<uint8_t*>(result->weight.get()) + (size_t)targetChannel * weightRowBytes,
                         reinterpret_cast<const uint8_t*>(source->weight.get()) +
                             (size_t)sourceChannel * weightRowBytes,
                         weightRowBytes);
            } else {
                const auto packed = reinterpret_cast<const uint8_t*>(source->weight.get());
                auto target = reinterpret_cast<uint8_t*>(result->weight.get());
                for (int input = 0; input < inputChannels; ++input) {
                    const int src = sourceChannel * inputChannels + input, dst = targetChannel * inputChannels + input;
                    const int value = src % 2 ? packed[src / 2] & 15 : packed[src / 2] >> 4;
                    target[dst / 2] |= dst % 2 ? value : value << 4;
                }
            }
            const int sourceComponents = source->asymmetric ? 2 : 1;
            const auto alpha = halfAlpha ? nullptr : source->getAlphaFloat();
            if (sourceComponents == components) {
                const size_t rowAlphaCount = (size_t)groups * components;
                if (halfAlpha) {
                    ::memcpy(result->alphaHalf.get() + (size_t)targetChannel * rowAlphaCount,
                             source->alphaHalf.get() + (size_t)sourceChannel * rowAlphaCount,
                             rowAlphaCount * sizeof(int16_t));
                } else {
                    ::memcpy(result->alpha.get() + (size_t)targetChannel * rowAlphaCount,
                             alpha + (size_t)sourceChannel * rowAlphaCount, rowAlphaCount * sizeof(float));
                }
            } else {
                for (int block = 0; block < groups; ++block) {
                    const int src = (sourceChannel * groups + block) * sourceComponents;
                    const int dst = (targetChannel * groups + block) * components;
                    if (halfAlpha) {
                        result->alphaHalf.get()[dst + components - 1] =
                            source->alphaHalf.get()[src + sourceComponents - 1];
                        if (components == 2) {
                            result->alphaHalf.get()[dst] = source->asymmetric ? source->alphaHalf.get()[src] : 0;
                        }
                    } else {
                        result->alpha.get()[dst + components - 1] = alpha[src + sourceComponents - 1];
                        if (components == 2) {
                            result->alpha.get()[dst] = source->asymmetric ? alpha[src] : 0.0f;
                        }
                    }
                }
            }
        }
    }
    return result;
}

} // namespace

std::shared_ptr<ConvolutionCommon::Int8Common> IndexedLinearCommon::loadLinear(const Op* op, int expert,
                                                                               Backend* backend, bool forceFloat) {
    int count, inputChannels, outputChannels;
    if (!dimensions(op, count, inputChannels, outputChannels) || expert < 0 || expert >= count ||
        (int64_t)inputChannels * outputChannels > INT_MAX) {
        return nullptr;
    }
    const bool dense = op->main_type() == OpParameter_FusedLinearParam;
    auto param = dense ? nullptr : op->main_as_IndexedLinearParam();
    auto gate =
        loadProjection(op, dense ? op->main_as_FusedLinearParam()->convs()->Get(0) : param->linears()->Get(expert),
                       backend, forceFloat);
    if (!gate || (!dense && param->fusedActivation() == -1)) {
        return gate;
    }
    if (gate->canUseInt2 || gate->canUseInt3) {
        return nullptr;
    }
    auto up = dense ? loadProjection(op, op->main_as_FusedLinearParam()->convs()->Get(1), backend, forceFloat) : gate;
    return pairProjection(gate, up, dense, inputChannels, outputChannels);
}

bool IndexedLinearCommon::loadBias(const Op* op, int expert, std::vector<float>& bias) {
    int count, inputs, outputs;
    if (!dimensions(op, count, inputs, outputs) || expert < 0 || expert >= count)
        return false;
    const bool dense = op->main_type() == OpParameter_FusedLinearParam;
    auto param = dense ? nullptr : op->main_as_IndexedLinearParam();
    std::vector<float> gate;
    if (!loadProjectionBias(op, dense ? op->main_as_FusedLinearParam()->convs()->Get(0) : param->linears()->Get(expert),
                            gate))
        return false;
    if (!dense && param->fusedActivation() == -1) {
        bias = std::move(gate);
        return true;
    }
    std::vector<float> up;
    if (dense && !loadProjectionBias(op, op->main_as_FusedLinearParam()->convs()->Get(1), up))
        return false;
    bias.resize(outputs);
    for (int channel = 0; channel < outputs / 2; ++channel) {
        bias[channel * 2] = gate[channel];
        bias[channel * 2 + 1] = dense ? up[channel] : gate[channel + outputs / 2];
    }
    return true;
}

#ifdef MNN_EXPERT_STREAMING
namespace {

// Gives the decoder exactly the bytes a validated header accounted for, so a truncated or patched file
// fails here instead of steering allocations sized from the file.
class BoundedLoader : public BaseLoader {
public:
    BoundedLoader(FileLoader* file, int64_t bytes) : mFile(file), mRemaining(bytes) {}
    bool read(char* buffer, int64_t size) override {
        if (size < 0 || size > mRemaining) {
            mFailed = true;
            return false;
        }
        mRemaining -= size;
        const bool ok = mFile->read(buffer, size);
        mFailed = mFailed || !ok;
        return ok;
    }
    bool failed() const { return mFailed; }

private:
    FileLoader* mFile;
    int64_t mRemaining;
    bool mFailed = false;
};

typedef IndexedLinearCommon::ExpertBankSource::Projection Projection;

ErrorCode decodeProjection(FileLoader& file, const IndexedLinearCommon::ExpertBankSource& desc,
                           const Projection& projection,
                           std::shared_ptr<ConvolutionCommon::Int8Common>& result) {
    if (!file.valid()) {
        return INVALID_VALUE;
    }
    result.reset(new (std::nothrow) ConvolutionCommon::Int8Common);
    if (!result) {
        return OUT_OF_MEMORY;
    }
    const int64_t alphaBytes = projection.alphaBytes;
    const int alphaCount = (int)(alphaBytes / (projection.alphaIsFp16 ? 2 : 4));
    result->alphaSize = alphaCount;
    char* alpha = nullptr;
    if (alphaCount > 0) {
        if (projection.alphaIsFp16) {
            result->alphaIsFp16 = true;
            result->alphaHalf.reset(alphaCount);
            alpha = reinterpret_cast<char*>(result->alphaHalf.get());
        } else {
            result->alpha.reset(alphaCount);
            alpha = reinterpret_cast<char*>(result->alpha.get());
        }
        if (!alpha) {
            return OUT_OF_MEMORY;
        }
        if (file.offset(projection.offset + projection.weightBytes) != 0 || !file.read(alpha, alphaBytes)) {
            return INVALID_VALUE;
        }
    }
    const int64_t count = (int64_t)desc.inputChannels * desc.outputChannels;
    const int64_t headLimit = std::min<int64_t>(projection.weightBytes, ConvolutionCommon::kQuantHeadLimit);
    uint8_t head[ConvolutionCommon::kQuantHeadLimit];
    if (file.offset(projection.offset) != 0 || !file.read(reinterpret_cast<char*>(head), headLimit)) {
        return INVALID_VALUE;
    }
    int64_t headBytes = 0, indexBytes = 0;
    if (!ConvolutionCommon::measureQuantWeight(head, headLimit, count, projection.shapeInt32, headBytes, indexBytes) ||
        indexBytes > INT_MAX || projection.weightBytes - headBytes < indexBytes) {
        return INVALID_VALUE;
    }
    BoundedLoader bounded(&file, headBytes + indexBytes);
    if (file.offset(projection.offset) != 0) {
        return INVALID_VALUE;
    }
    size_t weightLength = 0;
    bool outOfMemory = false;
    int8_t* buffer = ConvolutionCommon::decodeQuantWeight(&bounded, &weightLength, result.get(), projection.shapeInt32,
                                                          false, nullptr, &outOfMemory);
    std::unique_ptr<int8_t, decltype(&MNNMemoryFreeAlign)> decoded(buffer, MNNMemoryFreeAlign);
    if (outOfMemory) {
        return OUT_OF_MEMORY;
    }
    if (bounded.failed() || !buffer || weightLength == 0) {
        return INVALID_VALUE;
    }
    result->asymmetric = projection.asymmetric;
    ConvolutionCommon::applyQuantMetadata(result.get(), projection.minimum, projection.quantScale, false);
    result->weight.set(buffer, (int)weightLength);
    decoded.release();
    return NO_ERROR;
}
} // namespace

ErrorCode IndexedLinearCommon::buildExpertBankSource(const Op* op, ExpertBankSource& desc, int64_t sourceSize) {
    if (!op || op->main_type() != OpParameter_IndexedLinearParam) {
        return NOT_SUPPORT;
    }
    auto param = op->main_as_IndexedLinearParam();
    if ((param->fusedActivation() != -1 && param->fusedActivation() != UnaryOpOperation_SILU) ||
        (param->inputMode() != 0 && param->inputMode() != 1)) {
        return NOT_SUPPORT;
    }
    int experts = 0, inputChannels = 0, outputChannels = 0;
    if (!dimensions(op, experts, inputChannels, outputChannels) || (int64_t)inputChannels * outputChannels > INT_MAX) {
        return INVALID_VALUE;
    }
    desc.name = op->name() ? op->name()->str() : "";
    desc.inputChannels = inputChannels;
    desc.outputChannels = outputChannels;
    desc.fuseSwiGLU = param->fusedActivation() != -1;
    desc.projections.resize(experts);
    for (int expert = 0; expert < experts; ++expert) {
        auto& projection = desc.projections[expert];
        auto conv = param->linears()->Get(expert);
        auto quan = conv->quanParameter();
        auto external = conv->external();
        if (conv->symmetricQuan() || !quan || quan->type() != 1 || quan->index() || quan->buffer() ||
            quan->has_scaleInt() || !external || external->size() < 4) {
            return NOT_SUPPORT;
        }
        int64_t length[4];
        for (int i = 0; i < 4; ++i) {
            length[i] = external->Get(i);
        }
        for (int i = 4; i < external->size(); ++i) {
            if (external->Get(i) != 0) {
                return NOT_SUPPORT;
            }
        }
        if (length[0] < 0 || length[1] < 0 || length[2] < 0 || length[3] < 0 || length[0] > INT64_MAX - length[1] ||
            length[0] + length[1] > INT64_MAX - length[2] ||
            length[0] + length[1] + length[2] > INT64_MAX - length[3]) {
            return INVALID_VALUE;
        }
        projection.alphaIsFp16 = quan->scaleStorage() == ScaleStorageType_FP16;
        projection.asymmetric = quan->readType() != 0;
        projection.shapeInt32 = quan->shapeInt32();
        projection.minimum = quan->aMin();
        projection.quantScale = quan->quantScale();
        const int64_t alphaElement = projection.alphaIsFp16 ? 2 : 4;
        if (length[2] % alphaElement || length[2] / alphaElement > INT_MAX) {
            return INVALID_VALUE;
        }
        projection.offset = length[0];
        projection.weightBytes = length[1];
        projection.alphaBytes = length[2];
        projection.biasBytes = length[3];
        projection.inlineBias = nullptr;
        // The three segments are contiguous and the sum was checked for overflow above.
        if (sourceSize >= 0 && length[0] + length[1] + length[2] + length[3] > sourceSize) {
            MNN_ERROR("IndexedLinear: %s expert %d exceeds its weight source\n", desc.name.c_str(), expert);
            return INVALID_VALUE;
        }
        const bool inlineBias = conv->bias() && conv->bias()->size();
        if (!inlineBias && length[3] && length[3] != int64_t(outputChannels) * sizeof(float)) {
            return INVALID_VALUE;
        }
        if (sourceSize >= 0 && inlineBias) {
            if (conv->bias()->size() != outputChannels) {
                return INVALID_VALUE;
            }
            projection.inlineBias = conv->bias()->data();
        }
    }
    return NO_ERROR;
}

ErrorCode IndexedLinearCommon::readOneProjection(FileLoader& file, const ExpertBankSource& desc, int expert,
                                                  std::shared_ptr<ConvolutionCommon::Int8Common>& weight,
                                                  std::vector<float>& bias) {
    weight.reset();
    if (expert < 0 || size_t(expert) >= desc.projections.size()) {
        return INVALID_VALUE;
    }
    const auto& projection = desc.projections[expert];
    const ErrorCode status = decodeProjection(file, desc, projection, weight);
    if (status != NO_ERROR) {
        MNN_ERROR("IndexedLinear: %s expert %d weight is unreadable (%d)\n", desc.name.c_str(), expert, (int)status);
        return status;
    }
    if (weight->canUseInt2 || weight->canUseInt3) {
        return NOT_SUPPORT;
    }
    if (desc.fuseSwiGLU) {
        weight = pairProjection(weight, weight, false, desc.inputChannels, desc.outputChannels);
        if (!weight) {
            return INVALID_VALUE;
        }
    }
    const int outputs = desc.outputChannels, pairs = outputs / 2;
    bias.assign(outputs, 0.0f);
    if (projection.inlineBias) {
        ::memcpy(bias.data(), projection.inlineBias, outputs * sizeof(float));
    } else if (projection.biasBytes) {
        if (file.offset(projection.offset + projection.weightBytes + projection.alphaBytes) != 0 ||
            !file.read(reinterpret_cast<char*>(bias.data()), outputs * sizeof(float))) {
            return INVALID_VALUE;
        }
    }
    if (desc.fuseSwiGLU) {
        std::vector<float> rows = bias;
        for (int channel = 0; channel < pairs; ++channel) {
            bias[channel * 2] = rows[channel];
            bias[channel * 2 + 1] = rows[channel + pairs];
        }
    }
    return NO_ERROR;
}

ErrorCode IndexedLinearCommon::inspectExpertBankLayout(FileLoader& file, const ExpertBankSource& desc,
                                                       BankLayout& layout) {
    layout = BankLayout();
    const int64_t count = (int64_t)desc.inputChannels * desc.outputChannels;
    for (int expert = 0; expert < int(desc.projections.size()); ++expert) {
        const auto& projection = desc.projections[expert];
        const int64_t components = projection.asymmetric ? 2 : 1;
        const int64_t alphaCount = projection.alphaBytes / (projection.alphaIsFp16 ? 2 : 4);
        const int64_t blocks = alphaCount / ((int64_t)desc.outputChannels * components);
        if (blocks <= 0 || blocks > INT_MAX || alphaCount != blocks * desc.outputChannels * components ||
            desc.inputChannels % blocks || (desc.inputChannels / blocks) % 4) {
            MNN_ERROR("IndexedLinear: %s expert %d has no block-aligned fp32 scale layout\n", desc.name.c_str(),
                      expert);
            return NOT_SUPPORT;
        }
        uint8_t head[ConvolutionCommon::kQuantHeadLimit];
        const int64_t headLimit = std::min<int64_t>(projection.weightBytes, ConvolutionCommon::kQuantHeadLimit);
        int64_t headBytes = 0, indexBytes = 0;
        int bits = 0;
        if (headLimit <= 0 || file.offset(projection.offset) != 0 ||
            !file.read(reinterpret_cast<char*>(head), headLimit) ||
            !ConvolutionCommon::measureQuantWeight(head, headLimit, count, projection.shapeInt32, headBytes, indexBytes,
                                                   &bits) ||
            projection.weightBytes - headBytes < indexBytes) {
            MNN_ERROR("IndexedLinear: %s expert %d has an unreadable quant header\n", desc.name.c_str(), expert);
            return INVALID_VALUE;
        }
        if (bits == 0) {
            return NOT_SUPPORT;
        }
        layout.bits = std::max(layout.bits, bits);
        layout.blockCount = std::max(layout.blockCount, (int)blocks);
    }
    layout.blockSize = desc.inputChannels / layout.blockCount;
    return NO_ERROR;
}

#endif // MNN_EXPERT_STREAMING

} // namespace MNN

#endif // MNN_SUPPORT_TRANSFORMER_FUSE
