//
//  FusedProjCommon.hpp
//  MNN
//
//  Shared member-op construction for the export-time fused projection op
//  (OpType_FusedLinear).
//
//  Conventions (do not change one side only):
//    - MUL_SILU:        out = in0 * silu(in1)  ->  in0 = up, in1 = gate
//    - binary RMSNorm:  in [residual, hidden], out [residual_out, normalized]
//

#ifndef FusedProjCommon_hpp
#define FusedProjCommon_hpp

#include <memory>
#include "core/AutoStorage.h"
#include "MNN_generated.h"

namespace MNN {
namespace FusedProjCommon {

// Serializes a builder into a BufferStorage. The returned storage owns the
// bytes; the Op pointer obtained from it stays valid for the storage lifetime.
inline std::shared_ptr<BufferStorage> finish(flatbuffers::FlatBufferBuilder& builder,
                                             flatbuffers::Offset<Op> op) {
    builder.Finish(op);
    std::shared_ptr<BufferStorage> storage(new BufferStorage);
    storage->storage = builder.ReleaseRaw(storage->allocated_size, storage->offset);
    return storage;
}

// Conv1x1 member op. externalPath is copied over when non-null, so a child
// created from this op can still resolve externally stored weights.
inline std::shared_ptr<BufferStorage> makeConvOp(const Convolution2D* conv, MNN_DATA_FORMAT fmt,
                                                 const flatbuffers::String* externalPath = nullptr) {
    flatbuffers::FlatBufferBuilder builder(1024);
    std::unique_ptr<Convolution2DT> convT(conv->UnPack());
    auto convOffset = Convolution2D::Pack(builder, convT.get());
    // Sub-objects must be finished before the parent table is started.
    flatbuffers::Offset<flatbuffers::String> pathOffset = 0;
    if (externalPath != nullptr) {
        pathOffset = builder.CreateString(externalPath->str());
    }
    OpBuilder opB(builder);
    opB.add_type(OpType_Convolution);
    opB.add_main(convOffset.Union());
    opB.add_main_type(OpParameter_Convolution2D);
    opB.add_defaultDimentionFormat(fmt);
    if (!pathOffset.IsNull()) {
        opB.add_externalPath(pathOffset);
    }
    return finish(builder, opB.Finish());
}

// MUL_SILU binary op: out = in0 * silu(in1), so in0 = up and in1 = gate.
inline std::shared_ptr<BufferStorage> makeMulSiluOp(MNN_DATA_FORMAT fmt) {
    flatbuffers::FlatBufferBuilder builder(256);
    BinaryOpBuilder binaryB(builder);
    binaryB.add_opType(BinaryOpOperation_MUL_SILU);
    auto mainOffset = binaryB.Finish().Union();
    OpBuilder opB(builder);
    opB.add_type(OpType_BinaryOp);
    opB.add_main(mainOffset);
    opB.add_main_type(OpParameter_BinaryOp);
    opB.add_defaultDimentionFormat(fmt);
    return finish(builder, opB.Finish());
}

inline std::shared_ptr<BufferStorage> makeMulOp(MNN_DATA_FORMAT fmt) {
    flatbuffers::FlatBufferBuilder builder(256);
    auto binary = CreateBinaryOp(builder, BinaryOpOperation_MUL);
    OpBuilder op(builder);
    op.add_type(OpType_BinaryOp);
    op.add_main_type(OpParameter_BinaryOp);
    op.add_main(binary.Union());
    op.add_defaultDimentionFormat(fmt);
    return finish(builder, op.Finish());
}

// Binary RMSNorm: in [residual, hidden], out [residual_out, normalized].
inline std::shared_ptr<BufferStorage> makeLayerNormOp(const LayerNorm* ln, MNN_DATA_FORMAT fmt) {
    flatbuffers::FlatBufferBuilder builder(1024);
    std::unique_ptr<LayerNormT> lnT(ln->UnPack());
    auto lnOffset = LayerNorm::Pack(builder, lnT.get());
    OpBuilder opB(builder);
    opB.add_type(OpType_LayerNorm);
    opB.add_main(lnOffset.Union());
    opB.add_main_type(OpParameter_LayerNorm);
    opB.add_defaultDimentionFormat(fmt);
    return finish(builder, opB.Finish());
}

inline bool validParams(const Op* op, size_t numInputs, size_t numOutputs) {
    auto param = op->main_as_FusedLinearParam();
    if (nullptr == param || nullptr == param->convs()) {
        return false;
    }
    const auto count = param->convs()->size();
    if (param->row_mul()) {
        if (count != 1 || param->act_silu_mul() || param->has_ln() || numInputs != 2 || numOutputs != 1) {
            return false;
        }
    } else {
        const bool gateUp = param->act_silu_mul();
        if (count < 2 || count > 5 || (gateUp && count != 2) || (param->has_ln() && !param->ln()) ||
            numInputs != 1u + param->has_ln() || numOutputs != (gateUp ? 1u : count) + param->has_ln()) {
            return false;
        }
    }
    for (auto conv : *param->convs()) {
        auto c = conv ? conv->common() : nullptr;
        if (!c || c->outputCount() <= 0 || c->group() != 1 || c->kernelX() != 1 || c->kernelY() != 1 ||
            c->dilateX() != 1 || c->dilateY() != 1 || c->strideX() != 1 || c->strideY() != 1 ||
            c->padX() != 0 || c->padY() != 0 || (conv->quanParameter() && conv->quanParameter()->has_scaleInt())) {
            return false;
        }
    }
    return true;
}

inline const Op* opOf(const std::shared_ptr<BufferStorage>& storage) {
    return flatbuffers::GetRoot<Op>(storage->buffer());
}

inline bool convChannelsCompatible(const Convolution2DCommon* t, const Convolution2DCommon* s) {
    return t->inputCount() == s->inputCount() && t->outputCount() == s->outputCount() && t->group() == s->group();
}

inline bool convGeometryCompatible(const Convolution2DCommon* t, const Convolution2DCommon* s) {
    return t->kernelX() == s->kernelX() && t->kernelY() == s->kernelY() &&
           t->strideX() == s->strideX() && t->strideY() == s->strideY() &&
           t->dilateX() == s->dilateX() && t->dilateY() == s->dilateY() &&
           t->padX() == s->padX() && t->padY() == s->padY();
}

inline bool convActivationCompatible(const Convolution2DCommon* t, const Convolution2DCommon* s) {
    return t->relu() == s->relu() && t->relu6() == s->relu6() && t->hasOutputShape() == s->hasOutputShape();
}

inline bool convQuantCompatible(const Convolution2D* t, const Convolution2D* s) {
    auto qt = t->quanParameter();
    auto qs = s->quanParameter();
    if ((nullptr == qt) != (nullptr == qs)) {
        return false;
    }
    if (nullptr == qt) {
        return true;
    }
    return qt->type() == qs->type() && qt->aMaxOrBits() == qs->aMaxOrBits() && qt->aMin() == qs->aMin() &&
           qt->readType() == qs->readType() && qt->shapeInt32() == qs->shapeInt32() &&
           qt->has_scaleInt() == qs->has_scaleInt() && qt->scaleStorage() == qs->scaleStorage();
}

inline bool convCloneCompatible(const Convolution2D* target, const Convolution2D* source) {
    auto ct = target ? target->common() : nullptr;
    auto cs = source ? source->common() : nullptr;
    if (nullptr == ct || nullptr == cs) {
        return false;
    }
    return convChannelsCompatible(ct, cs) && convGeometryCompatible(ct, cs) &&
           convActivationCompatible(ct, cs) && convQuantCompatible(target, source);
}

} // namespace FusedProjCommon
} // namespace MNN

#endif /* FusedProjCommon_hpp */
