#include "CANNFusedProj.hpp"
#include "CANNConvolution.hpp"

#include "MNN_generated.h"
#include "core/FusedProjCommon.hpp"
#include "core/TensorUtils.hpp"

namespace MNN {
namespace CANN {

namespace {

static std::shared_ptr<Tensor> makeLikeTensor(const Tensor* like, int channel) {
    auto shape = like->shape();
    if (shape.size() >= 2) {
        shape[1] = channel;
    }
    std::shared_ptr<Tensor> t(Tensor::createDevice(shape, like->getType(), like->getDimensionType()));
    TensorUtils::getDescribe(t.get())->dimensionFormat = TensorUtils::getDescribe(like)->dimensionFormat;
    return t;
}

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
static std::shared_ptr<BufferStorage> makeSlimConvOp(const Convolution2D* conv, MNN_DATA_FORMAT fmt) {
    flatbuffers::FlatBufferBuilder builder(512);
    std::unique_ptr<Convolution2DT> convT(conv->UnPack());
    convT->weight.clear();
    convT->bias.clear();
    convT->external.clear();
    if (convT->quanParameter) {
        convT->quanParameter->buffer.clear();
        convT->quanParameter->alpha.clear();
        convT->quanParameter->alphaFp16.clear();
    }
    if (convT->symmetricQuan) {
        convT->symmetricQuan->weight.clear();
        convT->symmetricQuan->bias.clear();
    }
    auto convOffset = Convolution2D::Pack(builder, convT.get());
    OpBuilder opB(builder);
    opB.add_type(OpType_Convolution);
    opB.add_main(convOffset.Union());
    opB.add_main_type(OpParameter_Convolution2D);
    opB.add_defaultDimentionFormat(fmt);
    return FusedProjCommon::finish(builder, opB.Finish());
}

static std::shared_ptr<BufferStorage> makeLayerNormOpWithExt(const LayerNorm* ln, MNN_DATA_FORMAT fmt,
                                                             const flatbuffers::String* externalPath, bool slim) {
    flatbuffers::FlatBufferBuilder builder(slim ? 256 : 1024);
    std::unique_ptr<LayerNormT> lnT(ln->UnPack());
    if (slim) {
        lnT->gamma.clear();
        lnT->beta.clear();
        lnT->external.clear();
    }
    auto lnOffset = LayerNorm::Pack(builder, lnT.get());
    flatbuffers::Offset<flatbuffers::String> extOffset = 0;
    if (!slim && externalPath != nullptr) {
        extOffset = builder.CreateString(externalPath->c_str(), externalPath->size());
    }
    OpBuilder opB(builder);
    opB.add_type(OpType_LayerNorm);
    opB.add_main(lnOffset.Union());
    opB.add_main_type(OpParameter_LayerNorm);
    opB.add_defaultDimentionFormat(fmt);
    if (!slim && externalPath != nullptr) {
        opB.add_externalPath(extOffset);
    }
    return FusedProjCommon::finish(builder, opB.Finish());
}

static bool isValidFusedProjParams(const Op* op, size_t numInputs, size_t numOutputs) {
    if (!op || !FusedProjCommon::validParams(op, numInputs, numOutputs)) {
        return false;
    }
    const auto* param = op->main_as_FusedLinearParam();
    for (const auto* conv : *param->convs()) {
        const auto* c = conv->common();
        if (c->relu() || c->relu6() || c->padMode() == PadMode_SAME) {
            return false;
        }
        if (c->pads() != nullptr) {
            for (int i = 0; i < static_cast<int>(c->pads()->size()); ++i) {
                if (c->pads()->Get(i) != 0) {
                    return false;
                }
            }
        }
    }
    return true;
}
#endif

} // namespace

CANNFusedProj::CANNFusedProj(CANNExecutionBackend* backend, std::shared_ptr<Shared> shared)
    : Execution(backend), mShared(std::move(shared)) {}

CANNFusedProj* CANNFusedProj::create(CANNExecutionBackend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                                     const std::vector<Tensor*>& outputs) {
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
    if (!backend || !op || !isValidFusedProjParams(op, inputs.size(), outputs.size())) {
        return nullptr;
    }
    const auto* param = op->main_as_FusedLinearParam();
    if (!param || param->row_mul() || !param->convs() || param->convs()->size() == 0) {
        return nullptr;
    }
    const auto fmt = op->defaultDimentionFormat();
    std::shared_ptr<Shared> shared(new Shared);
    shared->gateUp = param->act_silu_mul();
    shared->hasLn = param->has_ln() && param->ln() != nullptr;
    const int numConvs = static_cast<int>(param->convs()->size());
    shared->inputCount = param->convs()->GetAs<Convolution2D>(0)->common()->inputCount();

    std::unique_ptr<CANNFusedProj> exe(new CANNFusedProj(backend, shared));
    int firstOc = 0;
    for (int i = 0; i < numConvs; ++i) {
        shared->convOps.emplace_back(
            FusedProjCommon::makeConvOp(param->convs()->GetAs<Convolution2D>(i), fmt, op->externalPath()));
        if (i == 0) {
            firstOc = FusedProjCommon::opOf(shared->convOps.back())->main_as_Convolution2D()->common()->outputCount();
        }
    }

    if (shared->gateUp && numConvs == 2) {
        if (auto* fused = CANNConvolution::createFusedGateUp(backend, FusedProjCommon::opOf(shared->convOps[0]),
                                                             FusedProjCommon::opOf(shared->convOps[1]))) {
            exe->mFusedGateUp.reset(fused);
        }
    }

    if (!exe->mFusedGateUp) {
        exe->mConvs.reserve(numConvs);
        for (int i = 0; i < numConvs; ++i) {
            const Op* convOp = FusedProjCommon::opOf(shared->convOps[i]);
            const auto* common = convOp->main_as_Convolution2D()->common();
            std::shared_ptr<Tensor> dummyIn(Tensor::createDevice<float>({1, common->inputCount(), 1, 1}));
            std::shared_ptr<Tensor> dummyOut(Tensor::createDevice<float>({1, common->outputCount(), 1, 1}));
            TensorUtils::getDescribe(dummyIn.get())->dimensionFormat = MNN_DATA_FORMAT_NC4HW4;
            TensorUtils::getDescribe(dummyOut.get())->dimensionFormat = MNN_DATA_FORMAT_NC4HW4;
            Execution* child = backend->onCreate({dummyIn.get()}, {dummyOut.get()}, convOp);
            if (!child) {
                return nullptr;
            }
            exe->mConvs.emplace_back(child);
        }

        if (shared->gateUp) {
            shared->mulSiluOp = FusedProjCommon::makeMulSiluOp(fmt);
            std::shared_ptr<Tensor> dummyA(Tensor::createDevice<float>({1, firstOc, 1, 1}));
            std::shared_ptr<Tensor> dummyB(Tensor::createDevice<float>({1, firstOc, 1, 1}));
            std::shared_ptr<Tensor> dummyC(Tensor::createDevice<float>({1, firstOc, 1, 1}));
            TensorUtils::getDescribe(dummyA.get())->dimensionFormat = MNN_DATA_FORMAT_NC4HW4;
            TensorUtils::getDescribe(dummyB.get())->dimensionFormat = MNN_DATA_FORMAT_NC4HW4;
            TensorUtils::getDescribe(dummyC.get())->dimensionFormat = MNN_DATA_FORMAT_NC4HW4;
            Execution* mul = backend->onCreate({dummyA.get(), dummyB.get()}, {dummyC.get()},
                                               FusedProjCommon::opOf(shared->mulSiluOp));
            if (!mul) {
                return nullptr;
            }
            exe->mMulSilu.reset(mul);
        }
    }

    // Slim retained metadata ops so unpacked raw weight buffers are freed immediately after packing into ION/Host
    // banks.
    for (int i = 0; i < numConvs; ++i) {
        shared->convOps[static_cast<size_t>(i)] = makeSlimConvOp(param->convs()->GetAs<Convolution2D>(i), fmt);
    }

    if (shared->hasLn) {
        auto fullLnOp = makeLayerNormOpWithExt(param->ln(), fmt, op->externalPath(), /*slim=*/false);
        std::shared_ptr<Tensor> dummyLn0(Tensor::createDevice<float>({1, shared->inputCount, 1, 1}));
        std::shared_ptr<Tensor> dummyLn1(Tensor::createDevice<float>({1, shared->inputCount, 1, 1}));
        TensorUtils::getDescribe(dummyLn0.get())->dimensionFormat = MNN_DATA_FORMAT_NC4HW4;
        TensorUtils::getDescribe(dummyLn1.get())->dimensionFormat = MNN_DATA_FORMAT_NC4HW4;
        Execution* ln = backend->onCreate({dummyLn0.get(), dummyLn1.get()}, {dummyLn0.get(), dummyLn1.get()},
                                          FusedProjCommon::opOf(fullLnOp));
        if (!ln) {
            return nullptr;
        }
        exe->mLn.reset(ln);
        shared->layerNormOp = makeLayerNormOpWithExt(param->ln(), fmt, nullptr, /*slim=*/true);
    }

    return exe.release();
#else
    (void)backend;
    (void)op;
    (void)inputs;
    (void)outputs;
    return nullptr;
#endif
}

bool CANNFusedProj::onClone(Backend* bn, const Op* op, Execution** dst) {
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
    if (!dst) {
        if (mFusedGateUp && !mFusedGateUp->onClone(nullptr, nullptr, nullptr)) {
            return false;
        }
        for (const auto& conv : mConvs) {
            if (!conv->onClone(nullptr, nullptr, nullptr)) {
                return false;
            }
        }
        if (mMulSilu && !mMulSilu->onClone(nullptr, nullptr, nullptr)) {
            return false;
        }
        if (mLn && !mLn->onClone(nullptr, nullptr, nullptr)) {
            return false;
        }
        return true;
    }
    if (!op) {
        return false;
    }
    const auto* param = op->main_as_FusedLinearParam();
    if (!param || param->row_mul() || !param->convs() ||
        static_cast<int>(param->convs()->size()) != static_cast<int>(mShared->convOps.size())) {
        return false;
    }
    const bool gateUp = param->act_silu_mul();
    const bool hasLn = param->has_ln() && param->ln() != nullptr;
    if (gateUp != mShared->gateUp || hasLn != mShared->hasLn) {
        return false;
    }
    for (size_t i = 0; i < mShared->convOps.size(); ++i) {
        const auto* target = param->convs()->GetAs<Convolution2D>(static_cast<int>(i));
        const auto* source = FusedProjCommon::opOf(mShared->convOps[i])->main_as_Convolution2D();
        if (!FusedProjCommon::convCloneCompatible(target, source)) {
            return false;
        }
    }
    std::unique_ptr<CANNFusedProj> clone(new CANNFusedProj(static_cast<CANNExecutionBackend*>(bn), mShared));
    if (mFusedGateUp) {
        Execution* child = nullptr;
        if (!mFusedGateUp->onClone(bn, FusedProjCommon::opOf(mShared->convOps[0]), &child) || !child) {
            return false;
        }
        clone->mFusedGateUp.reset(child);
    } else {
        clone->mConvs.reserve(mConvs.size());
        for (size_t i = 0; i < mConvs.size(); ++i) {
            Execution* child = nullptr;
            if (!mConvs[i]->onClone(bn, FusedProjCommon::opOf(mShared->convOps[i]), &child) || !child) {
                return false;
            }
            clone->mConvs.emplace_back(child);
        }
    }
    if (mMulSilu) {
        Execution* child = nullptr;
        if (!mMulSilu->onClone(bn, FusedProjCommon::opOf(mShared->mulSiluOp), &child) || !child) {
            return false;
        }
        clone->mMulSilu.reset(child);
    }
    if (mLn) {
        Execution* child = nullptr;
        if (!mLn->onClone(bn, FusedProjCommon::opOf(mShared->layerNormOp), &child) || !child) {
            return false;
        }
        clone->mLn.reset(child);
    }
    *dst = clone.release();
    return true;
#else
    (void)bn;
    (void)op;
    (void)dst;
    return false;
#endif
}

ErrorCode CANNFusedProj::onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    auto* bn = backend();
    const bool gateUp = mShared->gateUp;
    const bool hasLn = mShared->hasLn;
    const int numConvs = static_cast<int>(mConvs.size());
    const int numProjOut = gateUp ? 1 : numConvs;
    Tensor* hidden = hasLn ? inputs[1] : inputs[0];
    Tensor* projInput = hidden;

    mNormalized.reset();
    mGate.reset();
    mUp.reset();
    bool normHeld = false, gateHeld = false, upHeld = false;
    auto releaseTemps = [&]() {
        if (gateHeld) {
            bn->onReleaseBuffer(mGate.get(), Backend::DYNAMIC);
            gateHeld = false;
        }
        if (upHeld) {
            bn->onReleaseBuffer(mUp.get(), Backend::DYNAMIC);
            upHeld = false;
        }
        if (normHeld) {
            bn->onReleaseBuffer(mNormalized.get(), Backend::DYNAMIC);
            normHeld = false;
        }
    };

    if (hasLn) {
        mNormalized = makeLikeTensor(hidden, hidden->length(1));
        if (!bn->onAcquireBuffer(mNormalized.get(), Backend::DYNAMIC)) {
            mNormalized.reset();
            return OUT_OF_MEMORY;
        }
        normHeld = true;
        ErrorCode code = mLn->onResize({inputs[0], inputs[1]}, {outputs[numProjOut], mNormalized.get()});
        if (code != NO_ERROR) {
            releaseTemps();
            return code;
        }
        projInput = mNormalized.get();
    }

    ErrorCode code = NO_ERROR;
    if (mFusedGateUp) {
        code = mFusedGateUp->onResize({projInput}, {outputs[0]});
    } else if (!gateUp) {
        mConvInput[0] = projInput;
        for (int i = 0; i < numConvs && code == NO_ERROR; ++i) {
            mConvOutput[0] = outputs[i];
            code = mConvs[i]->onResize(mConvInput, mConvOutput);
        }
    } else {
        mGate = makeLikeTensor(projInput, outputs[0]->length(1));
        mUp = makeLikeTensor(projInput, outputs[0]->length(1));
        if (!bn->onAcquireBuffer(mGate.get(), Backend::DYNAMIC)) {
            mGate.reset();
            releaseTemps();
            return OUT_OF_MEMORY;
        }
        gateHeld = true;
        if (!bn->onAcquireBuffer(mUp.get(), Backend::DYNAMIC)) {
            mUp.reset();
            releaseTemps();
            return OUT_OF_MEMORY;
        }
        upHeld = true;
        code = mConvs[0]->onResize({projInput}, {mGate.get()});
        if (code == NO_ERROR) {
            code = mConvs[1]->onResize({projInput}, {mUp.get()});
        }
        if (code == NO_ERROR) {
            code = mMulSilu->onResize({mUp.get(), mGate.get()}, {outputs[0]});
        }
    }
    releaseTemps();
    return code;
}

ErrorCode CANNFusedProj::onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    const bool gateUp = mShared->gateUp;
    const int numConvs = static_cast<int>(mConvs.size());
    const int numProjOut = gateUp ? 1 : numConvs;
    Tensor* projInput = mShared->hasLn ? mNormalized.get() : inputs[0];

    if (mShared->hasLn) {
        ErrorCode code = mLn->onExecute({inputs[0], inputs[1]}, {outputs[numProjOut], mNormalized.get()});
        if (code != NO_ERROR) {
            return code;
        }
    }
    if (mFusedGateUp) {
        return mFusedGateUp->onExecute({projInput}, {outputs[0]});
    }
    if (!gateUp) {
        mConvInput[0] = projInput;
        for (int i = 0; i < numConvs; ++i) {
            mConvOutput[0] = outputs[i];
            ErrorCode code = mConvs[i]->onExecute(mConvInput, mConvOutput);
            if (code != NO_ERROR) {
                return code;
            }
        }
        return NO_ERROR;
    }
    ErrorCode code = mConvs[0]->onExecute({projInput}, {mGate.get()});
    if (code == NO_ERROR) {
        code = mConvs[1]->onExecute({projInput}, {mUp.get()});
    }
    if (code == NO_ERROR) {
        code = mMulSilu->onExecute({mUp.get(), mGate.get()}, {outputs[0]});
    }
    return code;
}

} // namespace CANN
} // namespace MNN
