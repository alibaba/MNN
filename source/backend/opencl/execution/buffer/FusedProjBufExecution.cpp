//
//  FusedProjBufExecution.cpp
//  MNN
//
//  OpenCL FusedLinear drives the member projections on both images and buffers.
//  Compatible int4 decode projections share a single buffer GEMV dispatch.
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#include "backend/opencl/execution/buffer/FusedProjBufExecution.hpp"
#include "core/FusedProjCommon.hpp"
#include "backend/opencl/execution/image/LayerNormExecution.hpp"
#if defined(MNN_LOW_MEMORY) && !defined(MNN_OPENCL_BUFFER_CLOSED)
#include "backend/opencl/execution/buffer/ConvBufLowMemoryExecution.hpp"
#endif

namespace MNN {
namespace OpenCL {

// One dispatch spans members of different output widths; 64 measured best on Adreno.
static int _fusedGemvWgs(uint32_t maxWorkGroupSize) {
    int wgs = 64;
    while (wgs > 8 && (uint32_t)wgs > maxWorkGroupSize) {
        wgs /= 2;
    }
    return wgs;
}

static std::shared_ptr<Tensor> _makeLike(const Tensor *like, int channel) {
    auto shape = like->shape();
    if (shape.size() >= 2) {
        shape[1] = channel;
    }
    std::shared_ptr<Tensor> t(Tensor::createDevice(shape, like->getType(), like->getDimensionType()));
    TensorUtils::getDescribe(t.get())->dimensionFormat = MNN_DATA_FORMAT_NC4HW4;
    return t;
}

FusedProjBufExecution::FusedProjBufExecution(const std::vector<Tensor *> &inputs,
                                             const std::vector<Tensor *> &outputs, const MNN::Op *op,
                                             Backend *backend)
    : CommonExecution(backend, op) {
    mParam      = op->main_as_FusedLinearParam();
    mIsGateUp   = mParam->act_silu_mul();
    mHasLn      = mParam->has_ln() && mParam->ln() != nullptr;
    mNumConvs   = (int)mParam->convs()->size();
    mNumProjOut = mIsGateUp ? 1 : mNumConvs;
    mSubOps.reset(new FusedProjSubOps);
    const auto fmt = op->defaultDimentionFormat();
    mSubOps->convs.resize(mNumConvs);
    for (int i = 0; i < mNumConvs; ++i) {
        mSubOps->convs[i] =
            FusedProjCommon::makeConvOp(mParam->convs()->GetAs<Convolution2D>(i), fmt, op->externalPath());
    }
    if (mIsGateUp) {
        mSubOps->mulSilu = FusedProjCommon::makeMulSiluOp(fmt);
    }
    if (mHasLn) {
        mSubOps->layerNorm = FusedProjCommon::makeLayerNormOp(mParam->ln(), fmt);
    }
    if (!_createWeightedChildren(backend)) {
        mValid = false;
    }
}

FusedProjBufExecution::FusedProjBufExecution(std::shared_ptr<FusedProjSubOps> subOps, const MNN::Op *op,
                                             Backend *backend)
    : CommonExecution(backend, op) {
    mParam      = op->main_as_FusedLinearParam();
    mIsGateUp   = mParam->act_silu_mul();
    mHasLn      = mParam->has_ln() && mParam->ln() != nullptr;
    mNumConvs   = (int)mParam->convs()->size();
    mNumProjOut = mIsGateUp ? 1 : mNumConvs;
    mSubOps     = subOps;
}

// Create the weight-carrying children before the first onResize. Module::clone
// shares their resources through each child's own onClone, and mmap-backed
// resources must be allocated before onClearBuffer seals the pool.
bool FusedProjBufExecution::_createWeightedChildren(Backend* backend) {
    mConvs.resize(mNumConvs);
    for (int i = 0; i < mNumConvs; ++i) {
        auto conv = mParam->convs()->GetAs<Convolution2D>(i);
        // The conv creator inspects the tensors for dispatch selection; feed
        // shaped dummies (weights come from the op, not the tensors).
        std::shared_ptr<Tensor> dummyIn(Tensor::createDevice<float>({1, conv->common()->inputCount(), 1, 1}));
        std::shared_ptr<Tensor> dummyOut(Tensor::createDevice<float>({1, conv->common()->outputCount(), 1, 1}));
        TensorUtils::getDescribe(dummyIn.get())->dimensionFormat = MNN_DATA_FORMAT_NC4HW4;
        TensorUtils::getDescribe(dummyOut.get())->dimensionFormat = MNN_DATA_FORMAT_NC4HW4;
        Execution* exe = backend->onCreate({dummyIn.get()}, {dummyOut.get()}, FusedProjCommon::opOf(mSubOps->convs[i]));
        if (exe == nullptr) {
            return false;
        }
        mConvs[i].reset(exe);
    }
    if (mHasLn) {
        auto norm = FusedProjCommon::opOf(mSubOps->layerNorm);
        if (static_cast<OpenCLBackend*>(backend)->getMemoryType() == IMAGE) {
            mLn.reset(new LayerNormExecution(std::vector<Tensor*>{}, norm, backend));
        } else {
            mLn.reset(backend->onCreate({}, {}, norm));
        }
        if (!mLn || !mLn->valid()) {
            return false;
        }
    }
    return true;
}

bool FusedProjBufExecution::_createMulSilu(Backend* backend, const std::vector<Tensor*>& outputs) {
    // The fused GEMV applies the SiLU-mul in registers, so no child is needed.
    if (mIsGateUp && !mUseFusedGemv && !mMulSilu) {
        // MUL_SILU: out = in0 * silu(in1), so in0 = up and in1 = gate.
        Execution* exe =
            backend->onCreate({mUp.get(), mGate.get()}, {outputs[0]}, FusedProjCommon::opOf(mSubOps->mulSilu));
        if (exe == nullptr) {
            return false;
        }
        mMulSilu.reset(exe);
    }
    return true;
}

bool FusedProjBufExecution::_cloneChild(const std::shared_ptr<Execution>& src, Backend* bn,
                                        const std::shared_ptr<BufferStorage>& op, std::shared_ptr<Execution>& dst) {
    Execution* exe = nullptr;
    if (!src->onClone(bn, FusedProjCommon::opOf(op), &exe) || nullptr == exe) {
        return false;
    }
    dst.reset(exe);
    return true;
}

bool FusedProjBufExecution::onClone(Backend* bn, const Op* op, Execution** dst) {
    if (!mValid || (int)mConvs.size() != mNumConvs || (mHasLn && !mLn)) {
        return false;
    }
    if (nullptr == dst) {
        for (int i = 0; i < mNumConvs; ++i) {
            if (!mConvs[i]->onClone(bn, FusedProjCommon::opOf(mSubOps->convs[i]), nullptr)) {
                return false;
            }
        }
        return !mHasLn || mLn->onClone(bn, FusedProjCommon::opOf(mSubOps->layerNorm), nullptr);
    }
    // mMulSilu carries no weights; the clone re-creates it on its first
    // onResize. LN is cloned because the shared old sub-op can still contain
    // only external metadata after rearrange has inlined the target op.
    std::unique_ptr<FusedProjBufExecution> clone(new FusedProjBufExecution(mSubOps, op, bn));
    clone->mConvs.resize(mNumConvs);
    for (int i = 0; i < mNumConvs; ++i) {
        if (!_cloneChild(mConvs[i], bn, mSubOps->convs[i], clone->mConvs[i])) {
            return false;
        }
    }
    if (mHasLn && !_cloneChild(mLn, bn, mSubOps->layerNorm, clone->mLn)) {
        return false;
    }
    *dst = clone.release();
    return true;
}

// One dispatch for the whole group needs every member to be an int4 conv1x1 the
// member kernel would have run as a GEMV, with no channel leaves, and all of
// them packed the same way (the fused kernel binds one set of build options).
// Anything else keeps the per-member children.
bool FusedProjBufExecution::_fusedGemvUsable(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    mConvRes.clear();
#if !defined(MNN_LOW_MEMORY) || defined(MNN_OPENCL_BUFFER_CLOSED)
    return false;
#else
    if ((int)mConvs.size() != mNumConvs) {
        return false;
    }
    if (mNumConvs < 2 || mNumConvs > 5) {
        return false;
    }
    auto openCLBackend = static_cast<OpenCLBackend*>(backend());
    // The children inherit from ConvBufCommonExecution (which exposes
    // getConvResource()) exactly when ConvolutionBufCreator took its low-memory
    // branch: memory mode Low, an int-quantized non-scaleInt weight, one input.
    if (openCLBackend->getMemoryType() != BUFFER || openCLBackend->getMemory() != BackendConfig::Memory_Low) {
        return false;
    }
    Tensor* hidden = mHasLn ? inputs[1] : inputs[0];
    auto hiddenShape = tensorShapeFormat(hidden);
    // Decode only: the kernel walks input and output as one flat channel vector.
    if (hiddenShape[0] * hiddenShape[1] * hiddenShape[2] != 1) {
        return false;
    }
    for (int i = 0; i < mNumConvs; ++i) {
        auto quan = mParam->convs()->GetAs<Convolution2D>(i)->quanParameter();
        if (nullptr == quan || quan->has_scaleInt()) {
            return false;
        }
        if (1 != quan->type() && 2 != quan->type() && 4 != quan->type()) {
            return false;
        }
        // Safe: the memory-mode-Low guard above guarantees ConvolutionBufCreator
        // produced ConvBufLowMemoryExecution instances; getConvResource() is
        // inherited from ConvBufCommonExecution.
        auto res = static_cast<ConvBufLowMemoryExecution*>(mConvs[i].get())->getConvResource();
        if (nullptr == res || !res->mConv1x1Opt || 4 != res->mNumQuantBit) {
            return false;
        }
        if (res->mRelu || res->mRelu6 || res->mPrelu) {
            return false;
        }
        if (nullptr == res->mDequantScaleOffsetBuffer || nullptr == res->mBias) {
            return false;
        }
        if (nullptr == (res->mUseImage ? (void*)res->mKernelImage.get() : (void*)res->mKernelBuffer.get())) {
            return false;
        }
        // No OUTPUT_CHANNEL_LEAVES / INPUT_CHANNEL_LEAVES handling in the kernel.
        if (0 != (res->mOutputChannel % 8) || 0 != (res->mInputChannel % 4)) {
            return false;
        }
        if (res->mBlockSize <= 0 || 0 != (res->mInputChannel % res->mBlockSize)) {
            return false;
        }
        if (res->mInputChannel != hiddenShape[3]) {
            return false;
        }
        if (i > 0) {
            const auto& first = mConvRes[0];
            if (res->mInputChannel != first->mInputChannel || res->mBlockSize != first->mBlockSize ||
                res->mUseImage != first->mUseImage ||
                res->mBuildOptions.count("-DASYMMETRIC") != first->mBuildOptions.count("-DASYMMETRIC")) {
                return false;
            }
        }
        mConvRes.emplace_back(res);
    }
    // gate/up share the tile, so they must share the output width too.
    if (mIsGateUp && mConvRes[0]->mOutputChannel != mConvRes[1]->mOutputChannel) {
        return false;
    }
    return true;
#endif
}

ErrorCode FusedProjBufExecution::onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    auto openCLBackend = static_cast<OpenCLBackend*>(backend());
    auto runtime = openCLBackend->getOpenCLRuntime();
    if (mParam->row_mul()) {
        mUnits.resize(1);
        auto& unit = mUnits.front();
        const uint32_t rows = outputs[0]->batch();
        const uint32_t blocks = UP_DIV(outputs[0]->channel(), 4);
        cl_int status = CL_SUCCESS;
        if (mProjected) {
            unit.kernel = runtime->buildKernel("binary", "projection_row_mul", {"-DPROJECTION_ROW_MUL"},
                                               openCLBackend->getPrecision());
            OPENCL_CHECK_KERNEL(unit.kernel);
            status |= unit.kernel->get().setArg(0, openCLImage(mProjected.get()));
            status |= unit.kernel->get().setArg(1, openCLImage(inputs[1]));
            status |= unit.kernel->get().setArg(2, openCLImage(outputs[0]));
        }
#ifndef MNN_OPENCL_BUFFER_CLOSED
        else {
            unit.kernel = runtime->buildKernel("fused_proj_gemv_buf", "projection_row_mul", {},
                                               openCLBackend->getPrecision());
            OPENCL_CHECK_KERNEL(unit.kernel);
            status |= unit.kernel->get().setArg(0, openCLBuffer(outputs[0]));
            status |= unit.kernel->get().setArg(1, openCLBuffer(inputs[1]));
            status |= unit.kernel->get().setArg(2, rows);
        }
#endif
        MNN_CHECK_CL_SUCCESS(status, "projection_row_mul");
        unit.globalWorkSize = {blocks, rows};
        unit.localWorkSize = {0, 0};
        openCLBackend->recordKernel2d(unit.kernel, {blocks, rows}, {0, 0});
        return NO_ERROR;
    }
#if !defined(MNN_LOW_MEMORY) || defined(MNN_OPENCL_BUFFER_CLOSED)
    return NOT_SUPPORT;
#else
    Tensor* projInput = mHasLn ? mNormalized.get() : inputs[0];
    const auto& first = mConvRes[0];
    const int srcChannelC4 = UP_DIV(first->mInputChannel, 4);

    int totalTiles = 0;
    cl_int8 ocTiles = {};
    cl_int8 dstChannelC4 = {};
    cl_float8 coef = {};
    for (int i = 0; i < mNumConvs; ++i) {
        ocTiles.s[i] = UP_DIV(mConvRes[i]->mOutputChannel, 8);
        dstChannelC4.s[i] = UP_DIV(mConvRes[i]->mOutputChannel, 4);
        coef.s[i] = mConvRes[i]->mCoef;
        totalTiles += ocTiles.s[i];
    }
    // gate/up: both members share one tile, and the SiLU-mul happens in registers.
    if (mIsGateUp) {
        totalTiles = ocTiles.s[0];
    }

    std::set<std::string> buildOptions;
    const int wgs = _fusedGemvWgs(std::min(runtime->getMaxWorkItemSizes()[0], (uint32_t)runtime->MaxWorkGroupSize()));
    buildOptions.emplace("-DWGS=" + std::to_string(wgs));
    buildOptions.emplace("-DNUM_CONV=" + std::to_string(mNumConvs));
    if (mIsGateUp) {
        buildOptions.emplace("-DFUSE_SILU_MUL");
    }
    if (first->mBuildOptions.count("-DASYMMETRIC") > 0) {
        buildOptions.emplace("-DASYMMETRIC");
    }
    if (first->mUseImage) {
        buildOptions.emplace("-DUSE_IMAGE");
    }

    mUnits.resize(1);
    auto& unit = mUnits[0];
    unit.kernel =
        runtime->buildKernel("fused_proj_gemv_buf", "fused_proj_gemv_buf", buildOptions, openCLBackend->getPrecision());
    OPENCL_CHECK_KERNEL(unit.kernel);
    mFusedGws = {(uint32_t)wgs, (uint32_t)totalTiles};
    mFusedLws = {(uint32_t)wgs, 1};

    uint32_t idx = 0;
    cl_int ret = CL_SUCCESS;
    ret |= unit.kernel->get().setArg(idx++, mFusedGws[0]);
    ret |= unit.kernel->get().setArg(idx++, mFusedGws[1]);
    ret |= unit.kernel->get().setArg(idx++, openCLBuffer(projInput));
    for (int i = 0; i < mNumConvs; ++i) {
        if (mConvRes[i]->mUseImage) {
            ret |= unit.kernel->get().setArg(idx++, *mConvRes[i]->mKernelImage.get());
        } else {
            ret |= unit.kernel->get().setArg(idx++, *mConvRes[i]->mKernelBuffer.get());
        }
    }
    for (int i = 0; i < mNumConvs; ++i) {
        ret |= unit.kernel->get().setArg(idx++, *mConvRes[i]->mDequantScaleOffsetBuffer.get());
    }
    for (int i = 0; i < mNumConvs; ++i) {
        ret |= unit.kernel->get().setArg(idx++, openCLBuffer(mConvRes[i]->mBias.get()));
    }
    // gate/up writes the single group output; the QKV flavour writes one per member.
    const int numOut = mIsGateUp ? 1 : mNumConvs;
    for (int i = 0; i < numOut; ++i) {
        ret |= unit.kernel->get().setArg(idx++, openCLBuffer(outputs[i]));
    }
    ret |= unit.kernel->get().setArg(idx++, static_cast<int32_t>(srcChannelC4));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int32_t>(first->mInputChannel / first->mBlockSize));
    ret |= unit.kernel->get().setArg(idx++, dstChannelC4);
    ret |= unit.kernel->get().setArg(idx++, ocTiles);
    ret |= unit.kernel->get().setArg(idx++, coef);
    MNN_CHECK_CL_SUCCESS(ret, "setArg fused_proj_gemv_buf");

    openCLBackend->recordKernel2d(unit.kernel, mFusedGws, mFusedLws);
    unit.globalWorkSize = {mFusedGws[0], mFusedGws[1]};
    unit.localWorkSize = {mFusedLws[0], mFusedLws[1]};
    return NO_ERROR;
#endif
}

ErrorCode FusedProjBufExecution::onResize(const std::vector<Tensor *> &inputs,
                                          const std::vector<Tensor *> &outputs) {
    auto openCLBackend = static_cast<OpenCLBackend *>(backend());
    Tensor *hidden = mHasLn ? inputs[1] : inputs[0];
    // Backend::DYNAMIC, not DYNAMIC_IN_EXECUTION: the latter parks an
    // OpenCLBufferNode* in deviceId, which only openCLDeferBuffer can read, and
    // every child execution here reaches for openCLBuffer.
    if (mParam->row_mul()) {
        Tensor* projected = outputs[0];
        if (openCLBackend->getMemoryType() == IMAGE) {
            mProjected = _makeLike(hidden, outputs[0]->channel());
            OPENCL_CHECK_ALLOC(openCLBackend->onAcquireBuffer(mProjected.get(), Backend::DYNAMIC));
            projected = mProjected.get();
        }
        auto err = mConvs[0]->onResize({hidden}, {projected});
        if (err == NO_ERROR) {
            err = CommonExecution::onResize(inputs, outputs);
        }
        if (mProjected) {
            openCLBackend->onReleaseBuffer(projected, Backend::DYNAMIC);
        }
        return err;
    }
    mUseFusedGemv = _fusedGemvUsable(inputs, outputs);
    if (mHasLn) {
        mNormalized = _makeLike(hidden, hidden->length(1));
        OPENCL_CHECK_ALLOC(openCLBackend->onAcquireBuffer(mNormalized.get(), Backend::DYNAMIC));
    }
    if (mIsGateUp && !mUseFusedGemv) {
        // QKV convs write straight to the group outputs; only the gate/up
        // flavour needs the two projection results staged for MUL_SILU.
        const int oc = outputs[0]->length(1);
        mGate = _makeLike(hidden, oc);
        mUp   = _makeLike(hidden, oc);
        OPENCL_CHECK_ALLOC(openCLBackend->onAcquireBuffer(mGate.get(), Backend::DYNAMIC));
        OPENCL_CHECK_ALLOC(openCLBackend->onAcquireBuffer(mUp.get(), Backend::DYNAMIC));
    }
    if (!_createMulSilu(openCLBackend, outputs)) {
        MNN_ERROR("FusedProjBufExecution: failed to create sub-executions\n");
        return NOT_SUPPORT;
    }
    ErrorCode err;
    if (mUseFusedGemv) {
        // The binary RMSNorm prologue stays a child; the projections collapse
        // into the single GEMV that onEncode records.
        err = NO_ERROR;
        if (mHasLn) {
            err = mLn->onResize({inputs[0], inputs[1]}, {outputs[mNumProjOut], mNormalized.get()});
        }
        if (NO_ERROR == err) {
            err = CommonExecution::onResize(inputs, outputs);
        }
    } else {
        err = _forEachChild(&Execution::onResize, inputs, outputs);
    }
    if (mGate) {
        openCLBackend->onReleaseBuffer(mGate.get(), Backend::DYNAMIC);
        openCLBackend->onReleaseBuffer(mUp.get(), Backend::DYNAMIC);
    }
    if (mNormalized) {
        openCLBackend->onReleaseBuffer(mNormalized.get(), Backend::DYNAMIC);
    }
    return err;
}

template <typename F>
ErrorCode FusedProjBufExecution::_forEachChild(F run, const std::vector<Tensor*>& inputs,
                                               const std::vector<Tensor*>& outputs) {
    mConvInput[0] = inputs[0];
    if (mHasLn) {
        auto err = (mLn.get()->*run)(inputs, {outputs[mNumProjOut], mNormalized.get()});
        if (err != NO_ERROR) {
            return err;
        }
        mConvInput[0] = mNormalized.get();
    }
    for (int i = 0; i < mNumConvs; ++i) {
        mConvOutput[0] = mIsGateUp ? (i == 0 ? mGate.get() : mUp.get()) : outputs[i];
        auto err = (mConvs[i].get()->*run)(mConvInput, mConvOutput);
        if (err != NO_ERROR) {
            return err;
        }
    }
    return mIsGateUp ? (mMulSilu.get()->*run)({mUp.get(), mGate.get()}, {outputs[0]}) : NO_ERROR;
}

ErrorCode FusedProjBufExecution::onExecute(const std::vector<Tensor *> &inputs,
                                           const std::vector<Tensor *> &outputs) {
    if (mParam->row_mul()) {
        auto err = mConvs[0]->onExecute({inputs[0]}, {mProjected ? mProjected.get() : outputs[0]});
        return err == NO_ERROR ? CommonExecution::onExecute(inputs, outputs) : err;
    }
    if (mUseFusedGemv) {
        if (mHasLn) {
            auto err = mLn->onExecute({inputs[0], inputs[1]}, {outputs[mNumProjOut], mNormalized.get()});
            if (err != NO_ERROR) {
                return err;
            }
        }
        return CommonExecution::onExecute(inputs, outputs);
    }
    return _forEachChild(&Execution::onExecute, inputs, outputs);
}

class FusedProjBufCreator : public OpenCLBackend::Creator {
public:
    virtual ~FusedProjBufCreator() = default;
    virtual Execution *onCreate(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs,
                                const MNN::Op *op, Backend *backend) const override {
        if (!FusedProjCommon::validParams(op, inputs.size(), outputs.size())) {
            return nullptr;
        }
        // The member conv executions would have set this on the real tensors in
        // the decomposed graph; keep the packing decision identical.
        for (auto t : inputs) {
            TensorUtils::setTensorSupportPack(t, false);
        }
        for (auto t : outputs) {
            TensorUtils::setTensorSupportPack(t, false);
        }
        OPENCL_CREATOR_CHECK(new FusedProjBufExecution(inputs, outputs, op, backend));
    }
};

REGISTER_OPENCL_OP_CREATOR_TRANSFORMER(FusedProjBufCreator, OpType_FusedLinear, IMAGE);
#ifndef MNN_OPENCL_BUFFER_CLOSED
REGISTER_OPENCL_OP_CREATOR_TRANSFORMER(FusedProjBufCreator, OpType_FusedLinear, BUFFER);
#endif

} // namespace OpenCL
} // namespace MNN

#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
