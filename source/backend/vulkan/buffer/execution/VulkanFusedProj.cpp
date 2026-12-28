//
//  VulkanFusedProj.cpp
//  MNN
//
//  FusedLinear shares convolution encoders with the standalone Vulkan operators.
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#include "VulkanFusedProj.hpp"
#include "core/FusedProjCommon.hpp"
#include "core/TensorUtils.hpp"

namespace MNN {

static std::shared_ptr<Tensor> _makeLike(const Tensor* like, int channel) {
    auto shape = like->shape();
    if (shape.size() >= 2) {
        shape[1] = channel;
    }
    std::shared_ptr<Tensor> t(Tensor::createDevice(shape, like->getType(), like->getDimensionType()));
    TensorUtils::getDescribe(t.get())->dimensionFormat = MNN_DATA_FORMAT_NC4HW4;
    return t;
}

VulkanFusedProj::VulkanFusedProj(const Op* op, Backend* backend) : VulkanBasicExecution(backend) {
    mParam      = op->main_as_FusedLinearParam();
    mIsGateUp   = mParam->act_silu_mul();
    mHasLn      = mParam->has_ln() && mParam->ln() != nullptr;
    mNumConvs   = (int)mParam->convs()->size();
    mNumProjOut = mIsGateUp ? 1 : mNumConvs;
    const auto fmt = op->defaultDimentionFormat();
    mConvOps.resize(mNumConvs);
    for (int i = 0; i < mNumConvs; ++i) {
        mConvOps[i] = FusedProjCommon::makeConvOp(mParam->convs()->GetAs<Convolution2D>(i), fmt, op->externalPath());
    }
#ifdef MNN_VULKAN_IMAGE
    if (mHasLn || mIsGateUp || mParam->row_mul()) {
        auto ln = mHasLn ? mParam->ln() : nullptr;
        const int channels = ln && ln->gamma() ? ln->gamma()->size() : 0;
        if (channels && (channels != mParam->convs()->Get(0)->common()->inputCount() ||
                         (ln->beta() && ln->beta()->size() != channels))) {
            mValid = false;
            return;
        }
        auto vk = static_cast<VulkanBackend*>(backend);
        mAffine = std::make_shared<VulkanBuffer>(vk->getMemoryPool(), false, std::max(1, channels * 2) * sizeof(float));
        if (!mAffine->valid()) {
            mValid = false;
            return;
        }
        if (channels) {
            auto data = static_cast<float*>(mAffine->map());
            ::memcpy(data, ln->gamma()->data(), channels * sizeof(float));
            if (ln->beta()) {
                ::memcpy(data + channels, ln->beta()->data(), channels * sizeof(float));
            } else {
                ::memset(data + channels, 0, channels * sizeof(float));
            }
            mAffine->unmap();
        }
    }
#else
    if (mIsGateUp) {
        mMulSiluOp = FusedProjCommon::makeMulSiluOp(fmt);
    }
    if (mHasLn) {
        mLayerNormOp = FusedProjCommon::makeLayerNormOp(mParam->ln(), fmt);
    }
#endif
    if (!_createConvs(backend)) {
        mValid = false;
    }
}

#ifndef MNN_VULKAN_IMAGE
VulkanFusedProj::VulkanFusedProj(const Op* op, Backend* backend,
                                 std::vector<std::shared_ptr<BufferStorage>> convOps,
                                 std::shared_ptr<BufferStorage> mulSiluOp,
                                 std::shared_ptr<BufferStorage> layerNormOp)
    : VulkanBasicExecution(backend) {
    mParam      = op->main_as_FusedLinearParam();
    mIsGateUp   = mParam->act_silu_mul();
    mHasLn      = mParam->has_ln() && mParam->ln() != nullptr;
    mNumConvs   = (int)mParam->convs()->size();
    mNumProjOut = mIsGateUp ? 1 : mNumConvs;
    mConvOps    = std::move(convOps);
    mMulSiluOp  = std::move(mulSiluOp);
    mLayerNormOp = std::move(layerNormOp);
}

bool VulkanFusedProj::onClone(Backend* bn, const Op* op, VulkanBasicExecution** dst) {
    if (!mValid || (int)mConvs.size() != mNumConvs) {
        return false;
    }
    auto param = op->main_as_FusedLinearParam();
    if (param == nullptr || param->convs() == nullptr || (int)param->convs()->size() != mNumConvs) {
        return false;
    }
    const bool gateUp = param->act_silu_mul();
    const bool hasLn = param->has_ln() && param->ln() != nullptr;
    if ((gateUp && mMulSiluOp == nullptr) || (hasLn && mLayerNormOp == nullptr)) {
        return false;
    }
    for (int i = 0; i < mNumConvs; ++i) {
        auto target = param->convs()->GetAs<Convolution2D>(i);
        auto source = FusedProjCommon::opOf(mConvOps[i])->main_as_Convolution2D();
        if (!FusedProjCommon::convCloneCompatible(target, source)) {
            return false;
        }
    }
    if (dst == nullptr) {
        for (int i = 0; i < mNumConvs; ++i) {
            if (!mConvs[i]->onClone(bn, FusedProjCommon::opOf(mConvOps[i]), nullptr)) {
                return false;
            }
        }
        return true;
    }
    if (bn == nullptr || bn->type() != MNN_FORWARD_VULKAN ||
        &static_cast<VulkanBackend*>(bn)->getDevice() != &static_cast<VulkanBackend*>(backend())->getDevice()) {
        return false;
    }
    std::unique_ptr<VulkanFusedProj> clone(
        new VulkanFusedProj(op, bn, mConvOps, gateUp ? mMulSiluOp : nullptr, hasLn ? mLayerNormOp : nullptr));
    clone->mConvs.resize(mNumConvs);
    for (int i = 0; i < mNumConvs; ++i) {
        VulkanBasicExecution* child = nullptr;
        if (!mConvs[i]->onClone(bn, FusedProjCommon::opOf(mConvOps[i]), &child) || child == nullptr) {
            return false;
        }
        clone->mConvs[i].reset(child);
    }
    *dst = clone.release();
    return true;
}

#endif

// Upload the folded weights once per session.
bool VulkanFusedProj::_createConvs(Backend* backend) {
    auto creator = VulkanBackend::getCreator(OpType_Convolution);
    if (creator == nullptr) {
        return false;
    }
    mConvs.resize(mNumConvs);
    for (int i = 0; i < mNumConvs; ++i) {
        auto conv = mParam->convs()->GetAs<Convolution2D>(i);
        // The conv creator inspects the tensors for dispatch selection; feed
        // shaped dummies (weights come from the op, not the tensors).
        std::shared_ptr<Tensor> dummyIn(Tensor::createDevice<float>({1, conv->common()->inputCount(), 1, 1}));
        std::shared_ptr<Tensor> dummyOut(Tensor::createDevice<float>({1, conv->common()->outputCount(), 1, 1}));
        TensorUtils::getDescribe(dummyIn.get())->dimensionFormat  = MNN_DATA_FORMAT_NC4HW4;
        TensorUtils::getDescribe(dummyOut.get())->dimensionFormat = MNN_DATA_FORMAT_NC4HW4;
        auto exe = creator->onCreate({dummyIn.get()}, {dummyOut.get()}, FusedProjCommon::opOf(mConvOps[i]), backend);
        if (exe == nullptr) {
            return false;
        }
        mConvs[i].reset(exe);
    }
    return true;
}

#ifndef MNN_VULKAN_IMAGE
// The MUL_SILU / binary RMSNorm children need the real tensors, so they are
// created lazily on the first onEncode.
bool VulkanFusedProj::_createRest(Backend* backend, const std::vector<Tensor*>& inputs,
                                  const std::vector<Tensor*>& outputs) {
    if (mIsGateUp && !mMulSilu) {
        auto creator = VulkanBackend::getCreator(OpType_BinaryOp);
        if (creator == nullptr) {
            return false;
        }
        // MUL_SILU: out = in0 * silu(in1), so in0 = up and in1 = gate.
        auto exe = creator->onCreate({mUp.get(), mGate.get()}, {outputs[0]}, FusedProjCommon::opOf(mMulSiluOp),
                                     backend);
        if (exe == nullptr) {
            return false;
        }
        mMulSilu.reset(exe);
    }
    if (mHasLn && !mLn) {
        auto creator = VulkanBackend::getCreator(OpType_LayerNorm);
        if (creator == nullptr) {
            return false;
        }
        // Binary RMSNorm: in [residual, hidden], out [residual_out, normalized].
        auto exe = creator->onCreate({inputs[0], inputs[1]}, {outputs[mNumProjOut], mNormalized.get()},
                                     FusedProjCommon::opOf(mLayerNormOp), backend);
        if (exe == nullptr) {
            return false;
        }
        mLn.reset(exe);
    }
    return true;
}

#endif

ErrorCode VulkanFusedProj::onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                    const VulkanCommandPool::Buffer* cmdBuffer) {
    if (!mValid) {
        return NOT_SUPPORT;
    }
    auto vkBn      = static_cast<VulkanBackend*>(backend());
    Tensor* hidden = mHasLn ? inputs[1] : inputs[0];
    // Workspace tensors are re-acquired every onEncode and released at the end
    // of the call: the descriptor sets capture (VkBuffer, offset) during the
    // children's onEncode, and the pool-owned VkBuffer stays alive past the
    // release; barriers below serialize the writes against the reads.
    if (mHasLn) {
        mNormalized = _makeLike(hidden, hidden->length(1));
        if (!vkBn->onAcquireBuffer(mNormalized.get(), Backend::DYNAMIC)) {
            return OUT_OF_MEMORY;
        }
    }
    if (mIsGateUp) {
        // QKV convs write straight to the group outputs; only the gate/up
        // flavour needs the two projection results staged for MUL_SILU.
        const int oc = outputs[0]->length(1);
        mGate        = _makeLike(hidden, oc);
        mUp          = _makeLike(hidden, oc);
        if (!vkBn->onAcquireBuffer(mGate.get(), Backend::DYNAMIC) ||
            !vkBn->onAcquireBuffer(mUp.get(), Backend::DYNAMIC)) {
            return OUT_OF_MEMORY;
        }
    }
#ifdef MNN_VULKAN_IMAGE
    // Image executions have no standalone binary RMSNorm or broadcast epilogue.
    auto dispatch = [&](int mode, Tensor* a, Tensor* b, Tensor* out, Tensor* normalized) -> ErrorCode {
        auto pipeline = vkBn->getPipeline("glsl_binaryImage_FUSED_PROJ_comp",
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER});
        if (!pipeline) {
            return NOT_SUPPORT;
        }
        const int index = mode == 0 ? 0 : 1;
        auto& set = mSets[index];
        set.reset(pipeline->createSet());
        const auto sampler = vkBn->getCommonSampler()->get();
        int binding = 0;
        for (auto t : {a, b, out, normalized}) {
            auto tensor = reinterpret_cast<VulkanTensor*>(t->deviceId());
            if (tensor->imageSize() != 1) {
                return NOT_SUPPORT;
            }
            auto image = tensor->image();
            if (binding < 2) {
                image->barrierRead(cmdBuffer->get());
                set->writeImage(image->view(), sampler, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, binding);
            } else {
                if (binding == 2 || t != out) {
                    image->barrierWrite(cmdBuffer->get());
                }
                set->writeImage(image->view(), sampler, VK_IMAGE_LAYOUT_GENERAL, binding);
            }
            ++binding;
        }
        auto ln = mHasLn ? mParam->ln() : nullptr;
        struct { int mode, channels; float epsilon; int affine; } params = {
            mode, out->channel(), ln ? ln->epsilon() : 0.0f, ln && ln->gamma() && ln->gamma()->size() > 0};
        auto& uniform = mParams[index];
        uniform = std::make_shared<VulkanBuffer>(vkBn->getMemoryPool(), false, sizeof(params), &params,
                                                  VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        if (!uniform->valid()) {
            return OUT_OF_MEMORY;
        }
        set->writeBuffer(mAffine->buffer(), 4, mAffine->size());
        set->writeBuffer(uniform->buffer(), 5, sizeof(params));
        pipeline->bind(cmdBuffer->get(), set->get());
        vkCmdDispatch(cmdBuffer->get(), mode == 0 ? 1 : UP_DIV(out->channel(), 256), out->batch(), 1);
        return NO_ERROR;
    };
#else
    if (!_createRest(vkBn, inputs, outputs)) {
        return NOT_SUPPORT;
    }
    auto barrier = [&](const Tensor* t) {
        auto buf = vkBn->getTensorBuffer(t);
        cmdBuffer->barrierSource(buf.first->buffer(), buf.second, vkBn->getTensorSize(t));
    };
#endif
    ErrorCode code = NO_ERROR;
    if (mHasLn) {
#ifdef MNN_VULKAN_IMAGE
        code = dispatch(0, inputs[0], inputs[1], outputs[mNumProjOut], mNormalized.get());
#else
        code = mLn->onEncode(inputs, {outputs[mNumProjOut], mNormalized.get()}, cmdBuffer);
        if (code == NO_ERROR) {
            barrier(mNormalized.get());
        }
#endif
        hidden = mNormalized.get();
    }
    const bool rowMul = mParam->row_mul();
    std::vector<Tensor*> convInput{hidden}, convOutput(1);
#ifdef MNN_VULKAN_IMAGE
    if (rowMul) {
        mUp = _makeLike(hidden, outputs[0]->channel());
        if (!vkBn->onAcquireBuffer(mUp.get(), Backend::DYNAMIC)) {
            return OUT_OF_MEMORY;
        }
    }
#endif
    for (int i = 0; i < mNumConvs && code == NO_ERROR; ++i) {
        convOutput[0] = mIsGateUp && i == 0 ? mGate.get() : (mUp ? mUp.get() : outputs[i]);
        code = mConvs[i]->onEncode(convInput, convOutput, cmdBuffer);
    }
#ifdef MNN_VULKAN_IMAGE
    if (code == NO_ERROR && (mIsGateUp || rowMul)) {
        code = dispatch(rowMul ? 1 : 2, mUp.get(), rowMul ? inputs[1] : mGate.get(), outputs[0], outputs[0]);
    }
#else
    if (code == NO_ERROR && mIsGateUp) {
        barrier(mGate.get());
        barrier(mUp.get());
        code = mMulSilu->onEncode({mUp.get(), mGate.get()}, {outputs[0]}, cmdBuffer);
    }
    if (code == NO_ERROR && rowMul) {
        const int rows = outputs[0]->batch();
        const int blocks = UP_DIV(outputs[0]->channel(), 4);
        // NC4HW4 stores [channel block, row, lane]. Broadcast lane zero of each row's scale in place.
        const int strides[4][4] = {{rows * 4, 4, 1, 0}, {0, 4, 0, 0}, {rows * 4, 4, 1, 0},
                                   {blocks, rows, 4, blocks * rows * 4}};
        const char* shader = vkBn->useFP16() ? "glsl_binary_blit_MUL_FP16_comp" : "glsl_binary_blit_MUL_comp";
        auto pipeline = vkBn->getPipeline(shader, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER});
        mScaleParams = std::make_shared<VulkanBuffer>(vkBn->getMemoryPool(), false, sizeof(strides), strides,
                                                      VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        if (!mScaleParams->valid()) {
            return OUT_OF_MEMORY;
        }
        mScaleSet.reset(pipeline->createSet());
        mScaleSet->writeBuffer(vkBn->getBuffer(outputs[0]), 0);
        mScaleSet->writeBuffer(vkBn->getBuffer(outputs[0]), 1);
        mScaleSet->writeBuffer(vkBn->getBuffer(inputs[1]), 2);
        mScaleSet->writeBuffer(mScaleParams->buffer(), 3, mScaleParams->size());
        barrier(outputs[0]);
        barrier(inputs[1]);
        pipeline->bind(cmdBuffer->get(), mScaleSet->get());
        vkCmdDispatch(cmdBuffer->get(), UP_DIV(blocks * rows * 4, 256), 1, 1);
    }
#endif
    if (mGate) {
        vkBn->onReleaseBuffer(mGate.get(), Backend::DYNAMIC);
    }
    if (mUp) {
        vkBn->onReleaseBuffer(mUp.get(), Backend::DYNAMIC);
    }
    if (mNormalized) {
        vkBn->onReleaseBuffer(mNormalized.get(), Backend::DYNAMIC);
    }
    return code;
}

class VulkanFusedProjCreator : public VulkanBackend::Creator {
public:
    virtual VulkanBasicExecution* onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                           const MNN::Op* op, Backend* backend) const override {
        if (!FusedProjCommon::validParams(op, inputs.size(), outputs.size())) {
            return nullptr;
        }
        auto exe = new VulkanFusedProj(op, backend);
        if (!exe->valid()) {
            delete exe;
            return nullptr;
        }
        return exe;
    }
};

static bool gResistor = []() {
    VulkanBackend::addCreator(OpType_FusedLinear, new VulkanFusedProjCreator);
    return true;
}();

} // namespace MNN

#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
