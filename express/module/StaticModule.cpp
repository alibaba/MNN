//
//  StaticModule.cpp
//  MNN
//
//  Created by MNN on 2020/09/10.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "StaticModule.hpp"
#include <MNN/AutoTime.hpp>
#include <MNN/expr/ExecutorScope.hpp>
#include <MNN/expr/ExprCreator.hpp>
#include "Utils.hpp"
#include "core/WrapExecution.hpp"
#include "core/MNNMemoryUtils.h"
#include "RuntimeAttr.hpp"
#include "core/TensorUtils.hpp"
#include "MNN_generated.h"
#include "core/FileLoader.hpp"
#include "core/OpCommonUtils.hpp"
#ifdef MNN_EXPERT_STREAMING
#include "core/ModuleContext.hpp"
#include "core/ExpertOffload.hpp"
#endif

namespace MNN {
namespace Express {

using ExecutionCacheKey = std::tuple<std::string, int, int>;
using ExecutionCacheMap = std::map<ExecutionCacheKey, std::shared_ptr<Execution>>;

static ExecutionCacheKey makeExecutionCacheKey(const Op* op) {
    return std::make_tuple(op->name()->str(), static_cast<int>(op->type()), static_cast<int>(op->main_type()));
}

static bool supportPrearrangeClone(const Op* op) {
    return op->main_type() == OpParameter_Convolution2D || op->main_type() == OpParameter_LayerNorm ||
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
           op->main_type() == OpParameter_IndexedLinearParam ||
           op->main_type() == OpParameter_FusedLinearParam ||
#endif
           op->type() == OpType_Attention || op->type() == OpType_SparseAttentionIndexer ||
           op->type() == OpType_Scale || op->type() == OpType_RoPE ||
           op->type() == OpType_GatherV2;
}

static void collectStaticModuleExecutions(const StaticModule* module, ExecutionCacheMap& executeMap) {
    auto session = module->getSession();
    std::vector<Schedule::OpCacheInfo> opCaches = session->getPipelineInfo(0).ops;
    for (auto& opCache : opCaches) {
        const auto& exeCache = opCache.executionCache;
        for (const auto& exeItem : exeCache) {
            if (supportPrearrangeClone(exeItem.first) && exeItem.first->name()) {
                executeMap.insert(std::make_pair(makeExecutionCacheKey(exeItem.first), exeItem.second));
            }
        }
    }
}

static void collectBaseExecutions(const Module* base, ExecutionCacheMap& executeMap) {
    if (base == nullptr) {
        return;
    }
    if (base->type() == "StaticModule") {
        collectStaticModuleExecutions(static_cast<const StaticModule*>(base), executeMap);
        return;
    }
    for (const auto& child : base->getChildren()) {
        collectBaseExecutions(child.get(), executeMap);
    }
}

static bool cloneBaseExecution(std::shared_ptr<Execution>& exe, const ExecutionCacheMap& baseExecutions, const Op* op,
                               Backend* backend, Backend* backupBackend) {
    if (baseExecutions.empty() || !op->name()) {
        return false;
    }
    auto iter = baseExecutions.find(makeExecutionCacheKey(op));
    if (iter == baseExecutions.end() && op->type() == OpType_GatherV2) {
        for (auto candidate = baseExecutions.begin(); candidate != baseExecutions.end(); ++candidate) {
            if (std::get<0>(candidate->first) == op->name()->str() &&
                std::get<2>(candidate->first) == OpParameter_Convolution2D) {
                iter = candidate;
                break;
            }
        }
    }
    if (iter == baseExecutions.end()) {
        return false;
    }
    Execution* copyExecution = nullptr;
    auto baseExe = iter->second.get();
    auto srcBackend = baseExe->backend();
    // Clone onto the backend whose type matches the source, same rule as Session::clone. Otherwise an
    // execution the base put on the backup backend gets moved onto the primary one, which may lack the kernel.
    Backend* prefer = backend;
    Backend* fallback = backupBackend;
    if (nullptr != srcBackend && srcBackend->type() != backend->type() && srcBackend->type() == backupBackend->type()) {
        prefer = backupBackend;
        fallback = backend;
    }
    if (nullptr == srcBackend || srcBackend->type() == prefer->type()) {
        baseExe->onClone(prefer, op, &copyExecution);
    }
    if (copyExecution == nullptr && fallback != prefer &&
        (nullptr == srcBackend || srcBackend->type() == fallback->type())) {
        baseExe->onClone(fallback, op, &copyExecution);
    }
    std::unique_ptr<Execution> cloned(copyExecution);
    if (cloned == nullptr || !cloned->onClone(nullptr, op, nullptr)) {
        return false;
    }
    exe.reset(cloned.release());
    return true;
}

template <typename T>
static bool clearInlineVector(std::vector<T>& vec) {
    if (vec.empty()) {
        return false;
    }
    vec.clear();
    return true;
}

static bool clearConv2DInlineParams(Convolution2DT* conv) {
    if (conv == nullptr) {
        return false;
    }
    bool stripped = false;
    stripped |= clearInlineVector(conv->bias);
    stripped |= clearInlineVector(conv->weight);
    if (nullptr != conv->symmetricQuan) {
        stripped |= clearInlineVector(conv->symmetricQuan->bias);
        stripped |= clearInlineVector(conv->symmetricQuan->weight);
    }
    if (nullptr != conv->quanParameter) {
        stripped |= clearInlineVector(conv->quanParameter->alpha);
        stripped |= clearInlineVector(conv->quanParameter->buffer);
    }
    return stripped;
}

static std::vector<std::shared_ptr<BufferStorage>> preRearrangeWeights( // NOLINT
    Schedule::ScheduleInfo& scheduleInfo, Backend* firstbackend, Backend* backupBackend, const Module::Config& config) {
    ExecutionCacheMap base_executions;
    collectBaseExecutions(config.base, base_executions);
    FileLoader loader(scheduleInfo.externalWeightPath.c_str());
    auto& ops = scheduleInfo.pipelines.front().ops;
    std::vector<std::shared_ptr<BufferStorage>> splitOps(ops.size());
    for (int i = 0; i < ops.size(); ++i) {
        auto& info = ops[i];
        auto op = ops[i].op;
        std::unique_ptr<OpT> op_table(op->UnPack());
        std::shared_ptr<Execution> exe;
        Backend* backend = firstbackend;
        if (info.type == Schedule::CONSTANT) {
            backend = backupBackend;
        }
#ifdef MNN_EXPERT_STREAMING
        auto* experts = WeightStreamingPolicy::fromBackend(backend);
        auto* mapping = experts ? experts->resource->staticMapping() : nullptr;
        if (mapping) {
            mapping->begin(*backend);
        }
#endif
        if (op->type() == MNN::OpType_GatherV2) {
            cloneBaseExecution(exe, base_executions, op, backend, backupBackend);
        }
        switch (op->type()) {
            case MNN::OpType_DepthwiseConvInt8:
            case MNN::OpType_ConvInt8:
            case MNN::OpType_ConvolutionDepthwise:
            case MNN::OpType_Convolution: {
                cloneBaseExecution(exe, base_executions, op, backend, backupBackend);
                if (exe == nullptr) {
                    DataType type = DataType_DT_FLOAT;
                    auto conv2d = op->main_as_Convolution2D();
                    // Create Default Inputs and Outputs
                    auto tempInput = info.inputs[0];
                    auto tempOutput = info.outputs[0];
                    auto common = conv2d->common();
                    if (scheduleInfo.pipelines[0].backend.needComputeGeometry) {
                        // Set default shape to create execution
                        int ow = 2, oh = 2;
                        int iw = (common->kernelX() - 1) * common->dilateX() + common->strideX() * (ow - 1) + 1;
                        int ih = (common->kernelY() - 1) * common->dilateY() + common->strideY() * (oh - 1) + 1;
                        TensorUtils::getDescribe(tempInput)->dimensionFormat = MNN_DATA_FORMAT_NC4HW4;
                        tempInput->setLength(0, 1);
                        tempInput->setLength(1, conv2d->common()->inputCount());
                        tempInput->setLength(2, ih);
                        tempInput->setLength(3, iw);
                        TensorUtils::getDescribe(tempOutput)->dimensionFormat = MNN_DATA_FORMAT_NC4HW4;
                        tempOutput->setLength(0, 1);
                        tempOutput->setLength(1, conv2d->common()->outputCount());
                        tempOutput->setLength(2, oh);
                        tempOutput->setLength(3, ow);
                    }
                    std::shared_ptr<BufferStorage> tmpstorage;
                    exe.reset(OpCommonUtils::createExecutionWithExternal(backend, info.inputs, info.outputs, op,
                                                                         &loader, tmpstorage));
                    if (exe.get() == nullptr) {
                        exe.reset(OpCommonUtils::createExecutionWithExternal(backupBackend, info.inputs, info.outputs,
                                                                             op, &loader, tmpstorage));
                    }
                    if (nullptr == exe) {
                        break;
                    }
                    // The exe can't clone
                    if (!exe->onClone(nullptr, op, nullptr)) {
                        exe = nullptr;
                        break;
                    }
                }
                if (OpParameter_Convolution2D == op_table->main.type) {
                    if (clearConv2DInlineParams(op_table->main.AsConvolution2D())) {
                        info.strippedInlineParams = true;
                    }
                }
                break;
            }
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
            case MNN::OpType_IndexedLinear:
#endif
            case MNN::OpType_LayerNorm:
            case MNN::OpType_Scale:
            case MNN::OpType_RoPE: {
#ifdef MNN_EXPERT_STREAMING
                if (experts && op->type() == MNN::OpType_IndexedLinear) {
                    if (backend->type() == experts->resource->backendType) {
                        exe.reset(backend->onCreate(info.inputs, info.outputs, op));
                    }
                    if (!exe) {
                        experts->fail(NOT_SUPPORT, op->name() ? op->name()->str() : "", "create IndexedLinear");
                        break;
                    }
                } else
#endif
                {
                    cloneBaseExecution(exe, base_executions, op, backend, backupBackend);
                }
                if (!exe) {
                    std::shared_ptr<BufferStorage> tmpstorage;
                    exe.reset(OpCommonUtils::createExecutionWithExternal(backend, info.inputs, info.outputs, op,
                                                                         &loader, tmpstorage));
                    if (!exe) {
                        exe.reset(OpCommonUtils::createExecutionWithExternal(backupBackend, info.inputs, info.outputs,
                                                                             op, &loader, tmpstorage));
                    }
                    if (!exe) {
                        break;
                    }
                }
                // The exe can't clone
                if (!exe->onClone(nullptr, op, nullptr)) {
                    exe = nullptr;
                    break;
                }
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
                if (op_table->main.type == OpParameter_IndexedLinearParam) {
                    // All IndexedLinear clones share the already packed expert bank.
                    auto param = op_table->main.AsIndexedLinearParam();
                    for (auto& expert : param->linears) {
                        if (!expert)
                            continue;
                        if (clearConv2DInlineParams(expert.get())) {
                            info.strippedInlineParams = true;
                        }
                        if (expert->quanParameter) {
                            if (!expert->quanParameter->alphaFp16.empty()) {
                                expert->quanParameter->alphaFp16.clear();
                                info.strippedInlineParams = true;
                            }
                            if (!expert->quanParameter->index.empty()) {
                                expert->quanParameter->index.clear();
                                info.strippedInlineParams = true;
                            }
                        }
                    }
                }
#endif
                break;
            }
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
            case MNN::OpType_FusedLinear: {
                cloneBaseExecution(exe, base_executions, op, backend, backupBackend);
                if (exe == nullptr) {
                    std::shared_ptr<BufferStorage> tmpstorage;
                    exe.reset(OpCommonUtils::createExecutionWithExternal(backend, info.inputs, info.outputs, op,
                                                                         &loader, tmpstorage));
                    if (nullptr == exe) {
                        break;
                    }
                }
                // The exe can't clone
                if (!exe->onClone(nullptr, op, nullptr)) {
                    exe = nullptr;
                    break;
                }
                // The repacked op below becomes the runtime op and the cached
                // clone's param source. Its folded LN still references the
                // external file (gamma/beta empty), but the clone's LN child is
                // created lazily via plain backend->onCreate, which never
                // resolves external data. Inline gamma/beta now, same as
                // _RebuildExternalOp does for the first creation.
                if (OpParameter_FusedLinearParam == op_table->main.type) {
                    auto fused = op_table->main.AsFusedLinearParam();
                    bool cloneNeedsInlineNorm = true;
#ifdef MNN_EXPERT_STREAMING
                    // Only the static pool shares immutable LN resources across clones.
                    cloneNeedsInlineNorm = !mapping || exe->backend()->type() != experts->resource->backendType;
#endif
                    if (cloneNeedsInlineNorm && nullptr != fused->ln && fused->ln->external.size() >= 3 &&
                        fused->ln->gamma.empty()) {
                        const auto& ext = fused->ln->external;
                        if (ext[1] < 0 || ext[2] < 0 || ext[1] % sizeof(float) || ext[2] % sizeof(float) ||
                            loader.offset(ext[0]) != 0) {
                            exe.reset();
                            break;
                        }
                        fused->ln->gamma.resize(ext[1] / sizeof(float));
                        fused->ln->beta.resize(ext[2] / sizeof(float));
                        if ((ext[1] && !loader.read(reinterpret_cast<char*>(fused->ln->gamma.data()), ext[1])) ||
                            (ext[2] && !loader.read(reinterpret_cast<char*>(fused->ln->beta.data()), ext[2]))) {
                            exe.reset();
                            break;
                        }
                        fused->ln->external.clear();
                    }
                    // Slim the member conv weights from the repacked op, same as
                    // the standalone Convolution case above.
                    for (auto& conv : fused->convs) {
                        if (clearConv2DInlineParams(conv.get())) {
                            info.strippedInlineParams = true;
                        }
                    }
                }
                break;
            }
#endif
        }
        flatbuffers::FlatBufferBuilder opBuilder;
        opBuilder.Finish(Op::Pack(opBuilder, op_table.get()));
        std::shared_ptr<BufferStorage> buf(new BufferStorage);
        buf->storage = opBuilder.ReleaseRaw(buf->allocated_size, buf->offset);
        info.op = flatbuffers::GetRoot<Op>(buf->buffer());
        if (nullptr != exe) {
            // Clone Execution to reset op info
            Execution* dstExe = nullptr;
            exe->onClone(exe->backend(), info.op, &dstExe);
#ifdef MNN_EXPERT_STREAMING
            if (!dstExe && experts) {
                experts->fail(NOT_SUPPORT, op->name() ? op->name()->str() : "", "clone rearranged execution");
            }
#endif
            std::shared_ptr<Execution> dstExeP(dstExe);
            info.executionCache.insert(std::make_pair(info.op, dstExeP));
        }
#ifdef MNN_EXPERT_STREAMING
        if (mapping) {
            mapping->end(*backend, exe && exe->backend() == backend);
        }
        if (experts && experts->failure().code != NO_ERROR) {
            return {};
        }
#endif
        splitOps[i] = buf;
    }
    return splitOps;
}

static bool _reshapeTensor(Tensor* tensor, const Tensor* dims) {
    bool dirty = false;
    if (tensor->buffer().dimensions != dims->dimensions()) {
        dirty = true;
    } else {
        for (int i = 0; i < dims->dimensions(); ++i) {
            if (tensor->buffer().dim[i].extent != dims->length(i)) {
                dirty = true;
                break;
            }
        }
    }
    return dirty;
}
static bool _resizeTensor(Tensor* tensor, const Tensor* dims, Session* session, Schedule::TENSORCACHE* cacheTensor) {
    MNN_ASSERT(nullptr != tensor);
    bool dirty = _reshapeTensor(tensor, dims);

    if (!dirty) {
        return false;
    }

    tensor->buffer().dimensions = (int)dims->dimensions();
    for (int i = 0; i < dims->dimensions(); ++i) {
        tensor->buffer().dim[i].extent = dims->length(i);
        tensor->buffer().dim[i].stride = dims->stride(i);
    }
    if (nullptr != cacheTensor) {
        auto t = std::get<1>(*cacheTensor).get();
        if (nullptr != t) {
            t->buffer().dimensions = (int)dims->dimensions();
            for (int i = 0; i < dims->dimensions(); ++i) {
                t->buffer().dim[i].extent = dims->length(i);
                t->buffer().dim[i].stride = dims->stride(i);
            }
            std::get<2>(*cacheTensor) = true;
        }
    }
    return true;
}
void StaticModule::resetInputOutputs() {
    mPrevInputTensor.resize(mResource->mInputs.size());
    mInputTensors.resize(mResource->mInputs.size());
    auto& pipelineInfo = mSession->getPipelineInfo(0);
    for (int i = 0; i < mResource->mInputs.size(); ++i) {
        mInputTensors[i] = mSession->getTensor(mResource->mInputs[i]);
        auto des = TensorUtils::getDescribe(mInputTensors[i]);
        if (des->usage != Tensor::InsideDescribe::CONSTANT && des->usage != Tensor::InsideDescribe::TRAINABLE) {
            des->usage = Tensor::InsideDescribe::INPUT;
        }
        pipelineInfo.backend.inputTensorCopyCache.insert(
            std::make_pair(mInputTensors[i], std::make_tuple(nullptr, nullptr, true, true)));
        mPrevInputTensor[i].first = nullptr;
        mPrevInputTensor[i].second = MNN_FORWARD_CPU;
    }
    mOutputTensors.resize(mResource->mOutputFromTensor.size());
    mOutputHostTensors.clear();
    mPinnedOutputDescribes.clear();
    for (int i = 0; i < mResource->mOutputFromTensor.size(); ++i) {
        mOutputTensors[i] = mSession->getTensor(mResource->mOutputs[mResource->mOutputFromTensor[i]]);
        auto des = TensorUtils::getDescribe(mOutputTensors[i]);
        if (des->usage == Tensor::InsideDescribe::NORMAL) {
            des->usage = Tensor::InsideDescribe::OUTPUT;
        }
    }
    // Mask Geometry Compute Mid Tensor release able indexes
    for (auto& info : pipelineInfo.ops) {
        info.releaseAbleInputs.clear();
        if (info.type != Schedule::Type::CONSTANT) {
            continue;
        }
        for (auto t : info.inputs) {
            auto des = TensorUtils::getDescribe(t);
            if (des->usage == Tensor::InsideDescribe::CONSTANT && des->isMutable) {
                des->useCount = 0;
            }
        }
    }
    for (auto& info : pipelineInfo.ops) {
        for (auto t : info.inputs) {
            auto des = TensorUtils::getDescribe(t);
            if (des->usage == Tensor::InsideDescribe::CONSTANT && des->isMutable) {
                des->useCount++;
            }
        }
    }
    for (int i = 0; i < mResource->mOutputFromTensor.size(); ++i) {
        mOutputTensors[i] = mSession->getTensor(mResource->mOutputs[mResource->mOutputFromTensor[i]]);
        auto des = TensorUtils::getDescribe(mOutputTensors[i]);
        if (des->usage == Tensor::InsideDescribe::CONSTANT && des->isMutable) {
            des->useCount++;
        }
    }
    for (auto& info : pipelineInfo.ops) {
        if (info.type != Schedule::Type::CONSTANT) {
            continue;
        }
        for (int v = 0; v < info.inputs.size(); ++v) {
            auto des = TensorUtils::getDescribe(info.inputs[v]);
            if (des->usage == Tensor::InsideDescribe::CONSTANT && des->isMutable) {
                des->useCount--;
                if (des->useCount == 0) {
                    info.releaseAbleInputs.emplace_back(v);
                }
            }
        }
    }
}

StaticModule::StaticModule(std::vector<int> inputs, std::vector<int> outputs,
                           std::vector<std::shared_ptr<BufferStorage>>&& buffer, Schedule::ScheduleInfo&& scheduleInfo,
                           std::shared_ptr<Schedule::SharedConstResource> sharedConst, Session::ModeGroup&& mode,
                           std::shared_ptr<Executor::RuntimeManager> rtm, const Module::Config& config,
                           std::shared_ptr<const ModuleContext> context) {
    setType("StaticModule");
    mResource.reset(new Resource);
    mRuntimeManager = rtm;
    MNN_ASSERT(nullptr != rtm);
    auto rt = rtm->getInside()->mRuntime;
    mResource->mSharedConst = sharedConst;
    mResource->mModes = std::move(mode);
    mResource->mBnInfo.user = &mResource->mBnConfig;
    mResource->mModes.inputMode =
        config.shapeMutable ? Interpreter::Session_Input_User : Interpreter::Session_Input_Inside;
    mResource->mModes.outputMode = Interpreter::Session_Output_User;
    std::shared_ptr<BufferStorage> net_storage;
    std::map<const Op*, std::pair<std::shared_ptr<Execution>, DataType>> exeCache;
    MNN_ASSERT(1 == scheduleInfo.pipelines.size());
    auto& bnCache = scheduleInfo.pipelines[0].backend;
    // Create Backend for prearrange
    Session::createPipelineBackend(bnCache, rt, context);
    if (nullptr == bnCache.primary || nullptr == bnCache.backup) {
        MNN_ERROR("[MNN:Express] Create Backend Error\n");
        return;
    }
    bnCache.primary->pNPUModelDirPath = rtm->getInside()->mContent->mNpuDir;
    bnCache.backup->pNPUModelDirPath = rtm->getInside()->mContent->mNpuDir;
#ifdef MNN_EXPERT_STREAMING
    auto* experts = context ? context->get<WeightStreamingPolicy>() : nullptr;
    if (experts) {
        if (!config.rearrange) {
            experts->fail(NOT_SUPPORT, "", "rearrange disabled");
            return;
        }
        auto& backend = *bnCache.primary;
        if (!experts->resource) {
            experts->resource.reset(backend.onCreateWeightStreamingResource());
        }
        if (!experts->resource || experts->resource->backendType != backend.type() ||
            experts->mapStaticWeights != (experts->resource->staticMapping() != nullptr)) {
            experts->fail(NOT_SUPPORT, "", "expert backend");
            return;
        }
        std::vector<const Op*> banks;
        for (const auto& info : scheduleInfo.pipelines.front().ops) {
            if (info.op->type() == OpType_IndexedLinear) {
                banks.push_back(info.op);
            }
        }
        if (!banks.empty()) {
            if (rtm->getInside()->mContent->modes.backendMode == Interpreter::Session_Backend_Auto) {
                experts->fail(NOT_SUPPORT, "", "autotune");
                return;
            }
            auto code = experts->resource->prepare(backend, banks, scheduleInfo.externalWeightPath);
            if (code != NO_ERROR) {
                experts->fail(code, "", "prepare expert weights");
                return;
            }
        }
    }
#endif
    if (config.rearrange) {
        mResource->mBuffer =
            preRearrangeWeights(scheduleInfo, bnCache.primary.get(), bnCache.backup.get(), config);
#ifdef MNN_EXPERT_STREAMING
        if (experts && experts->failure().code != NO_ERROR) {
            return;
        }
#endif
    } else {
        mResource->mBuffer = std::move(buffer);
    }
    mResource->mOutputNumbers = (int)outputs.size();
    /** Compute:
     std::vector<int, int> mOutputFromTensor;
     std::vector<int, int> mOutputFromInput;
     */
    for (int i = 0; i < outputs.size(); ++i) {
        auto& t = outputs[i];
        bool fromInput = false;
        for (int j = 0; j < inputs.size(); ++j) {
            if (inputs[j] == t) {
                fromInput = true;
                mResource->mOutputFromInput.emplace_back(std::make_pair(i, j));
                break;
            }
        }
        if (fromInput) {
            continue;
        }
        mResource->mOutputFromTensor.emplace_back(i);
    }
    if (mResource->mOutputFromTensor.empty()) {
        return;
    }
    mResource->mUseContentInputs = scheduleInfo.needInputContentForShape;
    if (mResource->mUseContentInputs) {
        mResource->mModes.inputMode = Interpreter::Session_Input_User;
    }
    mResource->mInputs = std::move(inputs);
    mResource->mInputNeedCPU.resize(mResource->mInputs.size());
    for (int i = 0; i < mResource->mInputs.size(); ++i) {
        mResource->mInputNeedCPU[i] = false;
    }
    if (mResource->mUseContentInputs) {
        for (int i = 0; i < mResource->mInputs.size(); ++i) {
            auto subT = scheduleInfo.allTensors[mResource->mInputs[i]].get();
            if (TensorUtils::getDescribe(subT)->usage == Tensor::InsideDescribe::CONSTANT) {
                mResource->mInputNeedCPU[i] = true;
            }
        }
    }
    mResource->mOutputs = std::move(outputs);

    bool canResize = scheduleInfo.validForResize && mResource->mModes.inputMode == Interpreter::Session_Input_Inside;
    mSession.reset(new Session(std::move(scheduleInfo), mResource->mModes, std::move(rt)));
    if (!mSession->valid()) {
        return;
    }
    resetInputOutputs();
    if (canResize && (!config.rearrange)) {
        mSession->resize();
    }
}
StaticModule::~StaticModule() {
    mSession = nullptr;
}
void StaticModule::onClearCache() {
    if (nullptr != mSession) {
        for (int i = 0; i < mPrevInputTensor.size(); ++i) {
            mPrevInputTensor[i].first = nullptr;
        }
        for (auto& iter : mSession->getPipelineInfo(0).backend.inputTensorCopyCache) {
            std::get<3>(iter.second) = true;
        }
    }
}
void StaticModule::_releasePinnedDescribes() {
    // Group 1 was fixed by Session_Resize_Fix and isn't set up again, so it still needs the old regions.
    for (auto& info : mSession->getPipelineInfo(0).ops) {
        for (auto& cmd : info.executeBuffer.command) {
            for (int i = 0; i < mPinnedOutputDescribes.size(); ++i) {
                if (0 == cmd->group && !cmd->outputs.empty() && cmd->outputs[0] == mOutputTensors[i]) {
                    mPinnedOutputDescribes[i] = nullptr;
                }
            }
        }
    }
}
ErrorCode StaticModule::_resize(const std::vector<Express::VARP>& inputs) {
    if (nullptr == mSession) {
        MNN_ERROR("StaticModule::_resize: session is null\n");
        return INVALID_VALUE;
    }
    if (inputs.size() > mInputTensors.size()) {
        MNN_ERROR("StaticModule::_resize: input size (%zu) exceeds expected (%zu)\n", inputs.size(), mInputTensors.size());
        return INVALID_VALUE;
    }
    ErrorCode code = NO_ERROR;
    auto& pipelineInfo = mSession->getPipelineInfo(0);
    auto rtmInside = mRuntimeManager->getInside();
    int curStatus = 0;
    if (mResource->mModes.inputMode == Interpreter::Session_Input_User) {
        pipelineInfo.backend.inputBackendChange = false;
        bool needResize = false;
        if (mResource->mUseContentInputs) {
            // Shape inference reads some inputs' CONTENT (e.g. the LLM logits-index
            // scalar feeding a StridedSlice begin), which historically forced a
            // full re-resize EVERY forward. Cache those inputs' bytes (tiny
            // control tensors) and only force resize when one changed.
            // MNN_LLM_CONTENT_RESIZE_ALWAYS=1 restores the legacy behavior.
            static const bool sAlwaysResize = [] {
                const char* e = getenv("MNN_LLM_CONTENT_RESIZE_ALWAYS");
                return e != nullptr && e[0] == '1';
            }();
            if (sAlwaysResize) {
                needResize = true;
            } else {
                constexpr size_t kMaxContentCacheBytes = 4096;
                if (mContentCache.size() != inputs.size()) {
                    mContentCache.clear();
                    mContentCache.resize(inputs.size());
                    needResize = true;
                }
                for (int i = 0; i < inputs.size(); ++i) {
                    if (nullptr == mInputTensors[i]) {
                        continue;
                    }
                    auto inputTensor = Utils::getTensor(inputs[i]);
                    if (nullptr == inputTensor) {
                        MNN_ERROR("StaticModule::_resize: null input tensor at index %d\n", i);
                        return INVALID_VALUE;
                    }
                    if (inputTensor->getType().code == halide_type_float && !mResource->mInputNeedCPU[i]) {
                        // Only float inputs consumed by shape inference need content comparison.
                        continue;
                    }
                    // Backend storage may use a different precision or reside on a device.
                    // Only cache plain host tensors; the input-copy path below handles conversion.
                    if (nullptr != TensorUtils::getDescribeOrigin(inputTensor)->getBackend() ||
                        0 != inputTensor->buffer().device) {
                        mContentCache[i].clear();
                        needResize = true;
                        continue;
                    }
                    auto size = inputTensor->usize();
                    const void* host = inputTensor->host<void>();
                    if (nullptr == host || size == 0 || size > kMaxContentCacheBytes) {
                        needResize = true;
                        continue;
                    }
                    auto& cache = mContentCache[i];
                    if (cache.size() != size || 0 != ::memcmp(cache.data(), host, size)) {
                        cache.resize(size);
                        ::memcpy(cache.data(), host, size);
                        needResize = true;
                    }
                }
            }
        }
        for (int i = 0; i < inputs.size(); ++i) {
            if (nullptr == mInputTensors[i]) {
                continue;
            }
            auto inputTensor = Utils::getTensor(inputs[i]);
            if (nullptr == inputTensor) {
                MNN_ERROR("StaticModule::_resize: null input tensor at index %d\n", i);
                return INVALID_VALUE;
            }
            Schedule::TENSORCACHE* cacheTensor = nullptr;
            // Loop submodules may receive updated contents at the same Tensor address.
            // Refresh backend copies on each forward, even when the address is unchanged.
            auto copyCache = pipelineInfo.backend.inputTensorCopyCache.find(mInputTensors[i]);
            if (copyCache != pipelineInfo.backend.inputTensorCopyCache.end()) {
                std::get<3>(copyCache->second) = true;
            }
            if (mPrevInputTensor[i].first != inputTensor) {
                auto newBackend = TensorUtils::getDescribeOrigin(inputTensor)->getBackend();
                auto newType = MNN_FORWARD_CPU;
                if (nullptr != newBackend) {
                    newType = newBackend->type();
                }
                if (mPrevInputTensor[i].second != newType) {
                    pipelineInfo.backend.inputBackendChange = true;
                }
                auto cacheIter = pipelineInfo.backend.inputTensorCopyCache.find(mInputTensors[i]);
                cacheTensor = &cacheIter->second;
                MNN_ASSERT(cacheIter != pipelineInfo.backend.inputTensorCopyCache.end());
                std::get<3>(cacheIter->second) = true;
                mPrevInputTensor[i] = std::make_pair(inputTensor, newType);
                if (std::get<0>(*cacheTensor) != nullptr && std::get<1>(*cacheTensor) == nullptr) {
                    // Borrowed device tensors belong to the previous input and must not be refreshed.
                    *cacheTensor = std::make_tuple(nullptr, nullptr, true, true);
                } else if (std::get<1>(*cacheTensor) != nullptr) {
                    if (!WrapExecution::needWrap(
                            inputTensor, TensorUtils::getDescribeOrigin(std::get<0>(*cacheTensor))->getBackend())) {
                        // No need copy now, reset it
                        cacheIter->second = std::make_tuple(nullptr, nullptr, true, true);
                    }
                }
            }
            auto srcDes = TensorUtils::getDescribe(inputTensor);
            auto des = TensorUtils::getDescribe(mInputTensors[i]);
            if (des->dimensionFormat != srcDes->dimensionFormat) {
                // Shape alone does not describe a copy tensor: its layout belongs to the previous input.
                // Rebuild the cache before updating the format, even when the extents have not changed.
                auto cacheIter = pipelineInfo.backend.inputTensorCopyCache.find(mInputTensors[i]);
                MNN_ASSERT(cacheIter != pipelineInfo.backend.inputTensorCopyCache.end());
                cacheTensor = &cacheIter->second;
                *cacheTensor = std::make_tuple(nullptr, nullptr, true, true);
                pipelineInfo.backend.inputBackendChange = true;
                needResize = true;
            }
            bool needCopy = false;
            if (nullptr != srcDes->quantAttr.get()) {
                if (nullptr == des->quantAttr.get()) {
                    needCopy = true;
                }
            }
            if (mResource->mInputNeedCPU[i]) {
                if (0 != inputTensor->buffer().device) {
                    needCopy = true;
                }
            }
            if (srcDes->tensorArrayAttr.get() != nullptr) {
                // For tensorArray, don't need content
                needCopy = false;
                mSession->setNeedResize();
            }
            bool needMalloc;
            if (needCopy) {
                auto srcPtr = (uint8_t*)inputs[i]->readMap<uint8_t>();
                needMalloc = mInputTensors[i]->buffer().host != srcPtr;
                mInputTensors[i]->buffer().host = srcPtr;
                mInputTensors[i]->buffer().device = 0;
                TensorUtils::getDescribeOrigin(mInputTensors[i])->setBackend(pipelineInfo.backend.backup.get());
                TensorUtils::getDescribeOrigin(mInputTensors[i])->cpuDynamicNode = nullptr;
                if (nullptr == srcDes->quantAttr.get()) {
                    // For device need copy, cache device tensor
                    auto cacheIter = pipelineInfo.backend.inputTensorCopyCache.find(mInputTensors[i]);
                    MNN_ASSERT(cacheIter != pipelineInfo.backend.inputTensorCopyCache.end());
                    std::get<0>(cacheIter->second) = inputTensor;
                    std::get<1>(cacheIter->second) = nullptr;
                    std::get<2>(cacheIter->second) = false;
                    std::get<3>(cacheIter->second) = false;
                }
            } else {
                needMalloc = TensorUtils::refTensorContent(mInputTensors[i], inputTensor);
            }
            des->applyQuant = srcDes->applyQuant;
            des->dimensionFormat = srcDes->dimensionFormat;
            des->tensorArrayAttr = srcDes->tensorArrayAttr;
            mInputTensors[i]->buffer().type = inputTensor->buffer().type;
            if (_resizeTensor(mInputTensors[i], inputTensor, mSession.get(), cacheTensor)) {
                needResize = true;
            }
            if (needMalloc) {
                mSession->setNeedMalloc();
            }
        }
        if (needResize) {
            mSession->setNeedResize();
        }
        if (!needResize) {
            // Check if output is used by other vars. If used, must realloc output to avoid the content dirty for output
            // vars If resized, the output's memory will be all released in Session::resize, don't need clear here
            for (int i = 0; i < mOutputTensors.size(); ++i) {
                auto output = mOutputTensors[i];
                auto desOrigin = TensorUtils::getDescribeOrigin(output);
                if ((!desOrigin->mContent->isMutable) || nullptr == desOrigin->mem.get()) {
                    continue;
                }
                auto bn = desOrigin->getBackend();
                if (nullptr == bn) {
                    continue;
                }
                if (desOrigin->mContent.use_count() > 1 &&
                    desOrigin->mContent->usage != Tensor::InsideDescribe::CONSTANT) {
                    // Outputs with their own memory need their own describe, because caches use it as the key.
                    std::shared_ptr<Tensor::InsideDescribe::NativeInsideDescribe> content(
                        new Tensor::InsideDescribe::NativeInsideDescribe);
                    // Leave out useCount and storageRoot, they belong to the pipelines that use the tensor.
                    static_cast<Tensor::InsideDescribe::NativeDescribeContent&>(*content) = *desOrigin->mContent;
                    // Raster executions keep pointers to the regions they were set up with, so keep those alive.
                    if (!content->regions.empty()) {
                        mPinnedOutputDescribes.resize(mOutputTensors.size());
                        auto& pinned = mPinnedOutputDescribes[i];
                        if (nullptr == pinned) {
                            pinned = desOrigin->mContent;
                        }
                    }
                    desOrigin->mContent = content;
                    output->buffer().dim = content->dims;
                    desOrigin->mem = nullptr;
                    auto res = bn->onAcquireBuffer(output, Backend::STATIC);
                    if (!res) {
                        return OUT_OF_MEMORY;
                    }
                    mSession->setNeedMalloc();
                }
            }
        }
        mSession->getInfo(Interpreter::RESIZE_STATUS, &curStatus);
        code = mSession->resize();
        if (NO_ERROR == code && (curStatus > 1 || (curStatus > 0 && pipelineInfo.backend.inputBackendChange))) {
            _releasePinnedDescribes();
        }
    } else {
        // Resize
        for (int i = 0; i < inputs.size(); ++i) {
            if (nullptr == mInputTensors[i]) {
                continue;
            }
            auto inputTensor = Utils::getTensor(inputs[i]);
            if (nullptr == inputTensor) {
                MNN_ERROR("StaticModule::_resize: null input tensor at index %d\n", i);
                return INVALID_VALUE;
            }
            auto srcDes = TensorUtils::getDescribe(inputTensor);
            auto des = TensorUtils::getDescribe(mInputTensors[i]);
            des->dimensionFormat = srcDes->dimensionFormat;
            mInputTensors[i]->buffer().type = inputTensor->buffer().type;
            if (_resizeTensor(mInputTensors[i], inputTensor, mSession.get(), nullptr)) {
                mSession->setNeedResize();
            }
        }
        mSession->getInfo(Interpreter::RESIZE_STATUS, &curStatus);
        code = mSession->resize();
        if (code != NO_ERROR) {
            MNN_ERROR("StaticModule resize failed before input copy: %d\n", code);
            return code;
        }
        // Copy
        for (int i = 0; i < inputs.size(); ++i) {
            if (nullptr == mInputTensors[i]) {
                continue;
            }
            auto inputTensor = Utils::getTensor(inputs[i]);
            if (nullptr == inputTensor) {
                MNN_ERROR("StaticModule::_resize: null input tensor at index %d\n", i);
                return INVALID_VALUE;
            }
            mInputTensors[i]->copyFromHostTensor(inputTensor);
        }
    }
    rtmInside->mResizeStatus = ALIMAX(rtmInside->mResizeStatus, curStatus);
    return code;
}

ErrorCode StaticModule::_execute() {
    ErrorCode code;
    if (mResource->mModes.callBackMode == Interpreter::Session_Debug) {
        auto globalExecutor = ExecutorScope::Current();
        auto debug = globalExecutor->getDebugTools();
        if (debug->after != nullptr && debug->before != nullptr) {
            code = mSession->runWithCallBack(debug->before, debug->after);
        } else {
            code = mSession->run();
        }
    } else {
        code = mSession->run();
    }
    return code;
}

std::vector<Express::VARP> StaticModule::onForward(const std::vector<Express::VARP>& inputs) {
    AUTOTIME;
    std::vector<Express::VARP> outputs;
    bool runResize = (!mShapeInferSeperate) || inputs.size() > 0;
    bool runCompute = (!mShapeInferSeperate) || inputs.size() == 0;
    if (runResize) {
        mOutputVars.clear();
        outputs.resize(mResource->mOutputNumbers);
        for (auto& iter : mResource->mOutputFromInput) {
            if (iter.second < 0 || iter.second >= (int)inputs.size()) {
                return {};
            }
            outputs[iter.first] = inputs[iter.second];
        }
    }
    if (mResource->mOutputFromTensor.empty()) {
        return outputs;
    }
    if (nullptr == mSession) {
        return {};
    }
    Variable::compute(inputs);
#ifdef MNN_DUMP_MEMORY
    auto rt = Executor::getRuntime();
    auto mem = rt.second->onGetMemoryInMB();
    for (auto iter : rt.first) {
        if (iter.second.get() != rt.second.get()) {
            mem += iter.second->onGetMemoryInMB();
        }
    }
    FUNC_PRINT_ALL(mem, f);
#endif

    ErrorCode code = NO_ERROR;
    if (runResize) {
        code = _resize(inputs);
    }
    if (NO_ERROR == code && runCompute) {
        code = _execute();
    }
    if (NO_ERROR != code) {
        FUNC_PRINT(code);
        return {};
    }
    if (!runResize) {
        for (auto& var : mOutputVars) {
            // Check if needed recopy
            auto inside = var->expr().first->inside();
            if (nullptr != inside->mHostTensor) {
                if (nullptr != inside->mHostTensor->buffer().host && !inside->mHostTensorDirty) {
                    inside->mOutputTensors[0]->copyToHostTensor(inside->mHostTensor.get());
                } else {
                    inside->mHostTensorDirty = true;
                }
            }
        }
        return {};
    }
    auto& pipelineInfo = mSession->getPipelineInfo(0);
    if (mOutputHostTensors.size() != mOutputTensors.size()) {
        mOutputHostTensors.resize(mOutputTensors.size());
    }
    constexpr size_t kMaxHostReadbackCacheBytes = 16 * 1024 * 1024;
    for (int i = 0; i < mOutputTensors.size(); ++i) {
        auto tensor = Tensor::clone(mOutputTensors[i]);
        outputs[mResource->mOutputFromTensor[i]] = Express::Variable::create(Express::Expr::create(tensor, true));
        auto inside = outputs[mResource->mOutputFromTensor[i]]->expr().first->inside();
        auto des = TensorUtils::getDescribe(tensor);
        const size_t outputBytes = tensor->usize();
        if ((WrapExecution::needWrap(tensor, nullptr) || (des->quantAttr != nullptr && des->applyQuant)) &&
            outputBytes > 0 && outputBytes <= kMaxHostReadbackCacheBytes) {
            if (nullptr == mOutputHostTensors[i] || mOutputHostTensors[i].use_count() > 1) {
                mOutputHostTensors[i] = std::make_shared<Tensor>();
            }
            inside->mHostTensor = mOutputHostTensors[i];
            inside->mHostTensorDirty = true;
        } else if (nullptr != mOutputHostTensors[i] && mOutputHostTensors[i].use_count() == 1) {
            mOutputHostTensors[i].reset();
        }
        auto& runtime = mSession->getRuntime();
        auto backend = TensorUtils::getDescribeOrigin(tensor)->getBackend();
        if (backend == pipelineInfo.backend.primary.get()) {
            auto iter = runtime.first.find(pipelineInfo.backend.info.type);
            if (iter != runtime.first.end()) {
                inside->mHoldRuntime = iter->second;
            }
            inside->mHoldBackend = pipelineInfo.backend.primary;
        } else if (backend == pipelineInfo.backend.backup.get()) {
            inside->mHoldRuntime = runtime.second;
            inside->mHoldBackend = pipelineInfo.backend.backup;
        } else if (backend == mResource->mSharedConst->defaultBackend.get()) {
            inside->mHoldRuntime = mResource->mSharedConst->defaultRuntime ? mResource->mSharedConst->defaultRuntime : runtime.second;
            inside->mHoldBackend = mResource->mSharedConst->defaultBackend;
        } else if (backend == mResource->mSharedConst->constReplaceBackend.get()) {
            if (mResource->mSharedConst->constReplaceRuntime) {
                inside->mHoldRuntime = mResource->mSharedConst->constReplaceRuntime;
            } else {
                auto iter = runtime.first.find(mResource->mSharedConst->constReplaceBackend->type());
                if (iter != runtime.first.end()) {
                    inside->mHoldRuntime = iter->second;
                }
            }
            inside->mHoldBackend = mResource->mSharedConst->constReplaceBackend;
        }
    }
    if (mShapeInferSeperate && runResize) {
        mOutputVars = outputs;
    }
#ifdef MNN_INTERNAL_ENABLED
    auto glo = ExecutorScope::Current();
    float flops = 0.0f;
    mSession->getInfo(Interpreter::FLOPS, &flops);
    glo->getDebugTools()->flops += flops;
#endif

    return outputs;
}

Module* StaticModule::clone(CloneContext* ctx) const {
    StaticModule* module(new StaticModule);
    module->mResource = mResource;
    module->mRuntimeManager = ctx->pRuntimeManager;
    if (mResource->mOutputFromTensor.empty()) {
        return this->cloneBaseTo(ctx, module);
    }
    auto rt = ctx->pRuntimeManager->getInside()->mRuntime;
    module->mSession.reset(mSession->clone(std::move(rt), *mResource->mSharedConst));
    if (!module->mSession->valid()) {
        delete module;
        return nullptr;
    }
    module->resetInputOutputs();
    return this->cloneBaseTo(ctx, module);
}
int StaticModule::onOptimize(Interpreter::SessionMode stage) {
    int res = 0;
    switch (stage) {
        case MNN::Interpreter::Session_Resize_Check:
            mSession->openResizeCheck();
            break;
        case MNN::Interpreter::Session_Resize_Fix:
            if (NO_ERROR == mSession->fixResizeCache()) {
                // This sets up every execution again.
                mPinnedOutputDescribes.clear();
            }
            break;
        case MNN::Interpreter::Module_Forward_Separate:
            if (mResource->mUseContentInputs || mResource->mModes.inputMode != Interpreter::Session_Input_User ||
                mResource->mOutputFromTensor.empty()) {
                res = NOT_SUPPORT;
                break;
            }
            mShapeInferSeperate = true;
            break;
        case MNN::Interpreter::Module_Forward_Combine:
            mOutputVars.clear();
            mShapeInferSeperate = false;
            break;
        default:
            break;
    }
    return res;
}

} // namespace Express
} // namespace MNN
