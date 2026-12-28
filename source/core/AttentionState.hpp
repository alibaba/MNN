//
//  AttentionState.hpp
//  MNN
//
//  Created by MNN on 2026/04/01.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef MNN_AttentionState_hpp
#define MNN_AttentionState_hpp

#include <algorithm>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>
#include <cstring>
#include <map>
#include "MNN_generated.h"
#include "core/StatePolicies.hpp"
#include "SessionState.hpp"

namespace MNN {

inline StepScope* activeSequenceStep(Backend* backend) {
    auto* sequence = SequenceStatePolicy::fromBackend(backend);
    return sequence ? sequence->executing() : nullptr;
}

REGISTER_OP_STATE(describeAttention, OpType_Attention, MNN_SUPPORT_TRANSFORMER_FUSE) {
    OpState desc;
    desc.activeStep = activeSequenceStep;
    const auto* param = op->main_as_AttentionParam();
    if (!param) {
        return desc;
    }
    desc.persistent = param->kv_cache();
    desc.owner = param->layer_index();
    desc.readerOf = param->kv_shared_layer_index();
    if (param->has_token_indices()) {
        // Indexed attention selects sink support by input count before shapes are known.
        desc.needsTensors = true;
        desc.validate = [](const Schedule::OpCacheInfo& info, OpState::Producers& producers) {
            if (info.inputs.size() < 5) {
                return false;
            }
            // Explicit indices need no indexer. A graph indexer must track the same history.
            auto it = producers.find(info.inputs[4]);
            if (it == producers.end() || it->second->type() != OpType_SparseAttentionIndexer) {
                return true;
            }
            return it->second->main_as_SparseAttentionIndexerParam()->kv_cache() ==
                   info.op->main_as_AttentionParam()->kv_cache();
        };
    }
    return desc;
}

REGISTER_OP_STATE(describeSparseAttentionIndexer, OpType_SparseAttentionIndexer, MNN_SUPPORT_TRANSFORMER_FUSE) {
    OpState desc;
    desc.activeStep = activeSequenceStep;
    if (const auto* param = op->main_as_SparseAttentionIndexerParam()) {
        desc.persistent = param->kv_cache();
        desc.validate = [](const Schedule::OpCacheInfo& info, OpState::Producers& producers) {
            return info.outputs.size() == 1 && producers.emplace(info.outputs.front(), info.op).second;
        };
    }
    return desc;
}

REGISTER_OP_STATE(describeLinearAttention, OpType_LinearAttention, MNN_SUPPORT_TRANSFORMER_FUSE) {
    OpState desc;
    desc.activeStep = activeSequenceStep;
    desc.persistent = true;
    return desc;
}

struct AttentionPrefixView {
    void* key = nullptr;
    size_t keyBytes = 0;
    void* value = nullptr;
    size_t valueBytes = 0;
};

// Only persistent backend tensors survive a history edit. Scratch buffers are rebuilt.
struct LinearCheckpoint {
    std::shared_ptr<Tensor> conv, recurrent;

    template <class T>
    static bool transfer(void* ptr, Backend* backend, LinearCheckpoint& saved, bool restore) {
        auto& cache = *static_cast<T*>(ptr);
        return (cache.mConvState || cache.mRecurrentState) &&
               copyTensor(backend, cache.mConvState.get(), saved.conv, restore) &&
               copyTensor(backend, cache.mRecurrentState.get(), saved.recurrent, restore);
    }

private:
    static bool copyTensor(Backend* backend, Tensor* live, std::shared_ptr<Tensor>& saved, bool restore) {
        if (!live) {
            return !saved;
        }
        if (!restore && (!saved || live->shape() != saved->shape() || live->getType() != saved->getType())) {
            saved.reset(Tensor::createDevice(live->shape(), live->getType(), live->getDimensionType()));
            if (!saved || !backend->onAcquireBuffer(saved.get(), Backend::STATIC)) {
                saved.reset();
                return false;
            }
        }
        if (!saved || live->shape() != saved->shape() || live->getType() != saved->getType()) {
            return false;
        }
        auto src = restore ? saved.get() : live;
        auto dst = restore ? live : saved.get();
        if (src->host<void>() && dst->host<void>()) {
            ::memcpy(dst->host<void>(), src->host<void>(), src->usize());
        } else {
            backend->onCopyBuffer(src, dst);
        }
        return true;
    }
};

// Attention-specific operations are immutable and shared by all entries of a cache implementation.
struct AttentionStateOps : StateEntry::Ops {
    static constexpr const char* opsType = "MNN.Attention";
    using View = bool (*)(void*, Backend*, AttentionPrefixView&);
    using Transfer = bool (*)(void*, Backend*, LinearCheckpoint&, bool);
    using Rewind = bool (*)(void*, int);
    AttentionStateOps(View view, Transfer transfer = nullptr, bool pending = false, Rewind rewind = nullptr)
        : Ops(opsType, pending), view(view), transfer(transfer), rewind(rewind) {}

    View view;
    Transfer transfer;
    bool supportsPendingBlock() const { return variant != 0; }
    Rewind rewind;

    static const AttentionStateOps& get(const StateEntry& entry) {
        static const AttentionStateOps empty(nullptr);
        auto* ops = entry.operations<AttentionStateOps>();
        return ops ? *ops : empty;
    }
};

template <class T>
std::shared_ptr<T> createKVStorage(Backend* backend) {
    return std::make_shared<T>(backend);
}

template <class T>
bool bindLinearState(StateEntry& entry, std::shared_ptr<T>& state) {
    static const AttentionStateOps ops(nullptr, LinearCheckpoint::transfer<T>);
    return entry.acquireStorage(state, &ops);
}

struct SparsePositionState {
    static constexpr const char* storageType = "MNN.Attention.SparsePosition";
    int length = 0;
};

template <class T>
class SparseCacheBinding {
public:
    void bind(const ModuleContext* context, bool enabled) {
        mEnabled = enabled;
        bindPosition(enabled ? context : nullptr);
        if (!enabled) {
            // Stateless attention still needs scratch buffers for the current input.
            mCache = std::make_shared<T>();
        }
    }

    void bindPosition(const ModuleContext* context) {
        mContext = context && context->get<SequenceStatePolicy>() ? context : nullptr;
    }

    bool bindAttentionState(StateEntry& entry) {
        if (!mEnabled) {
            // A sliding-window indexer without a policy needs only a shared position.
            return mContext || entry.acquireStorage(mPosition);
        }
        auto rewind = [](void* ptr, int length) {
            auto& current = static_cast<T*>(ptr)->length;
            if (length < 0 || current < length) {
                return false;
            }
            current = length;
            return true;
        };
        static const AttentionStateOps ops(nullptr, nullptr, false, rewind);
        return entry.acquireStorage(mCache, &ops);
    }

    T* operator->() const { return mCache.get(); }
    const ModuleContext* context() const { return mContext; }
    bool enabled() const { return mEnabled; }
    int length() const {
        if (mCache) {
            return mCache->length;
        }
        if (mContext) {
            const int length = mContext->get<MNN::SequenceStatePolicy>()->currentLength;
            return length >= 0 ? length : -1;
        }
        return mPosition ? mPosition->length : 0;
    }
    void stage(int length) {
        if (mPosition) {
            mPosition->length = length;
        }
        if (mEnabled && mCache) {
            auto* scope = mContext ? mContext->get<MNN::SequenceStatePolicy>()->executing() : nullptr;
            if (scope) {
                auto* cache = mCache.get();
                scope->stage([cache, length](bool success) {
                    cache->length = success ? length : 0;
                });
            } else {
                mCache->length = length;
            }
        }
    }

private:
    bool mEnabled = false;
    const ModuleContext* mContext = nullptr;
    std::shared_ptr<T> mCache;
    std::shared_ptr<SparsePositionState> mPosition;
};

} // namespace MNN

#endif
