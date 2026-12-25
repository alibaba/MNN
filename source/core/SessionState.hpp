//
//  SessionState.hpp
//  MNN
//
//  Created by MNN on 2026/12/17.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef MNN_SessionState_hpp
#define MNN_SessionState_hpp

#include "core/Execution.hpp"
#include "core/Schedule.hpp"
#include "core/ModuleContext.hpp"
#include <cstring>
#include <map>
#include <vector>

namespace MNN {
// An execution retains just its storage and the backend that allocated it.
class StateEntry {
public:
    explicit StateEntry(std::shared_ptr<Backend> backend, std::shared_ptr<Runtime> runtime = nullptr)
        : mStorages{std::make_shared<Storage>(std::move(backend), std::move(runtime))} {}

    // Compare explicit names across DSOs for both operations and storage layouts.
    struct Ops {
        explicit Ops(const char* type, uint32_t variant = 0) : type(type), variant(variant) {}
        const char* const type;
        const uint32_t variant;
    };

    template <class T>
    const T* operations() const {
        return mOps && std::strcmp(mOps->type, T::opsType) == 0 ? static_cast<const T*>(mOps) : nullptr;
    }
    size_t storageCount() const { return mStorages.size(); }
    void* data(size_t storageIndex = 0) const {
        return storageIndex < mStorages.size() ? mStorages[storageIndex]->value.get() : nullptr;
    }
    Backend* backend() const { return mStorages.front()->backend.get(); }

    // The operations table has static lifetime. The backend owns the storage layout.
    template <class T>
    bool acquireStorage(std::shared_ptr<T>& state, const Ops* ops = nullptr, size_t storageIndex = 0) {
        return acquireStorage(state, +[](Backend*) { return std::make_shared<T>(); }, ops, storageIndex);
    }

    template <class T>
    bool acquireStorage(std::shared_ptr<T>& state, std::shared_ptr<T> (*create)(Backend*), const Ops* ops = nullptr,
                        size_t storageIndex = 0) {
        const char* type = T::storageType;
        // Bind instance zero first. All instances share the same storage type, operations and backend.
        if (storageIndex > mStorages.size() || (!mType && storageIndex != 0)) {
            return false;
        }
        if (mType && (std::strcmp(mType, type) != 0 || (mOps != nullptr) != (ops != nullptr) ||
                      (ops && (std::strcmp(mOps->type, ops->type) != 0 || mOps->variant != ops->variant)))) {
            return false;
        }
        if (!mType || storageIndex == mStorages.size()) {
            // The caller may still hold a different instance. Never adopt it for a new instance.
            auto value = create(backend());
            if (!value) {
                return false;
            }
            if (storageIndex == 0) {
                mType = type;
                mOps = ops;
            } else {
                const auto& first = mStorages.front();
                mStorages.emplace_back(std::make_shared<Storage>(first->backend, first->runtime));
            }
            mStorages[storageIndex]->value = std::move(value);
        }
        // Alias only this allocation. A clone must not pin the entire table or affect backend replacement.
        const auto& storage = mStorages[storageIndex];
        state = std::shared_ptr<T>(storage, static_cast<T*>(storage->value.get()));
        return true;
    }

private:
    // Release the cache before its backend, and the backend before its runtime.
    struct Storage {
        Storage(std::shared_ptr<Backend> backend, std::shared_ptr<Runtime> runtime)
            : runtime(std::move(runtime)), backend(std::move(backend)) {}
        std::shared_ptr<Runtime> runtime;
        std::shared_ptr<Backend> backend;
        std::shared_ptr<void> value;
    };
    const char* mType = nullptr;
    const Ops* mOps = nullptr;
    std::vector<std::shared_ptr<Storage>> mStorages;
};

// State requirements are needed before lazy executions exist.
struct MNN_PUBLIC OpState {
    static OpState describe(const Op* op);
    StepScope* (*activeStep)(Backend*) = nullptr;
    bool persistent = false;
    int owner = -1;
    int readerOf = -1;
    bool needsTensors = false;
    // Only operators with cross-op constraints participate in graph validation.
    using Producers = std::map<const Tensor*, const Op*>;
    bool (*validate)(const Schedule::OpCacheInfo&, Producers&) = nullptr;
};

// tools/script/register.py collects these definitions from core/*State.hpp.
#define REGISTER_OP_STATE(name, type, ...) inline OpState name(const Op* op)

// A graph and its same-stream clones share the mapping and its storage.
struct SessionState {
    // Only stateful pipeline operations are listed. Shared readers refer to their writer's entry.
    struct Binding {
        size_t operation;
        size_t stateIndex;
    };
    std::vector<StateEntry> entries;
    std::vector<Binding> opToState;

    static bool abortSkippedStep(Backend* backend, const Op* op) {
        auto active = OpState::describe(op).activeStep;
        auto* scope = active ? active(backend) : nullptr;
        if (!scope) {
            return false;
        }
        scope->fail();
        return true;
    }

    // Shared readers must follow their writer in pipeline order.
    static bool buildOpStateMapping(const Schedule::PipelineInfo& pipe, std::shared_ptr<SessionState>& state) {
        if (pipe.backend.primary->stateBinding() == Backend::StateBinding::GraphIO) {
            return true;
        }
        size_t stateCount = 0;
        std::map<int, size_t> owners;
        OpState::Producers producers;
        for (size_t i = 0; i < pipe.ops.size(); ++i) {
            const auto& info = pipe.ops[i];
            const auto op = info.op;
            const auto desc = OpState::describe(op);
            if (desc.validate && !desc.validate(info, producers)) {
                return false;
            }
            if (!desc.persistent) {
                continue;
            }
            if (!state) {
                state = std::make_shared<SessionState>();
            }
            if (desc.readerOf >= 0) {
                const auto writer = owners.find(desc.readerOf);
                if (writer == owners.end()) {
                    return false;
                }
                state->opToState.push_back({i, writer->second});
                continue;
            }
            const auto stateIndex = stateCount++;
            if (desc.owner >= 0 && !owners.emplace(desc.owner, stateIndex).second) {
                return false;
            }
            state->opToState.push_back({i, stateIndex});
        }
        return true;
    }

    static bool isSharedReader(const Op* op) {
        const auto desc = OpState::describe(op);
        return desc.persistent && desc.readerOf >= 0;
    }

    // New sessions allocate entries on their own backends. Same-stream clones bind existing entries.
    bool bindExecutionStates(Schedule::PipelineInfo& pipe, const std::shared_ptr<Runtime>& primaryRuntime,
                             const std::shared_ptr<Runtime>& cpuRuntime) {
        const bool initialize = entries.empty();
        std::vector<Execution*> writers(opToState.size(), nullptr);
        if (initialize) {
            entries.reserve(opToState.size());
        }
        for (const auto& binding : opToState) {
            auto& info = pipe.ops[binding.operation];
            // Mapping assigns consecutive indices to writers, always before their readers.
            auto& writer = writers[binding.stateIndex];
            auto it = info.executionCache.find(info.op);
            if (it == info.executionCache.end() || !it->second) {
                Execution* exe = nullptr;
                if (writer) {
                    if (!writer->onClone(writer->backend(), info.op, &exe)) {
                        return false;
                    }
                } else if (initialize) {
                    const auto desc = OpState::describe(info.op);
                    auto makeExecution = [&](Backend* backend) {
                        if (desc.needsTensors) {
                            return backend->onCreate(info.inputs, info.outputs, info.op);
                        }
                        return backend->onCreate({}, {}, info.op);
                    };
                    exe = makeExecution(pipe.backend.primary.get());
                    if (!exe && pipe.backend.primary != pipe.backend.backup) {
                        exe = makeExecution(pipe.backend.backup.get());
                    }
                }
                if (!exe) {
                    return false;
                }
                info.executionCache[info.op].reset(exe);
                it = info.executionCache.find(info.op);
            }
            auto execution = it->second.get();
            if (!execution->valid()) {
                return false;
            }
            if (!writer) {
                if (initialize) {
                    if (execution->backend() == pipe.backend.primary.get()) {
                        entries.emplace_back(pipe.backend.primary, primaryRuntime);
                    } else if (execution->backend() == pipe.backend.backup.get()) {
                        entries.emplace_back(pipe.backend.backup, cpuRuntime);
                    } else {
                        return false;
                    }
                }
                writer = execution;
            }
            auto& entry = entries[binding.stateIndex];
            if (execution->backend()->type() != entry.backend()->type() || !execution->onBindState(entry)) {
                return false;
            }
        }
        return true;
    }
};
} // namespace MNN
#endif
