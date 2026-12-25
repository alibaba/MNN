//
//  ModuleContext.hpp
//  MNN
//
//  Created by MNN on 2026/12/17.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef MNN_ModuleContext_hpp
#define MNN_ModuleContext_hpp

#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace MNN {
struct SessionState;

// Participants borrow their state until synchronous forward completes.
class StepScope {
    enum class Status : uint8_t { Pending, Executing, Failed, Closed };

    struct Participant {
        std::function<void(bool)> finish;
        std::function<bool()> ready;
        std::function<void()> checkpoint;
    };
public:
    using Participants = std::vector<Participant>;
    explicit StepScope(Participants* scratch = nullptr) : mScratch(scratch) {
        if (scratch) {
            mParticipants.swap(*scratch);
            mParticipants.clear();
        }
    }
    StepScope(const StepScope&) = delete;
    StepScope& operator=(const StepScope&) = delete;
    ~StepScope() {
        for (auto it = mParticipants.rbegin(); it != mParticipants.rend(); ++it) {
            it->finish(false);
        }
        if (mScratch) {
            mParticipants.clear();
            mParticipants.swap(*mScratch);
        }
    }

    void stage(std::function<void(bool)> finish, std::function<bool()> ready = {},
               std::function<void()> checkpoint = {}) {
        mParticipants.push_back({std::move(finish), std::move(ready), std::move(checkpoint)});
    }

    bool beginExecution() {
        if (mStatus != Status::Pending) {
            return false;
        }
        mStatus = Status::Executing;
        return true;
    }
    // Failed executions still need rollback. Cancelling before execution leaves state untouched.
    bool executing() const { return mStatus == Status::Executing || mStatus == Status::Failed; }
    void fail() { mStatus = executing() ? Status::Failed : Status::Closed; }

    bool commit() {
        if (mStatus != Status::Executing) {
            return false;
        }
        for (const auto& entry : mParticipants) {
            if (entry.ready && !entry.ready()) {
                fail();
            }
            if (mStatus != Status::Executing) {
                return false;
            }
        }
        // Once publication starts, finish callbacks must not fail.
        mStatus = Status::Closed;
        for (const auto& entry : mParticipants) {
            entry.finish(true);
        }
        // Persistence failures cannot roll back an already published step.
        for (const auto& entry : mParticipants) {
            if (entry.checkpoint) {
                entry.checkpoint();
            }
        }
        mParticipants.clear();
        return true;
    }

private:
    Participants mParticipants;
    Participants* mScratch;
    Status mStatus = Status::Pending;
};

// Install policies before sharing the context. Each policy owns one exported key shared by all DSOs.
struct ModuleContext {
    ModuleContext() = default;
    ModuleContext(const ModuleContext&) = delete;
    ModuleContext& operator=(const ModuleContext&) = delete;

    template <class T>
    T* get() const {
        for (const auto& policy : mPolicies) {
            if (policy.id == &T::policyId) {
                return static_cast<T*>(policy.value.get());
            }
        }
        return nullptr;
    }
    template <class T>
    T* add(std::shared_ptr<T> policy) {
        if (!policy || get<T>()) {
            return nullptr;
        }
        auto* value = policy.get();
        mPolicies.push_back({&T::policyId, std::move(policy)});
        return value;
    }

    // Sessions own their allocating backends, which retain this context.
    mutable std::vector<std::weak_ptr<SessionState>> sessions;
private:
    struct Policy {
        const uint8_t* id;
        std::shared_ptr<void> value;
    };
    std::vector<Policy> mPolicies;
};

} // namespace MNN
#endif
