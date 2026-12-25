//
//  StatePolicies.hpp
//  MNN
//
//  Created by MNN on 2026/12/17.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef StatePolicies_hpp
#define StatePolicies_hpp

#include "core/ModuleContext.hpp"
#include "core/Backend.hpp"
#include <algorithm>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>
#include <string>

namespace MNN {

// A contiguous slice copied from the pruned tail [unchangedPrefixLen, prevLen) to
// [dstBegin, dstBegin + length) in original history order.
struct ReserveSpan {
    size_t srcBegin = 0;
    size_t dstBegin = 0;
    size_t length = 0;
};

enum class SequenceStateError {
    None = 0,
    InvalidRange,
    EraseOutOfRange,
    LengthOverflow, // committed length cannot be represented by currentLength
    TransactionActive,
};

// One logical plan per decoding stream. Only the resolved step is visible to cache writers.
struct SequenceStatePolicy {
    MNN_PUBLIC static uint8_t policyId;
    explicit SequenceStatePolicy(int layers = 0) : layerCount(layers) {}
    SequenceStatePolicy(const SequenceStatePolicy&) = delete;
    SequenceStatePolicy& operator=(const SequenceStatePolicy&) = delete;

    static SequenceStatePolicy* fromBackend(const Backend* backend) {
        const auto& context = backend->getModuleContext();
        return context ? context->get<SequenceStatePolicy>() : nullptr;
    }
    bool busy() const { return mScope != nullptr; }
    StepScope* executing() const { return mScope && mScope->executing() ? mScope : nullptr; }
    bool needsRebuild = false;
    bool prefixWriteFailed = false;

    enum class Operation { Append, Erase };

    // Only user edits require rebuilding the causal suffix before backend execution.
    enum class EraseReason { Ordinary, VerifiedSpeculativeTail, HistoryEdit };

    struct Action {
        Operation kind = Operation::Append;
        int begin = 0;  // erase: start offset relative to the pre-step cache; append: 0
        int len = 0;    // append/erase: row count
        EraseReason eraseReason = EraseReason::Ordinary;
        Action(Operation k, int b, int n, EraseReason reason = EraseReason::Ordinary)
            : kind(k), begin(b), len(n), eraseReason(reason) {}
    };

    enum class PrefixAction { None, Load, Save };

    PrefixAction prefixAction = PrefixAction::None;
    std::string prefixFileName;
    int prefixLength = 0;
    size_t prefixSessionId = 0;
    int layerIndex = 0;
    int layerCount = 0;

    bool loadsPrefix() const { return prefixAction == PrefixAction::Load && !prefixFileName.empty(); }
    bool savesPrefix() const { return prefixAction == PrefixAction::Save && !prefixFileName.empty(); }

    // Dense and recurrent writers share the file numbering of a hybrid model.
    int takePrefixLayer() {
        if (layerCount <= 0) {
            return -1;
        }
        const int index = layerIndex;
        layerIndex = (index + 1) % layerCount;
        return index;
    }

    size_t capacity = 0;

    // ---- Logical length + incremental action list. ----
    // currentLength is the committed length *before* this step. Action records
    // use this coordinate space. Only standalone callers commit with sync().
    int currentLength = 0;
private:
    // Borrowed until commit or scope exit. Clones share the policy itself.
    StepScope* mScope = nullptr;
    std::vector<Action> mActions;

public:
    // Replace any pending edit. Coordinates refer to the last committed history.
    void eraseHistory(size_t begin = 0, size_t end = 0) {
        mActions.clear();
        const size_t current = currentLength > 0 ? static_cast<size_t>(currentLength) : 0;
        const size_t eraseEnd = (end == 0 || end > current) ? current : end;
        if (begin < eraseEnd) {
            erase(static_cast<int>(begin), static_cast<int>(eraseEnd - begin));
        }
    }

    const std::vector<Action>& actions() const { return mActions; }
    void setActions(std::vector<Action> actions) {
        mActions = std::move(actions);
    }

    // Append actions accumulate; setAppend replaces just the append part of a step.
    void append(int n) {
        if (n != 0) {
            mActions.push_back({Operation::Append, 0, n});
        }
    }
    void setAppend(int n) {
        if (mActions.size() == 1 && mActions.front().kind == Operation::Append && n != 0) {
            mActions.front().len = n;
            return;
        }
        mActions.erase(std::remove_if(mActions.begin(), mActions.end(), [](const Action& op) {
            return op.kind == Operation::Append;
        }), mActions.end());
        append(n);
    }
    void erase(int begin, int len, EraseReason reason = EraseReason::Ordinary) {
        if (len != 0) {
            mActions.emplace_back(Operation::Erase, begin, len, reason);
        }
    }
    bool hasHistoryEdit() const {
        for (const auto& op : mActions) {
            if (op.kind == Operation::Erase && op.eraseReason == EraseReason::HistoryEdit) {
                return true;
            }
        }
        return false;
    }
    void clearErases() {
        mActions.erase(std::remove_if(mActions.begin(), mActions.end(), [](const Action& op) {
            return op.kind == Operation::Erase;
        }), mActions.end());
    }

    // Replaces the pending erase, retaining the legacy rollback clamp.
    void setEraseTail(size_t count, EraseReason reason = EraseReason::Ordinary) {
        clearErases();
        if (currentLength > 0 && count != 0) {
            const int n = static_cast<int>(std::min(count, static_cast<size_t>(currentLength)));
            mActions.emplace_back(Operation::Erase, currentLength - n, n, reason);
        }
    }

    bool hasVerifiedSpeculativeTail(int acceptedLength) const {
        if (acceptedLength < 0 || acceptedLength >= currentLength || mActions.size() != 1) {
            return false;
        }
        const auto& op = mActions.front();
        return op.kind == Operation::Erase && op.eraseReason == EraseReason::VerifiedSpeculativeTail &&
               op.begin == acceptedLength && op.len == currentLength - acceptedLength;
    }

    struct Step {
        size_t prevLen = 0;
        int removedLen = 0;
        size_t unchangedPrefixLen = 0;
        size_t keptLen = 0;
        size_t appendLen = 0;
        size_t committedLen = 0;
        size_t capacityHint = 0;
        std::vector<ReserveSpan> reserves;

        bool resetsHistory() const { return keptLen == 0; }
        bool hasCompaction() const { return !reserves.empty(); }
    };

private:
    Step mStep;

public:
    const Step& step() const { return mStep; }

    SequenceStateError prepare(StepScope& scope, int diskLength = 0) {
        if (busy()) {
            return SequenceStateError::TransactionActive;
        }
        const auto error = analyze(mStep);
        if (error != SequenceStateError::None) {
            return error;
        }
        if (diskLength < 0 || diskLength > int(std::numeric_limits<int>::max() - mStep.committedLen) ||
            (needsRebuild && !mStep.resetsHistory())) {
            return SequenceStateError::InvalidRange;
        }
        mScope = &scope;
        const int previousLayer = layerIndex;
        scope.stage([this, previousLayer, diskLength](bool publish) {
            if (publish) {
                commit(mStep, diskLength);
                needsRebuild = false;
            } else if (executing()) {
                layerIndex = previousLayer;
                needsRebuild = true;
            }
            mScope = nullptr;
        });
        return SequenceStateError::None;
    }

    static void stageInt(const SequenceStatePolicy* sequence, int& target, int value) {
        auto* scope = sequence ? sequence->executing() : nullptr;
        if (!scope) {
            target = value;
            return;
        }
        scope->stage([&target, value](bool publish) {
            if (publish) {
                target = value;
            }
        });
    }

    // Borrow the active step, or fill caller-owned scratch for a standalone execution.
    const Step* resolveStep(Step& scratch) const;
    SequenceStateError analyze(Step& result) const {
        if (currentLength < 0) {
            return SequenceStateError::InvalidRange;
        }
        Step step;
        step.prevLen = currentLength;
        step.capacityHint = capacity;
        std::vector<std::pair<int, int>> erases;
        const int limit = std::numeric_limits<int>::max();
        for (const auto& op : mActions) {
            switch (op.kind) {
                case Operation::Append:
                    if (op.len < 0) {
                        return SequenceStateError::InvalidRange;
                    }
                    if (op.len > limit - step.appendLen) {
                        return SequenceStateError::LengthOverflow;
                    }
                    step.appendLen += op.len;
                    break;
                case Operation::Erase:
                    if (op.begin < 0 || op.len <= 0) {
                        return SequenceStateError::InvalidRange;
                    }
                    if (op.begin > currentLength || op.len > currentLength - op.begin) {
                        return SequenceStateError::EraseOutOfRange;
                    }
                    erases.emplace_back(op.begin, op.begin + op.len);
                    break;
                default:
                    return SequenceStateError::InvalidRange;
            }
        }
        // Sorted intervals let us emit each surviving run once, even for overlapping erases.
        std::sort(erases.begin(), erases.end());
        step.unchangedPrefixLen = erases.empty() ? step.prevLen : size_t(erases.front().first);
        size_t src = step.unchangedPrefixLen;
        size_t dst = src;
        auto keepUntil = [&](size_t end) {
            if (end <= src) {
                return;
            }
            ReserveSpan span;
            span.srcBegin = src;
            span.dstBegin = dst;
            span.length = end - src;
            step.reserves.push_back(span);
            dst += span.length;
        };
        for (const auto& erase : erases) {
            keepUntil(erase.first);
            src = std::max(src, size_t(erase.second));
        }
        keepUntil(step.prevLen);
        step.keptLen = dst;
        step.removedLen = int(step.prevLen - dst);
        if (step.appendLen > limit - dst) {
            return SequenceStateError::LengthOverflow;
        }
        step.committedLen = dst + step.appendLen;
        result = std::move(step);
        return SequenceStateError::None;
    }

    // -1 denotes invalid metadata; arithmetic consumers must first validate analyze().
    int totalErased() const {
        Step step;
        return analyze(step) == SequenceStateError::None ? step.removedLen : -1;
    }
    int totalAppended() const {
        Step step;
        return analyze(step) == SequenceStateError::None ? int(step.appendLen) : -1;
    }

    void commit(const Step& step, int diskLength = 0) {
        currentLength = int(step.committedLen) + diskLength;
        mActions.clear();
    }

    // On failure neither the length nor its pending actions change.
    SequenceStateError sync() {
        Step step;
        const auto error = analyze(step);
        if (error == SequenceStateError::None) {
            commit(step);
        }
        return error;
    }

    // Per-request reservation target, restored on exit so nested chunk forwards keep
    // the outer reservation. Decode headroom is bounded by the prompt size to avoid
    // reserving the whole generation limit for short requests.
    struct CapacityScope {
        CapacityScope(SequenceStatePolicy& plan, size_t promptLength, int maxTokens)
            : mPlan(plan), mPreviousCapacity(plan.capacity) {
            if (maxTokens < 0 || plan.prefixLength < 0) {
                return;
            }
            Step step;
            if (plan.analyze(step) != SequenceStateError::None) {
                return;
            }
            const size_t decodeHeadroom = std::min(promptLength, static_cast<size_t>(maxTokens));
            const size_t limit = std::numeric_limits<int>::max() - 128;
            size_t capacity = step.keptLen;
            for (size_t length : {static_cast<size_t>(plan.prefixLength), promptLength, decodeHeadroom}) {
                if (capacity > limit || length > limit - capacity) {
                    return;
                }
                capacity += length;
            }
            plan.capacity = std::max(mPreviousCapacity, capacity);
        }
        ~CapacityScope() {
            mPlan.capacity = mPreviousCapacity;
        }
    private:
        SequenceStatePolicy& mPlan;
        size_t mPreviousCapacity;
    };
};

inline const SequenceStatePolicy::Step* SequenceStatePolicy::resolveStep(Step& scratch) const {
    if (mScope) {
        return &mStep;
    }
    return analyze(scratch) == SequenceStateError::None ? &scratch : nullptr;
}

// A recurrent writer can discard a suffix of its pending block. Editing any
// earlier state requires replay from a checkpoint or a full reset.
struct RecurrentStatePolicy {
    MNN_PUBLIC static uint8_t policyId;
    int verifyLength = 0;

    struct Step {
        bool reset = false;
        int removedLen = 0;
        int pendingLen = 0;
        int commitLen = 0;
        int verifyLength = 0;
    };

    static ErrorCode resolveStep(const Backend* backend, bool restore, Step& step, int pending = 0);

    ErrorCode resolve(const SequenceStatePolicy& sequence, bool restore, int pending, Step& step) const {
        // All writers in a forward use the same validated history, even during resize.
        SequenceStatePolicy::Step standalone;
        const auto* history = sequence.resolveStep(standalone);
        if (!history) {
            return INPUT_DATA_ERROR;
        }
        step.reset = history->resetsHistory();
        step.removedLen = history->removedLen;
        step.verifyLength = verifyLength;
        if (!restore && !step.reset && (history->hasCompaction() || step.removedLen > pending)) {
            if (auto* scope = sequence.executing()) {
                scope->fail();
            }
            return NOT_SUPPORT;
        }
        step.pendingLen = restore || step.reset ? 0 : pending;
        step.commitLen = restore || step.reset ? 0 : pending - step.removedLen;
        return NO_ERROR;
    }
};

inline ErrorCode RecurrentStatePolicy::resolveStep(const Backend* backend, bool restore, Step& step, int pending) {
    const auto& context = backend->getModuleContext();
    auto* recurrent = context ? context->get<RecurrentStatePolicy>() : nullptr;
    auto* sequence = SequenceStatePolicy::fromBackend(backend);
    return recurrent && sequence ? recurrent->resolve(*sequence, restore, pending, step) : NO_ERROR;
}

inline std::shared_ptr<ModuleContext> makeSequenceContext(int layers = 0) {
    auto context = std::make_shared<ModuleContext>();
    context->add(std::make_shared<SequenceStatePolicy>(layers));
    context->add(std::make_shared<RecurrentStatePolicy>());
    return context;
}

} // namespace MNN

#endif // StatePolicies_hpp
