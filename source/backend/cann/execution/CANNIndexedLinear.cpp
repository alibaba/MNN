#include "CANNIndexedLinear.hpp"
#include "CANNConvolution.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "MNN_generated.h"
#include "core/FileLoader.hpp"
#include "core/IndexedLinearCommon.hpp"
#include "core/Macro.h"
#include "core/TensorUtils.hpp"

namespace MNN {
namespace CANN {

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
namespace {

inline size_t alignUp512(size_t v) {
    return (v + 511ULL) & ~511ULL;
}

} // namespace
#endif // MNN_SUPPORT_TRANSFORMER_FUSE

CANNIndexedLinear* CANNIndexedLinear::create(CANNExecutionBackend* backend, const Op* op,
                                             const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
    if (!backend || !op) {
        return nullptr;
    }
    const bool isDenseFused = (op->main_type() == OpParameter_FusedLinearParam);
    if (!isDenseFused && op->main_type() != OpParameter_IndexedLinearParam) {
        return nullptr;
    }

    int E = 0, K = 0, N = 0;
    if (!IndexedLinearCommon::dimensions(op, E, K, N)) {
        return nullptr;
    }
    const int maxK = isDenseFused ? 8192 : 4096;
    const int maxN = isDenseFused ? 32768 : 16384;
    if (E <= 0 || E > 256 || K <= 0 || K > maxK || (K % 64) != 0 || N <= 0 || N > maxN || (N % 128) != 0) {
        return nullptr;
    }

    bool fuseSwiGLU = isDenseFused;
    bool hasLn = false;
    float lnEps = 1e-6f;
    const LayerNorm* lnParam = nullptr;
    int inputMode = 0;
    int routeWeight = 0;
    float routeScale = 1.0f;
    if (isDenseFused) {
        const auto* fp = op->main_as_FusedLinearParam();
        if (!fp || !fp->act_silu_mul() || fp->row_mul() || !fp->convs() || fp->convs()->size() != 2) {
            return nullptr;
        }
        if (fp->has_ln()) {
            lnParam = fp->ln();
            if (!lnParam || !lnParam->useRMSNorm() || lnParam->group() > 1 || inputs.size() < 2 || outputs.size() < 2 ||
                K < 128 || K > 4096 || (K % 128) != 0) {
                return nullptr;
            }
            if (lnParam->beta() && lnParam->beta()->size() > 0) {
                for (int bi = 0; bi < static_cast<int>(lnParam->beta()->size()); ++bi) {
                    if (lnParam->beta()->Get(bi) != 0.0f) {
                        return nullptr;
                    }
                }
            }
            hasLn = true;
            lnEps = lnParam->epsilon();
        }
    } else {
        const auto* param = op->main_as_IndexedLinearParam();
        if (!param) {
            return nullptr;
        }
        inputMode = param->inputMode();
        if (inputMode != 0 && inputMode != 1) {
            return nullptr;
        }
        if (param->fusedActivation() != -1 && param->fusedActivation() != UnaryOpOperation_SILU) {
            return nullptr;
        }
        fuseSwiGLU = (param->fusedActivation() == UnaryOpOperation_SILU);
        routeWeight = param->routeWeight();
        routeScale = param->routeScale();
        if (routeWeight != 0 && routeWeight != 2) {
            return nullptr;
        }
        if (routeWeight == 2 && (N > 8192 || fuseSwiGLU)) {
            return nullptr;
        }
        if (!backend->cannRuntime()->ensureMoeVm(true)) {
            return nullptr;
        }
    }

    // Build cross-module cache key ONLY when ALL underlying weights live in an external weight file:
    // inline weights (e.g. unit-test models) keep an empty cacheKey so distinct ops never alias!
    const char* extPath = op->externalPath() ? op->externalPath()->c_str() : "";
    const char* w8EnvStr = std::getenv("MNN_CANN_W8A8");
    const char* w4a8EnvStr = std::getenv("MNN_CANN_W4A8");
    std::string cacheKey;
    if (extPath[0] != '\0') {
        uint64_t extHash = 1469598103934665603ULL;
        auto mixU64 = [&](uint64_t v) {
            extHash ^= v;
            extHash *= 1099511628211ULL;
        };
        bool allExternal = false;
        uint64_t extOff0 = 0;
        if (isDenseFused) {
            const auto* convs = op->main_as_FusedLinearParam()->convs();
            if (convs && convs->size() == 2 && convs->Get(0)->external() && convs->Get(0)->external()->size() > 1 &&
                convs->Get(0)->external()->Get(1) > 0 && convs->Get(1)->external() &&
                convs->Get(1)->external()->size() > 1 && convs->Get(1)->external()->Get(1) > 0) {
                extOff0 = static_cast<uint64_t>(convs->Get(0)->external()->Get(0));
                for (int i = 0; i < 2; ++i) {
                    const auto* ex = convs->Get(i)->external();
                    for (int k = 0; k < static_cast<int>(ex->size()); ++k) {
                        mixU64(static_cast<uint64_t>(ex->Get(k)));
                    }
                }
                if (hasLn && lnParam && lnParam->external() && lnParam->external()->size() > 1) {
                    mixU64(static_cast<uint64_t>(lnParam->external()->Get(0)));
                    mixU64(static_cast<uint64_t>(lnParam->external()->Get(1)));
                } else if (hasLn && lnParam && lnParam->gamma()) {
                    allExternal = false;
                }
                allExternal = (!hasLn || (lnParam && lnParam->external() && lnParam->external()->size() > 1 &&
                                          lnParam->external()->Get(1) > 0));
            }
        } else {
            const auto* linears = op->main_as_IndexedLinearParam()->linears();
            if (linears && static_cast<int>(linears->size()) == E && E > 0) {
                allExternal = true;
                for (int e = 0; e < E; ++e) {
                    const auto* ex = linears->Get(e)->external();
                    if (!ex || ex->size() <= 1 || ex->Get(1) <= 0) {
                        allExternal = false;
                        break;
                    }
                    if (e == 0) {
                        extOff0 = static_cast<uint64_t>(ex->Get(0));
                    }
                    for (int k = 0; k < static_cast<int>(ex->size()); ++k) {
                        mixU64(static_cast<uint64_t>(ex->Get(k)));
                    }
                }
            }
        }
        if (allExternal) {
            char metaBuf[224];
            std::snprintf(metaBuf, sizeof(metaBuf), ":%llu:%016llx:%d:%d:%d:%d:%d:%d:%08x:%s:%s",
                          static_cast<unsigned long long>(extOff0), static_cast<unsigned long long>(extHash), E, K, N,
                          inputMode, fuseSwiGLU ? 1 : 0, routeWeight,
                          static_cast<uint32_t>(CANNExecutionBackend::floatToBits(routeScale)),
                          w8EnvStr ? w8EnvStr : "auto", w4a8EnvStr ? w4a8EnvStr : "auto");
            cacheKey.reserve(10 + std::strlen(extPath) + std::strlen(metaBuf));
            cacheKey = isDenseFused ? "moe_il:1:" : "moe_il:0:";
            cacheKey += extPath;
            cacheKey += metaBuf;
        }
    }

    auto cached = backend->cannRuntime()->getOrCreateResource(cacheKey, [&]() -> std::shared_ptr<void> {
        // Probe expert 0 to determine quantization format & sizes
        auto q0 = IndexedLinearCommon::loadLinear(op, 0, backend, false);
        if (!q0 || !q0->weight.get()) {
            return nullptr;
        }
        const size_t minInt4Bytes = (static_cast<size_t>(N) * static_cast<size_t>(K)) / 2ULL;
        const size_t minInt8Bytes = static_cast<size_t>(N) * static_cast<size_t>(K);
        const bool isNativeSymInt8 = isDenseFused && (E == 1) && !q0->canUseInt4 && !q0->asymmetric &&
                                     (q0->alphaSize == N) && (static_cast<size_t>(q0->weight.size()) >= minInt8Bytes);
        if (!q0->canUseInt4 && !isNativeSymInt8) {
            return nullptr;
        }
        // Reject unreadable or non-zero bias across ALL experts (not only expert 0).
        std::vector<float> be;
        for (int e = 0; e < E; ++e) {
            if (!IndexedLinearCommon::loadBias(op, e, be)) {
                return nullptr;
            }
            for (float v : be) {
                if (v != 0.0f) {
                    return nullptr;
                }
            }
        }
        const bool useW8A8 = isDenseFused && (E == 1) && ((K % 128) == 0) &&
                             backend->cannRuntime()->shouldUseW8A8(extPath, K, N, isNativeSymInt8, q0->asymmetric);
        const bool useW4A8 =
            isDenseFused && (E == 1) && (!useW8A8) && backend->cannRuntime()->shouldUseW4A8(K, N, /*fuseSwiGLU=*/true);
        if (isNativeSymInt8 && !useW8A8) {
            return nullptr;
        }

        const int kTiles = K / 64;
        const int nTiles = (N + 127) / 128;
        const int nPad = nTiles * 128;
        const bool rawAsym = q0->asymmetric;
        const bool hasZero = (!useW8A8) && rawAsym;
        const int expectedAlphaSize = q0->alphaSize;
        int alphaPerRow = 1;
        if (!isNativeSymInt8) {
            const int alphaDenom = rawAsym ? (2 * N) : N;
            if (alphaDenom <= 0 || (expectedAlphaSize % alphaDenom) != 0) {
                return nullptr;
            }
            alphaPerRow = expectedAlphaSize / alphaDenom;
            if (alphaPerRow <= 0 || (kTiles % alphaPerRow) != 0) {
                return nullptr;
            }
        }

        const size_t wBytes = useW8A8 ? alignUp512(static_cast<size_t>(nPad) * static_cast<size_t>(K))
                                      : alignUp512(static_cast<size_t>(nTiles) * static_cast<size_t>(kTiles) * 4096ULL);
        const size_t szBytes = useW8A8 ? alignUp512(static_cast<size_t>(nPad) * sizeof(uint16_t))
                                       : alignUp512(static_cast<size_t>(nTiles) * static_cast<size_t>(kTiles) * 256ULL *
                                                    (hasZero ? 2ULL : 1ULL));
        const size_t w8MetaBytes = useW4A8 ? alignUp512(static_cast<size_t>(nPad) * 2ULL * sizeof(uint16_t)) : 0ULL;
        const size_t expertStride = wBytes + szBytes + w8MetaBytes;
        const size_t totalBytes = static_cast<size_t>(E) * expertStride;
        // Must fit inside ONE 144 MiB ION bank (<= 140 MiB) so all E experts share one base bank!
        if (totalBytes > 140ULL * 1024ULL * 1024ULL) {
            MNN_ERROR("[MNN_CANN_VM] IndexedLinear totalBytes=%.1f MiB > 140 MiB (E=%d K=%d N=%d)\n",
                      static_cast<double>(totalBytes) / (1024.0 * 1024.0), E, K, N);
            return nullptr;
        }

        auto res = std::make_shared<Resource>();
        res->runtime = backend->cannRuntime();
        res->E = E;
        res->K = K;
        res->N = N;
        res->expertStride = static_cast<uint32_t>(expertStride);
        res->sRelOff = static_cast<uint32_t>(wBytes);
        res->zRelOff = hasZero ? static_cast<int32_t>(wBytes) : -1;
        res->w8MetaRelOff = useW4A8 ? static_cast<uint32_t>(wBytes + szBytes) : 0U;
        res->hasZero = hasZero;
        res->isW8A8 = useW8A8;
        res->denseFused = isDenseFused;
        res->hasLn = hasLn;
        res->lnEps = lnEps;
        res->fuseSwiGLU = fuseSwiGLU;
        res->inputMode = inputMode;
        res->routeWeight = routeWeight;
        res->routeScale = routeScale;

        if (hasLn && lnParam) {
            std::vector<float> gammaVec;
            const bool hasInlineGamma = (lnParam->gamma() != nullptr && lnParam->gamma()->size() > 0);
            const bool hasInlineBeta = (lnParam->beta() != nullptr && lnParam->beta()->size() > 0);
            if (hasInlineGamma || hasInlineBeta) {
                if (!hasInlineGamma || !hasInlineBeta || lnParam->gamma()->size() != lnParam->beta()->size()) {
                    return nullptr;
                }
                gammaVec.assign(lnParam->gamma()->data(), lnParam->gamma()->data() + lnParam->gamma()->size());
            } else if (lnParam->external() && lnParam->external()->size() >= 2 && lnParam->external()->data()[0] >= 0 &&
                       lnParam->external()->data()[1] > 0 &&
                       (lnParam->external()->size() == 2 || lnParam->external()->data()[2] == 0 ||
                        lnParam->external()->data()[2] == lnParam->external()->data()[1]) &&
                       op->externalPath() != nullptr) {
                const size_t gBytes = static_cast<size_t>(lnParam->external()->data()[1]);
                if ((gBytes % sizeof(float)) != 0) {
                    return nullptr;
                }
                gammaVec.resize(gBytes / sizeof(float));
                FileLoader loader(op->externalPath()->c_str());
                if (!loader.valid()) {
                    return nullptr;
                }
                loader.offset(lnParam->external()->data()[0]);
                if (!loader.read(reinterpret_cast<char*>(gammaVec.data()), gBytes)) {
                    return nullptr;
                }
                if (lnParam->external()->size() >= 3 && static_cast<size_t>(lnParam->external()->data()[2]) == gBytes) {
                    std::vector<float> betaVec(gammaVec.size());
                    if (!loader.read(reinterpret_cast<char*>(betaVec.data()), gBytes)) {
                        return nullptr;
                    }
                    for (float bv : betaVec) {
                        if (bv != 0.0f) {
                            return nullptr;
                        }
                    }
                }
            } else {
                return nullptr;
            }
            if (static_cast<int>(gammaVec.size()) != K) {
                return nullptr;
            }
            const size_t gFp16Bytes = static_cast<size_t>(K) * sizeof(uint16_t);
            res->gammaSlice = backend->cannRuntime()->allocSharedWeight(gFp16Bytes);
            if (res->gammaSlice.hostPtr != nullptr) {
                std::vector<uint16_t> fp16Gamma(static_cast<size_t>(K));
                CANNExecutionBackend::fp32ToFp16(gammaVec.data(), fp16Gamma.data(), static_cast<size_t>(K));
                backend->cannRuntime()->commitSharedWeight(res->gammaSlice.offset, fp16Gamma.data(), gFp16Bytes);
            } else {
                res->gammaSlice = backend->cannRuntime()->allocStatic(gFp16Bytes);
                if (!res->gammaSlice.valid()) {
                    return nullptr;
                }
                CANNExecutionBackend::fp32ToFp16(gammaVec.data(), reinterpret_cast<uint16_t*>(res->gammaSlice.hostPtr),
                                                 static_cast<size_t>(K));
            }
        }

        res->slice = backend->cannRuntime()->allocStatic(totalBytes);
        if (!res->slice.valid()) {
            return nullptr;
        }

        auto packOne = [&](int e, const std::shared_ptr<ConvolutionCommon::Int8Common>& q) -> bool {
            if (!q || !q->weight.get() || q->asymmetric != rawAsym || q->alphaSize != expectedAlphaSize) {
                return false;
            }
            const size_t qBytes = static_cast<size_t>(q->weight.size());
            if (isNativeSymInt8) {
                if (q->canUseInt4 || qBytes < minInt8Bytes) {
                    return false;
                }
            } else {
                if (!q->canUseInt4 || qBytes < minInt4Bytes) {
                    return false;
                }
            }
            const bool halfAlpha = q->alphaIsFp16 && q->alphaHalf.get() && !q->alpha.get();
            const uint16_t* aH = halfAlpha ? reinterpret_cast<const uint16_t*>(q->alphaHalf.get()) : nullptr;
            const float* aF = halfAlpha ? nullptr : q->getAlphaFloat();
            if (!aH && !aF) {
                return false;
            }
            uint8_t* eBase = res->slice.hostPtr + static_cast<size_t>(e) * expertStride;
            uint16_t* sDst = reinterpret_cast<uint16_t*>(eBase + wBytes);
            if (useW8A8) {
                std::memset(eBase + wBytes, 0, szBytes);
                int8_t* wDst8 = reinterpret_cast<int8_t*>(eBase);
                const uint8_t* w4Ptr = isNativeSymInt8 ? nullptr : reinterpret_cast<const uint8_t*>(q->weight.get());
                const int8_t* w8Ptr = isNativeSymInt8 ? q->weight.get() : nullptr;
                constexpr int kWorkers = 6;
                if (N >= 512) {
                    const int chunk = ((N + kWorkers - 1) / kWorkers + 127) & ~127;
                    std::vector<std::thread> threads;
                    threads.reserve(kWorkers);
                    for (int start = 0; start < N; start += chunk) {
                        const int end = std::min(N, start + chunk);
                        threads.emplace_back(CANNConvolution::packW8A8Range, w4Ptr, w8Ptr, aF, aH, 0, start, end, K,
                                             alphaPerRow, rawAsym, wDst8, sDst);
                    }
                    for (auto& t : threads) {
                        t.join();
                    }
                } else {
                    CANNConvolution::packW8A8Range(w4Ptr, w8Ptr, aF, aH, 0, 0, N, K, alphaPerRow, rawAsym, wDst8, sDst);
                }
                return true;
            }
            uint8_t* wDst = eBase;
            uint16_t* zDst = nullptr;
            CANNConvolution::packB64Int4Range(reinterpret_cast<const uint8_t*>(q->weight.get()), aF, aH, 0, 0, N, K,
                                              alphaPerRow, hasZero, wDst, sDst, zDst);
            if (useW4A8) {
                std::memset(eBase + wBytes + szBytes, 0, w8MetaBytes);
                CANNConvolution::buildW4A8Meta(sDst, N, nPad, K, hasZero,
                                               reinterpret_cast<uint16_t*>(eBase + res->w8MetaRelOff));
            }
            return true;
        };

        if (!packOne(0, q0)) {
            return nullptr;
        }
        q0.reset();

        if (E > 1) {
            std::atomic<bool> ok{true};
            const int nWorkers = std::min(6, E - 1);
            std::vector<std::thread> threads;
            threads.reserve(static_cast<size_t>(nWorkers));
            for (int w = 0; w < nWorkers; ++w) {
                threads.emplace_back([&, w]() {
                    for (int e = 1 + w; e < E; e += nWorkers) {
                        if (!ok.load(std::memory_order_relaxed))
                            break;
                        auto qe = IndexedLinearCommon::loadLinear(op, e, backend, false);
                        if (!packOne(e, qe)) {
                            ok.store(false, std::memory_order_relaxed);
                            break;
                        }
                    }
                });
            }
            for (auto& t : threads) {
                t.join();
            }
            if (!ok.load()) {
                return nullptr;
            }
        }
        return res;
    });

    if (!cached) {
        return nullptr;
    }
    return new CANNIndexedLinear(backend, std::static_pointer_cast<Resource>(cached));
#else
    (void)backend;
    (void)op;
    (void)inputs;
    (void)outputs;
    return nullptr;
#endif
}

CANNIndexedLinear::CANNIndexedLinear(CANNExecutionBackend* backend, std::shared_ptr<Resource> res)
    : Execution(backend), mResource(std::move(res)) {}

bool CANNIndexedLinear::onClone(Backend* bn, const Op* op, Execution** dst) {
    (void)op;
    if (!dst) {
        return true;
    }
    *dst = new CANNIndexedLinear(static_cast<CANNExecutionBackend*>(bn), mResource);
    return true;
}

ErrorCode CANNIndexedLinear::onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    (void)outputs;
    if (mResource->denseFused && mResource->hasLn) {
        if (inputs.size() < 2 || !inputs[1]) {
            return COMPUTE_SIZE_ERROR;
        }
        mNormTmp.reset(Tensor::createDevice<float>(inputs[1]->shape(), inputs[1]->getDimensionType()));
        TensorUtils::copyShape(inputs[1], mNormTmp.get(), true);
        mNormTmp->buffer().type = inputs[1]->getType();
        if (!backend()->onAcquireBuffer(mNormTmp.get(), Backend::DYNAMIC)) {
            return OUT_OF_MEMORY;
        }
        backend()->onReleaseBuffer(mNormTmp.get(), Backend::DYNAMIC);
    }
    return NO_ERROR;
}

ErrorCode CANNIndexedLinear::onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    auto* bn = static_cast<CANNExecutionBackend*>(backend());
    const auto& r = *mResource;

    if (r.denseFused) {
        // Dense FusedLinear (optional binary RMSNorm + gate/up interleaved fused SwiGLU in OP 2!)
        Tensor* projIn = r.hasLn ? mNormTmp.get() : (inputs.empty() ? nullptr : inputs[0]);
        if (!projIn) {
            return COMPUTE_SIZE_ERROR;
        }
        const Tensor* rawIn = r.hasLn ? (inputs.size() >= 2 ? inputs[1] : nullptr) : inputs[0];
        const size_t inElems = rawIn ? static_cast<size_t>(rawIn->elementSize()) : 0ULL;
        if (r.K <= 0 || inElems == 0 || (inElems % static_cast<size_t>(r.K)) != 0) {
            return COMPUTE_SIZE_ERROR;
        }
        const uint32_t M = static_cast<uint32_t>(inElems / static_cast<size_t>(r.K));
        const uint32_t vmHint =
            (M > 1U) ? static_cast<uint32_t>(CANNVmKind::PrefillCoreLlm) : static_cast<uint32_t>(CANNVmKind::Default);

        if (r.hasLn) {
            if (inputs.size() < 2 || outputs.size() < 2) {
                return COMPUTE_SIZE_ERROR;
            }
            int32_t lnCmd[16] = {};
            lnCmd[0] = static_cast<int32_t>(kVmOpRmsNorm);
            lnCmd[1] = static_cast<int32_t>(M);
            lnCmd[2] = r.K;
            lnCmd[3] = static_cast<int32_t>(CANNExecutionBackend::getOffset(inputs[0]));
            lnCmd[4] = static_cast<int32_t>(CANNExecutionBackend::getOffset(inputs[1]));
            lnCmd[5] = static_cast<int32_t>(r.gammaSlice.offset);
            lnCmd[6] = static_cast<int32_t>(CANNExecutionBackend::getOffset(outputs[1]));
            lnCmd[7] = static_cast<int32_t>(CANNExecutionBackend::getOffset(mNormTmp.get()));
            lnCmd[8] = CANNExecutionBackend::floatToBits(r.lnEps);
            const int lnBanks[5] = {
                CANNExecutionBackend::getBankId(inputs[0]),
                CANNExecutionBackend::getBankId(inputs[1]),
                CANNExecutionBackend::getBankId(outputs[1]),
                CANNExecutionBackend::getBankId(mNormTmp.get()),
                r.gammaSlice.bankId,
            };
            ErrorCode lnRc = bn->pushCmd({inputs[0], inputs[1]}, {outputs[1], mNormTmp.get()}, lnBanks, 5, lnCmd,
                                         static_cast<uint32_t>(CANNVmKind::Default));
            if (lnRc != NO_ERROR) {
                return lnRc;
            }
        }

        int32_t cmd[16] = {};
        cmd[1] = static_cast<int32_t>(M);
        cmd[2] = r.K;
        cmd[3] = r.N;
        cmd[4] = static_cast<int32_t>(CANNExecutionBackend::getOffset(projIn));
        cmd[5] = static_cast<int32_t>(r.slice.offset);
        cmd[6] = static_cast<int32_t>(r.slice.offset + r.sRelOff);
        cmd[7] = -1; // no bias
        cmd[8] = static_cast<int32_t>(CANNExecutionBackend::getOffset(outputs[0]));
        cmd[9] = r.hasZero ? static_cast<int32_t>(r.slice.offset + static_cast<uint32_t>(r.zRelOff)) : -1;
        cmd[10] = 1; // flags=1 -> Fused Interleaved SwiGLU!

        if (M > 1U && !r.isW8A8 && r.w8MetaRelOff > 0U) {
            CANNMemSlice scratch = bn->cannRuntime()->getMoeScratchSlice();
            if (!scratch.valid()) {
                return OUT_OF_MEMORY;
            }
            cmd[0] = static_cast<int32_t>(kVmOpW4A8MatMul);
            cmd[11] = static_cast<int32_t>(r.slice.offset + r.w8MetaRelOff);
            cmd[12] = static_cast<int32_t>(scratch.offset);
            const int banks[4] = {
                CANNExecutionBackend::getBankId(projIn),
                CANNExecutionBackend::getBankId(outputs[0]),
                r.slice.bankId,
                scratch.bankId,
            };
            return bn->pushCmd({projIn}, {outputs[0]}, banks, 4, cmd, vmHint);
        }

        const int banks[3] = {
            CANNExecutionBackend::getBankId(projIn),
            CANNExecutionBackend::getBankId(outputs[0]),
            r.slice.bankId,
        };
        cmd[0] = static_cast<int32_t>(r.isW8A8 ? kVmOpW8A8MatMul : kVmOpW4A16MatMul);
        const uint32_t xBaseOff = CANNExecutionBackend::getOffset(projIn);
        const uint32_t yBaseOff = CANNExecutionBackend::getOffset(outputs[0]);
        const uint32_t outRowStride = static_cast<uint32_t>(r.N / 2);
        const uint32_t maxMStep = r.isW8A8 ? ((r.K <= 1024) ? 256U : M) : 128U;
        for (uint32_t m0 = 0; m0 < M;) {
            const uint32_t rem = M - m0;
            const uint32_t mCur = (rem > maxMStep) ? ((rem == maxMStep + 1U) ? (maxMStep - 1U) : maxMStep) : rem;
            cmd[1] = static_cast<int32_t>(mCur);
            cmd[4] = static_cast<int32_t>(xBaseOff + m0 * static_cast<uint32_t>(r.K) * sizeof(uint16_t));
            cmd[8] = static_cast<int32_t>(yBaseOff + m0 * outRowStride * sizeof(uint16_t));
            m0 += mCur;
            ErrorCode rc = bn->pushCmd({projIn}, {outputs[0]}, banks, 3, cmd, vmHint);
            if (rc != NO_ERROR) {
                return rc;
            }
        }
        return NO_ERROR;
    }

    // Routed MoE IndexedLinear (OP 11)
    if (inputs.size() < 2 || outputs.empty() || !inputs[0] || !inputs[1] || !outputs[0]) {
        return COMPUTE_SIZE_ERROR;
    }
    auto* x = inputs[0];
    auto* ids = inputs[1];
    auto* probs = (r.routeWeight == 2 && inputs.size() >= 3) ? inputs[2] : nullptr;
    auto* y = outputs[0];

    if (ids->dimensions() < 2) {
        return COMPUTE_SIZE_ERROR;
    }
    const int S = ids->length(0);
    const int topK = ids->length(1);
    if (S <= 0 || topK <= 0 || topK > 16) {
        return COMPUTE_SIZE_ERROR;
    }
    const size_t expectedX = (r.inputMode == 1)
                                 ? (static_cast<size_t>(S) * static_cast<size_t>(topK) * static_cast<size_t>(r.K))
                                 : (static_cast<size_t>(S) * static_cast<size_t>(r.K));
    if (static_cast<size_t>(x->elementSize()) != expectedX) {
        return COMPUTE_SIZE_ERROR;
    }
    if (r.routeWeight == 2 &&
        (!probs || static_cast<size_t>(probs->elementSize()) != static_cast<size_t>(S) * static_cast<size_t>(r.E))) {
        return COMPUTE_SIZE_ERROR;
    }

    CANNMemSlice scratch = bn->cannRuntime()->getMoeScratchSlice();
    if (!scratch.valid()) {
        return OUT_OF_MEMORY;
    }

    uint32_t flags = 0U;
    if (r.inputMode == 1)
        flags |= 1U;
    if (r.fuseSwiGLU)
        flags |= 2U;
    if (r.routeWeight == 2)
        flags |= 4U;
    if (r.hasZero)
        flags |= 8U;
    const uint32_t packedMeta = (static_cast<uint32_t>(r.E) & 0xFFFFU) |
                                ((static_cast<uint32_t>(topK) & 0xFFU) << 16U) | ((flags & 0xFFU) << 24U);

    int32_t cmd[16] = {};
    cmd[0] = static_cast<int32_t>(kVmOpMoeIndexedLinear);
    cmd[1] = S;
    cmd[2] = r.K;
    cmd[3] = r.N;
    cmd[4] = static_cast<int32_t>(packedMeta);
    cmd[5] = static_cast<int32_t>(CANNExecutionBackend::getOffset(x));
    cmd[6] = static_cast<int32_t>(CANNExecutionBackend::getOffset(ids));
    cmd[7] = probs ? static_cast<int32_t>(CANNExecutionBackend::getOffset(probs)) : -1;
    cmd[8] = static_cast<int32_t>(CANNExecutionBackend::getOffset(y));
    cmd[9] = static_cast<int32_t>(r.slice.offset);
    cmd[10] = static_cast<int32_t>(r.expertStride);
    cmd[11] = static_cast<int32_t>(r.sRelOff);
    cmd[12] = r.zRelOff;
    cmd[13] = static_cast<int32_t>(scratch.offset);
    cmd[14] = CANNExecutionBackend::floatToBits(r.routeScale);

    const int banks[6] = {
        CANNExecutionBackend::getBankId(x),
        CANNExecutionBackend::getBankId(ids),
        probs ? CANNExecutionBackend::getBankId(probs) : -1,
        CANNExecutionBackend::getBankId(y),
        r.slice.bankId,
        scratch.bankId,
    };
    return bn->pushCmd(inputs, outputs, banks, 6, cmd, static_cast<uint32_t>(CANNVmKind::MoELlm));
}

} // namespace CANN
} // namespace MNN
