#ifndef HexagonIndexedLinear_hpp
#define HexagonIndexedLinear_hpp

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#include "HexagonExecution.hpp"

#include <memory>

namespace MNN {

// MoE expert projection: one W4 weight bank per expert, selected at runtime by
// the routing ids. Banks are packed into the vrmpy int4 layout at create time
// and the DSP groups routed rows by expert before the GEMM.
class HexagonIndexedLinear : public HexagonExecution {
public:
    virtual ~HexagonIndexedLinear();

    bool onClone(Backend* bn, const Op* op, Execution** dst) override;

    static HexagonIndexedLinear* create(Backend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                                        const std::vector<Tensor*>& outputs);

    struct Resource;

private:
    explicit HexagonIndexedLinear(Backend* backend, std::shared_ptr<Resource> resource);

    // Packs every expert bank into the HMX int4 layout. Must run inside
    // create(): the Op pointer is only valid there (external weights are
    // rebuilt into a temporary FlatBuffer that dies with the caller).
    ErrorCode pack(const Op* op);

    ErrorCode onBuildCmd(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                         std::vector<HexagonCommand>& dst) override;

    std::shared_ptr<Resource> mResource;
};

} // namespace MNN

#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
#endif
