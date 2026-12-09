#ifndef HexagonInterp_hpp
#define HexagonInterp_hpp

#include "HexagonExecution.hpp"

namespace MNN {

// Nearest-neighbour resize on pack64 fp16 tensors (resizeType == 1). Coordinate mapping mirrors
// the CPU kernel: s = clamp(floor(o * scale + offset), 0, in - 1), with scale/offset already
// resolved by the geometry pass for every coordinate-transform mode.
class HexagonInterp : public HexagonExecution {
public:
    HexagonInterp(Backend* backend, float widthScale, float widthOffset, float heightScale, float heightOffset);
    virtual ~HexagonInterp() = default;

    static HexagonInterp* create(Backend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                                 const std::vector<Tensor*>& outputs);
    bool onClone(Backend* bn, const Op* op, Execution** dst) override;

private:
    ErrorCode onBuildCmd(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                         std::vector<HexagonCommand>& dst) override;

    float mWidthScale;
    float mWidthOffset;
    float mHeightScale;
    float mHeightOffset;
};

} // namespace MNN

#endif // HexagonInterp_hpp
