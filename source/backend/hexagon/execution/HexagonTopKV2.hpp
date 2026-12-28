#ifndef HexagonTopKV2_hpp
#define HexagonTopKV2_hpp

#include "HexagonExecution.hpp"

namespace MNN {

class HexagonTopKV2 : public HexagonExecution {
public:
    virtual ~HexagonTopKV2() = default;

    bool onClone(Backend* bn, const Op* op, Execution** dst) override;

    static HexagonTopKV2* create(Backend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                                 const std::vector<Tensor*>& outputs);

private:
    HexagonTopKV2(Backend* backend, int k, bool routeSigmoid);

    ErrorCode onBuildCmd(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                         std::vector<HexagonCommand>& dst) override;

    int mK = 1;
    bool mRouteSigmoid = false;
};

class HexagonArgMax : public HexagonExecution {
public:
    HexagonArgMax(Backend* backend, int axis);
    ~HexagonArgMax() override = default;

    static HexagonArgMax* create(Backend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                                 const std::vector<Tensor*>& outputs);

protected:
    ErrorCode onBuildCmd(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                         std::vector<HexagonCommand>& dst) override;

private:
    int mAxis = -1;
};

} // namespace MNN

#endif
