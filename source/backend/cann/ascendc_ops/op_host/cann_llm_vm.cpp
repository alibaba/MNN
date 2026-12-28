#include "cann_llm_vm_tiling.h"
#include "register/op_def_registry.h"

#ifdef BEGIN_TILING_DATA_DEF

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    CannLlmVmTilingData tiling;
    uint32_t actElems = static_cast<uint32_t>(context->GetInputShape(0)->GetOriginShape().GetShapeSize());
    uint32_t kvElems = static_cast<uint32_t>(context->GetInputShape(1)->GetOriginShape().GetShapeSize());
    uint32_t wElems = static_cast<uint32_t>(context->GetInputShape(2)->GetOriginShape().GetShapeSize());
    uint32_t cmdElems = static_cast<uint32_t>(context->GetInputShape(10)->GetOriginShape().GetShapeSize());
    tiling.set_actBytes(actElems);
    tiling.set_kvBytes(kvElems);
    tiling.set_wBytes(wElems);
    tiling.set_cmdElems(cmdElems);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context) {
    *context->GetOutputShape(0) = *context->GetInputShape(10);
    gert::Shape* out = context->GetOutputShape(0);
    out->SetDimNum(4);
    out->SetDim(0, 1);
    out->SetDim(1, 1);
    out->SetDim(2, 1);
    out->SetDim(3, 16);
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}
} // namespace ge

#ifndef CANN_VM_TARGET_SOC
#define CANN_VM_TARGET_SOC "kirin9030"
#endif

namespace ops {
class CannLlmVm : public OpDef {
public:
    explicit CannLlmVm(const char* name) : OpDef(name) {
        this->Input("act_arena").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("kv_arena").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("w_bank0").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("w_bank1").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("w_bank2").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("w_bank3").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("w_bank4").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("w_bank5").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("w_bank6").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("w_bank7").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("cmd_buf").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Output("status").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig(CANN_VM_TARGET_SOC);
    }
};
OP_ADD(CannLlmVm);
} // namespace ops
#endif
