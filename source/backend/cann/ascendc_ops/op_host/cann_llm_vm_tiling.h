#include "register/tilingdata_base.h"

#ifdef BEGIN_TILING_DATA_DEF
namespace optiling {
BEGIN_TILING_DATA_DEF(CannLlmVmTilingData)
TILING_DATA_FIELD_DEF(uint32_t, actBytes);
TILING_DATA_FIELD_DEF(uint32_t, kvBytes);
TILING_DATA_FIELD_DEF(uint32_t, wBytes);
TILING_DATA_FIELD_DEF(uint32_t, cmdElems);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(CannLlmVm, CannLlmVmTilingData)
} // namespace optiling
#endif
