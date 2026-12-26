
#include "../op_kernel/spatial_net_fusion_tiling.h"
#include "register/op_def_registry.h"


namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{

  SpatialNetFusionTilingData *tiling = context->GetTilingData<SpatialNetFusionTilingData>();
  if(!tiling) return ge::GRAPH_FAILED;
  auto b=context->GetInputShape(0)->GetStorageShape().GetDim(0);
  if(b<1 || b>160) return ge::GRAPH_FAILED;
  const int dims[58][4]={
    {4,2,2,257},
    {4,2,2,257},
    {4,2,2,257},
    {4,2,2,257},
    {4,128,1,1},
    {4,48,4,128},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {4,48,4,128},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {4,1,1,257},
    {4,1,1,257},
    {4,1,1,257},
    {4,1,1,257},
    {4,48,4,128},
    {4,48,4,128},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {3,128,96},
    {4,48,2,256}
  };
  for(int i=0;i<58;i++){
    auto &x=context->GetInputShape(i)->GetStorageShape();
    if(x.GetDimNum()!=dims[i][0] || x.GetDim(0)!=b) return ge::GRAPH_FAILED;
    for(int j=1;j<dims[i][0];j++) if(x.GetDim(j)!=dims[i][j]) return ge::GRAPH_FAILED;
  }
  auto &p=context->GetInputShape(58)->GetStorageShape();
  if(p.GetDimNum()!=1 || p.GetDim(0)!=4353840) return ge::GRAPH_FAILED;
  tiling->size=b;
  context->SetBlockDim(8);
  context->GetWorkspaceSizes(1)[0]=8*1689920*4+16777216;
  return ge::GRAPH_SUCCESS;
}
}
namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context){
    auto y=context->GetOutputShape(0);
    *y=*context->GetInputShape(0);
    if(y->GetDimNum()!=4) return GRAPH_FAILED;
    y->SetDim(3,256);
    for(int i=1;i<54;i++) *context->GetOutputShape(i)=*context->GetInputShape(i+4);
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context){
    for(int i=0;i<54;i++) context->SetOutputDataType(i,ge::DT_FLOAT);
    return GRAPH_SUCCESS;
}
}
namespace ops {
class SpatialNetFusion : public OpDef {
public:
    explicit SpatialNetFusion(const char* name) : OpDef(name){
        for(int i=0;i<58;i++)
            this->Input(("in"+std::to_string(i)).c_str()).ParamType(REQUIRED)
              .DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("plan").ParamType(REQUIRED).DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        for(int i=0;i<54;i++)
            this->Output(("out"+std::to_string(i)).c_str()).ParamType(REQUIRED)
              .DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend310p");

    }
};

OP_ADD(SpatialNetFusion);
}
