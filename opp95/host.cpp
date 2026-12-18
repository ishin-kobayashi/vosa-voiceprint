
#include "../op_kernel/vosa_real95_tiling.h"
#include "register/op_def_registry.h"


namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{

  VosaReal95TilingData *tiling = context->GetTilingData<VosaReal95TilingData>();
  auto &x=context->GetInputShape(0)->GetStorageShape();
  auto &h=context->GetInputShape(1)->GetStorageShape();
  auto &p=context->GetInputShape(2)->GetStorageShape();
  if (!tiling || x.GetDimNum()!=2 || x.GetDim(0)<1 || x.GetDim(0)>128 ||
      x.GetDim(1)!=4352 || h.GetDimNum()!=2 || h.GetDim(0)!=x.GetDim(0) ||
      h.GetDim(1)!=799776 || p.GetDimNum()!=1 || p.GetDim(0)!=3475472)
      return ge::GRAPH_FAILED;
  tiling->size=x.GetDim(0);
  context->SetBlockDim(8);
  size_t *currentWorkspace = context->GetWorkspaceSizes(1);
  currentWorkspace[0] = 2752512 + 16777216;
  return ge::GRAPH_SUCCESS;
}
}


namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x1_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *x1_shape;
    if (y_shape->GetDimNum()!=2) return GRAPH_FAILED;
    y_shape->SetDim(1,1024);
    *context->GetOutputShape(1)=*context->GetInputShape(1);
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    context->SetOutputDataType(1, inputDataType);
    return ge::GRAPH_SUCCESS;
}
}


namespace ops {
class VosaReal95 : public OpDef {
public:
    explicit VosaReal95(const char* name) : OpDef(name)
    {
        this->Input("frames")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("history")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("plan")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("audio")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("updated")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend310p");

    }
};

OP_ADD(VosaReal95);
}
