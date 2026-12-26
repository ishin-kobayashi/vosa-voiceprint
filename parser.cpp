#include "include/registry/node_parser_registry.h"
#include "include/infer/custom.h"
#include "include/kernel_interface.h"
#include "include/registry/register_kernel_interface.h"
using namespace mindspore;
using converter::kFmkTypeOnnx;
using V=std::vector<MSTensor>;
class Parser : public converter::NodeParser {
 public:
 ops::BaseOperatorPtr Parse(const onnx::GraphProto&,const onnx::NodeProto&) override{
   auto op=api::MakeShared<ops::Custom>();
   op->Init("SpatialNetFusion",{});
   op->AddAttr("reg_op_name",api::MakeValue(std::string("SpatialNetFusion")));
   op->AddAttr("input_names",api::MakeValue(std::vector<std::string>{"in0","in1","in2","in3","in4","in5","in6","in7","in8","in9","in10","in11","in12","in13","in14","in15","in16","in17","in18","in19","in20","in21","in22","in23","in24","in25","in26","in27","in28","in29","in30","in31","in32","in33","in34","in35","in36","in37","in38","in39","in40","in41","in42","in43","in44","in45","in46","in47","in48","in49","in50","in51","in52","in53","in54","in55","in56","in57","plan"}));
   op->AddAttr("output_names",api::MakeValue(std::vector<std::string>{"out0","out1","out2","out3","out4","out5","out6","out7","out8","out9","out10","out11","out12","out13","out14","out15","out16","out17","out18","out19","out20","out21","out22","out23","out24","out25","out26","out27","out28","out29","out30","out31","out32","out33","out34","out35","out36","out37","out38","out39","out40","out41","out42","out43","out44","out45","out46","out47","out48","out49","out50","out51","out52","out53"}));
   return op;
 }
};
REG_NODE_PARSER(kFmkTypeOnnx,SpatialNetFusion,std::make_shared<Parser>())
class Shape:public kernel::KernelInterface{
 public: Status Infer(V*in,V*out,const schema::Primitive*) override {
 if(in->size()!=59||out->size()!=54)return kLiteError;
 for(int i=0;i<out->size();i++){
   auto &y=out->at(i);
   if(i)y.SetShape(in->at(i+4).Shape());
   else y.SetShape({in->at(0).Shape()[0],2,2,256});
   y.SetDataType(in->at(1).DataType());
 }
 return kSuccess;}
};


auto make_shape(){return std::make_shared<Shape>();}
REGISTER_CUSTOM_KERNEL_INTERFACE(VoiceProvider,SpatialNetFusion,make_shape)
