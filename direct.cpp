#include <atomic>
#include <thread>
#include <cstring>
#include <string>
#include <chrono>
#include <algorithm>
#include <cstdio>
#include <vector>
#include <cmath>
#include <acl/acl.h>
#define CK(x) do{int rc=(x);if(rc){printf("line %d rc %d\n",__LINE__,rc);exit(1);}}while(0)
extern "C" void launch(void*,uint8_t**,int);
using A=std::vector<float>;
A load(std::string path,size_t n){
 A data(n);auto f=fopen(path.c_str(),"rb");if(!f||fread(data.data(),4,n,f)!=n)exit(2);fclose(f);return data;
}
constexpr int B = BATCH_SIZE;
int main(int argc,char **argv){

 if(argc<3){fprintf(stderr,"usage: %s refs128 refs128 [endpoints...]\n",argv[0]);return 2;}
 CK(aclInit(nullptr));CK(aclrtSetDevice(0));aclrtStream st;CK(aclrtCreateStream(&st));
 uint8_t *p[114];int n[114];
 for(int i=0;i<58;i++)n[i]=i<4?1028:i==4?128:i>=27&&i<=30?257:i==5||i==18||i==31||i==32||i==57?24576:12288;
 n[58]=0;n[59]=1024;for(int i=60;i<113;i++)n[i]=n[i-55];n[113]=0;
 for(int i=0;i<114;i++){
   size_t len=i==58?17415360:i==113?8*1689920*4:4*B*n[i];
   CK(aclrtMalloc((void**)&p[i],len,ACL_MEM_MALLOC_HUGE_FIRST));
   if(i==58){
     auto w=load("plan.bin",len/4);
     CK(aclrtMemcpy(p[i],len,w.data(),len,ACL_MEMCPY_HOST_TO_DEVICE));
   }
   if(i>=5&&i<58){
     A initial(B*n[i]);if(n[i]==257)for(int k=0;k<B*257;k++)initial[k]=.001-.0009*(k%257)/256.;
     CK(aclrtMemcpy(p[i],len,initial.data(),len,ACL_MEMCPY_HOST_TO_DEVICE));
   }
 }
 float *pins[6]; for(int i=0;i<6;i++)CK(aclrtMallocHost((void**)&pins[i],4*B*n[i==5?59:i]));
 A req[3][5],ref[3];
 for(int j=0;j<3;j++){
  auto dir=std::string(argv[1])+(j==0?"/":j==1?"/1/":"/2/");
  auto both=[&](std::string name,int len){auto first=load(dir+name,128*len);auto last=load(std::string(argv[2]) +dir.substr(strlen(argv[1]))+name,(B-128)*len);first.insert(first.end(),last.begin(),last.end());return first;};
  auto x=both("x.bin",4352);ref[j]=both("y.bin",1024);
  for(int i=0;i<5;i++){
   req[j][i].resize(B*n[i]);
   for(int r=0;r<B;r++)for(int k=0;k<n[i];k++)
    req[j][i][r*n[i]+k]=x[r*4352+(i==4?4224+k:i*1056+k/257*264+k%257)];
  }
 }
 // The caller consumes each published audio view before submitting the next batch.
 std::atomic<const float*> delivered[B];
 const float *requests[3][B][5];
 for(int j=0;j<3;j++)for(int r=0;r<B;r++)for(int i=0;i<5;i++)requests[j][r][i]=req[j][i].data()+r*n[i];
 int split[130]={0,8,88,B};int parts=3;
 if(argc>3){parts=argc-3;if(parts>16||atoi(argv[argc-1])!=B)return 5;for(int i=1;i<=parts;i++)split[i]=atoi(argv[i+2]);}
 const int N=getenv("WINDOWS")?atoi(getenv("WINDOWS")):1000;if(N<10)return 2; std::vector<double> raw(N);auto times=raw.data();
 for(int it=0;it<N+8;it++){
  int j=it%3;
  auto t=std::chrono::steady_clock::now();
  for(int part=0;part<parts;part++){
    int start=split[part],count=split[part+1]-start;
    if(count<=0||count%8||count>B-start)return 5;aclrtStream q=st;
    uint8_t* a[114];for(int i=0;i<113;i++)a[i]=p[i]+size_t(4)*start*n[i];
    a[113]=p[113];
    for(int i=0;i<5;i++){
      for(int r=start;r<start+count;r++)memcpy(pins[i]+r*n[i],requests[j][r][i],4*n[i]);
      CK(aclrtMemcpy(a[i],4*count*n[i],pins[i]+start*n[i],4*count*n[i],ACL_MEMCPY_HOST_TO_DEVICE));
    }
    launch(q,a,count);
  }
  // Sleep for most of the measured device work, then poll for at most 8.5 ms.
  auto wake=t+std::chrono::microseconds(16500);
  auto limit=t+std::chrono::microseconds(25000);
  std::this_thread::sleep_until(wake);
  aclrtStreamStatus status=ACL_STREAM_STATUS_NOT_READY;
  do{CK(aclrtStreamQuery(st,&status));}while(status==ACL_STREAM_STATUS_NOT_READY&&std::chrono::steady_clock::now()<limit);
  if(status!=ACL_STREAM_STATUS_COMPLETE)CK(aclrtSynchronizeStream(st));
  CK(aclrtMemcpy(pins[5],4*B*1024,p[59],4*B*1024,ACL_MEMCPY_DEVICE_TO_HOST));
  for(int r=0;r<B;r++)delivered[r].store(pins[5]+r*1024,std::memory_order_release);
  for(int i=5;i<58;i++)std::swap(p[i],p[i+55]);
  double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
  if(it>=8)times[it-8]=ms;
  if(it<3){
    if(!getenv("AUDIO_ONLY")){auto file=std::string(argv[1])+(it==0?"/":it==1?"/1/":"/2/")+"next.bin";
    FILE *gold=fopen(file.c_str(),"rb");if(!gold)return 2;
    auto other=std::string(argv[2])+file.substr(strlen(argv[1]));FILE* second=fopen(other.c_str(),"rb");if(!second)return 2;
    double smse=0,scos=1;int off=0;
    for(int i=5;i<58;i++){
      int len=n[i];A state(B*len),target(len);
      CK(aclrtMemcpy(state.data(),4*B*len,p[i],4*B*len,ACL_MEMCPY_DEVICE_TO_HOST));
      for(int r=0;r<B;r++){
        FILE* src=r<128?gold:second;if(fseek(src,4L*((r%128)*664608+off),SEEK_SET)||fread(target.data(),4,len,src)!=len)return 2;
        double xx=0,yy=0,xy=0,mse=0;
        for(int k=0;k<len;k++){
          double x=state[r*len+k],y=target[len==24576?(k%512)*48+k/512:k];
          xx+=x*x;yy+=y*y;xy+=x*y;mse+=(x-y)*(x-y);
        }
        double cos=xy/std::max(1e-30,sqrt(xx*yy));
        if(!(mse/len<1e-5&&cos>.99999)){printf("fail state %d lane %d mse %.10g cos %.12g\n",i,r,mse/len,cos);return 6;}
        smse=std::max(smse,mse/len);scos=std::min(scos,cos);
      }
      off+=len==257?264:len;
    }
    fclose(gold);fclose(second);if(off!=664608)return 7;
    printf("states %d mse %.10g cos %.12g\n",it,smse,scos);
    }double worst=0,minCos=1;
    for(int r=0;r<B;r++){
      double xx=0,yy=0,xy=0,mse=0;
      for(int k=r*1024;k<(r+1)*1024;k++){
         double a=delivered[r].load(std::memory_order_acquire)[k%1024],b=ref[j][k];xx+=a*a;yy+=b*b;xy+=a*b;mse+=(a-b)*(a-b);
      }
      if(!std::isfinite(mse)||xx*yy==0)return 4;
      worst=std::max(worst,mse/1024);minCos=std::min(minCos,xy/sqrt(xx*yy));
    }
    printf("step %d mse %.10g cos %.12g\n",j,worst,minCos);fflush(stdout);if(!(worst<1e-5&&minCos>.99999))return 3;

  }
 }
 for(double ms:raw)printf("sample %.6f\n",ms);std::sort(times,times+N);
 printf("median %.4f p95 %.4f p99 %.4f max %.4f pass %ld/%d\n",times[N/2-1],times[95*N/100-1],times[99*N/100-1],times[N-1],std::upper_bound(times,times+N,19.5)-times,N);
 for(auto x:pins)aclrtFreeHost(x);for(auto x:p)aclrtFree(x);aclrtDestroyStream(st);aclrtResetDevice(0);aclFinalize();
}
