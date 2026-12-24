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
int main(int argc,char **argv){
 if(argc<3){fprintf(stderr,"usage: %s refs weights [endpoints...]\n",argv[0]);return 2;}
 CK(aclInit(nullptr));CK(aclrtSetDevice(0));aclrtStream st;CK(aclrtCreateStream(&st));
 uint8_t *p[114];int n[114];
 for(int i=0;i<58;i++)n[i]=i<4?1028:i==4?128:i>=27&&i<=30?257:i==5||i==18||i==31||i==32||i==57?24576:12288;
 n[58]=0;n[59]=1024;for(int i=60;i<113;i++)n[i]=n[i-55];n[113]=0;
 for(int i=0;i<114;i++){
   size_t len=i==58?13901888:i==113?8*1689920*4:512*n[i];
   CK(aclrtMalloc((void**)&p[i],len,ACL_MEM_MALLOC_HUGE_FIRST));
   if(i==58){
     auto w=load(argv[2],len/4);
     CK(aclrtMemcpy(p[i],len,w.data(),len,ACL_MEMCPY_HOST_TO_DEVICE));
   }
   if(i>=5&&i<58){
     A initial(128*n[i]);if(n[i]==257)for(int k=0;k<128*257;k++)initial[k]=.001-.0009*(k%257)/256.;
     CK(aclrtMemcpy(p[i],len,initial.data(),len,ACL_MEMCPY_HOST_TO_DEVICE));
   }
 }
 float *pins[6]; for(int i=0;i<6;i++)CK(aclrtMallocHost((void**)&pins[i],512*n[i==5?59:i]));
 A req[3][5],ref[3];
 for(int j=0;j<3;j++){
  auto dir=std::string(argv[1])+(j==0?"/":j==1?"/1/":"/2/");
  auto x=load(dir+"x.bin",128*4352);ref[j]=load(dir+"y.bin",128*1024);
  for(int i=0;i<5;i++){
   req[j][i].resize(128*n[i]);
   for(int r=0;r<128;r++)for(int k=0;k<n[i];k++)
    req[j][i][r*n[i]+k]=x[r*4352+(i==4?4224+k:i*1056+k/257*264+k%257)];
  }
 }
 // The caller consumes each published audio view before submitting the next batch.
 std::atomic<const float*> delivered[128];
 const float *requests[3][128][5];
 for(int j=0;j<3;j++)for(int r=0;r<128;r++)for(int i=0;i<5;i++)requests[j][r][i]=req[j][i].data()+r*n[i];
 int split[130]={0,8,128};int parts=2;
 if(argc>3){parts=argc-3;if(parts>16||atoi(argv[argc-1])!=128)return 5;for(int i=1;i<=parts;i++)split[i]=atoi(argv[i+2]);}
 constexpr int N=1000; double times[N];
 for(int it=0;it<N+8;it++){
  int j=it%3;
  auto t=std::chrono::steady_clock::now();
  auto submitted=t,queued=t;
  for(int part=0;part<parts;part++){
    int start=split[part],count=split[part+1]-start;
    if(count<=0||count%8||count>128-start)return 5;aclrtStream q=st;
    uint8_t* a[114];for(int i=0;i<113;i++)a[i]=p[i]+size_t(4)*start*n[i];
    a[113]=p[113];
    for(int i=0;i<5;i++){
      for(int r=start;r<start+count;r++)memcpy(pins[i]+r*n[i],requests[j][r][i],4*n[i]);
      CK(aclrtMemcpy(a[i],4*count*n[i],pins[i]+start*n[i],4*count*n[i],ACL_MEMCPY_HOST_TO_DEVICE));
    }
    launch(q,a,count);if(!part)submitted=std::chrono::steady_clock::now();
  }
  queued=std::chrono::steady_clock::now();
  // Sleep for most of the measured device work, then poll for at most 1.8 ms.
  auto wake=t+std::chrono::microseconds(17900);
  auto limit=t+std::chrono::microseconds(19700);
  std::this_thread::sleep_until(wake);
  auto awake=std::chrono::steady_clock::now();
  aclrtStreamStatus status=ACL_STREAM_STATUS_NOT_READY;
  do{CK(aclrtStreamQuery(st,&status));}while(status==ACL_STREAM_STATUS_NOT_READY&&std::chrono::steady_clock::now()<limit);
  if(status!=ACL_STREAM_STATUS_COMPLETE)CK(aclrtSynchronizeStream(st));
  auto done=std::chrono::steady_clock::now();
  CK(aclrtMemcpy(pins[5],512*1024,p[59],512*1024,ACL_MEMCPY_DEVICE_TO_HOST));
  for(int r=0;r<128;r++)delivered[r].store(pins[5]+r*1024,std::memory_order_release);
  for(int i=5;i<58;i++)std::swap(p[i],p[i+55]);
  double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
  if(it>=8){
    times[it-8]=ms;
    auto stamp=[&](auto u){return std::chrono::duration<double,std::milli>(u-t).count();};
    if(ms>19.5 || it%100==10)printf("trace %d %.4f %.4f %.4f %.4f %.4f\n",it,stamp(submitted),stamp(queued),stamp(awake),stamp(done),ms);
  }
  if(it<3){
    auto file=std::string(argv[1])+(it==0?"/":it==1?"/1/":"/2/")+"next.bin";
    FILE *gold=fopen(file.c_str(),"rb");if(!gold)return 2;
    double smse=0,scos=1;int off=0;
    for(int i=5;i<58;i++){
      int len=n[i];A state(128*len),target(len);
      CK(aclrtMemcpy(state.data(),512*len,p[i],512*len,ACL_MEMCPY_DEVICE_TO_HOST));
      for(int r=0;r<128;r++){
        if(fseek(gold,4L*(r*664608+off),SEEK_SET)||fread(target.data(),4,len,gold)!=len)return 2;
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
    fclose(gold);if(off!=664608)return 7;
    printf("states %d mse %.10g cos %.12g\n",it,smse,scos);
    double worst=0,minCos=1;
    for(int r=0;r<128;r++){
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
 std::sort(times,times+N);
 printf("median %.4f p95 %.4f p99 %.4f max %.4f pass %ld/%d\n",times[N/2-1],times[95*N/100-1],times[99*N/100-1],times[N-1],std::upper_bound(times,times+N,19.5)-times,N);
 for(auto x:pins)aclrtFreeHost(x);for(auto x:p)aclrtFree(x);aclrtDestroyStream(st);aclrtResetDevice(0);aclFinalize();
}
