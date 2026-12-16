#include <acl/acl.h>
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using Buffer = vector<float>;
using Launch = void(*)(void*,void*,void*,void*,void*,void*,void*,int,int);
#define ACL(call) do { auto rc=(call); if(rc!=ACL_SUCCESS) { auto msg=aclGetRecentErrMsg(); throw runtime_error(string(#call)+" "+to_string(rc)+" "+(msg?msg:"")); } } while(0)
static Buffer load(const string& path,int n){
    ifstream in(path,ios::binary|ios::ate);
    auto bytes=in.tellg();
    if(bytes<=0 || size_t(bytes)%(4ull*n)) throw runtime_error("Missing or misaligned "+path);
    Buffer res(size_t(bytes)/4);
    if(!in.seekg(0).read((char*)res.data(),bytes)) throw runtime_error(path);
    return res;
}
static bool check(const char* name,const Buffer& out,const Buffer& ref,int n) {
    double mse=0,cosine=1;
    int wm=0,wc=0;
    size_t k=out.size()/n;
    for(int i=0;i<n;++i){
        double err=0,a=0,b=0,c=0;
        for(size_t j=i*k;j<(i+1)*k;++j) {
            double x=out[j],y=ref[j];
            if(!isfinite(x)||!isfinite(y)) throw runtime_error(string(name)+" nonfinite at "+to_string(j));
            err+=(x-y)*(x-y); a+=x*x; b+=y*y; c+=x*y;
        }
        double sim=(a*b>0)? c/sqrt(a*b):double(a==b);
        if(err/k>mse){mse=err/k;wm=i;}
        if(sim<cosine){cosine=sim;wc=i;}
    }
    cout<<name<<" worst_mse="<<mse<<" user="<<wm<<" min_cos="<<cosine<<" user="<<wc<<endl;
    return mse<1e-5 && cosine>0.99999;
}

#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
struct Map {
    size_t length;
    const float *p;
    explicit Map(const string& file,size_t n):length(4*n){
        int fd=open(file.c_str(),O_RDONLY);
        if(fd<0||lseek(fd,0,SEEK_END)!=(off_t)length)throw runtime_error("Invalid file "+file);
        p=(const float*)mmap(nullptr,length,PROT_READ,MAP_PRIVATE,fd,0);
        close(fd);
        if(p==MAP_FAILED)throw runtime_error("mmap "+file);
        madvise((void*)p,length,MADV_SEQUENTIAL);
    }
    Map(const Map&)=delete;
    ~Map(){munmap((void*)p,length);}
};
struct Resources {
    vector<void*> dev,host;
    vector<aclrtStream> queues;
    bool initialized=false,selected=false;
    void* alloc(size_t bytes,bool pinned=false) {
        if(!bytes)return nullptr;
        void* p=nullptr;
        if(pinned) ACL(aclrtMallocHost(&p,bytes));
        else ACL(aclrtMalloc(&p,bytes,ACL_MEM_MALLOC_NORMAL_ONLY));
        (pinned?host:dev).push_back(p);
        return p;
    }
    ~Resources(){
        for(auto q:queues){aclrtSynchronizeStream(q);aclrtDestroyStream(q);}
        for(auto p:host)aclrtFreeHost(p);
        for(auto p:dev)aclrtFree(p);
        if(selected)aclrtResetDevice(0);
        if(initialized)aclFinalize();
    }
};
struct Batch{
    size_t start,n;
    void *in,*out,*state,*next,*hin,*hout;
};
int main(int argc,char**argv) try {
    if(argc<3){cerr<<"bench DATA N [micro=N] [streams=1] [blocks=8] [scratch_bytes_per_stream=0] [rounds=20] [warmup=3] [so=./mega.so]\n";return 1;}
    auto param=[&](int i,int d){return argc>i?stoi(argv[i]):d;};
    string dir=string(argv[1])+"/";
    int n=param(2,0),m=param(3,n),ns=param(4,1),blocks=param(5,8),rounds=param(7,20),warmup=param(8,3);
    size_t scratch=argc>6?stoull(argv[6]):0;
    if(min({n,m,ns,blocks,rounds})<=0||warmup<0)throw runtime_error("Invalid dimensions");
    m=min(n,m); ns=min(ns,1+(n-1)/m);

    constexpr size_t ix=4352,iy=1024,is=664608,ds=is+135168;
    auto x=load(dir+"x.bin",n),y=load(dir+"y.bin",n),w=load(dir+"w.bin",1);
    int hdr[8];
    if(w.size()<8)throw runtime_error("Short plan");
    memcpy(hdr,w.data(),sizeof(hdr));
    if(hdr[7]!=1206||hdr[0]<=0||hdr[1]!=278||hdr[2]!=ix||hdr[3]!=is||hdr[4]!=iy||
       hdr[5]!=8+8*hdr[1]||hdr[6]!=1||w.size()<=size_t(hdr[5]))
        throw runtime_error("Incompatible plan. Regenerate with pack.py and lower.py");
    size_t required=size_t(hdr[0])*4*blocks;
    if(!scratch)scratch=required;
    if(scratch<required)throw runtime_error("Insufficient device scratch");
    if(x.size()!=ix*n||y.size()!=iy*n)throw runtime_error("Invalid input/output shape");
    Buffer output(y.size()),state(is),init(is);
    if(n!=128||m!=32)throw runtime_error("pilot requires 128 users and batch 32");
    if(argc<10)throw runtime_error("Missing variants");
    vector<Launch> variants;
    for(int a=9;a<argc;a++){
        auto lib=dlopen(argv[a],RTLD_NOW|RTLD_LOCAL);
        if(!lib)throw runtime_error(dlerror());
        auto fn=(Launch)dlsym(lib,"launch");
        if(!fn)throw runtime_error(dlerror());
        variants.push_back(fn);
    }
    Launch launch=variants[0];
    auto transform=[&](const float* src,float* dst,bool inverse){
        copy(src,src+is,dst);
        int plan[2232];memcpy(plan,w.data(),sizeof(plan));
        for(int op=0;op<hdr[1];++op){
            const int* p=plan+8+8*op;
            if(p[0]!=22||(p[5]>>26)!=2)continue;
            for(int j=5;j<7;j++){
                int off=p[j]-(2<<26);
                if(off<0||off+12288>is)throw runtime_error("bad NZ state");
                for(int k=0;k<12288;k++){
                    int nz=k%16+(k/16%6)*2048+k/96*16;
                    dst[off+(inverse?k:nz)]=src[off+(inverse?nz:k)];
                }
            }
        }
    };
    Resources mem;
    ACL(aclInit(nullptr));mem.initialized=true;
    ACL(aclrtSetDevice(0));mem.selected=true;
    auto weights=mem.alloc(w.size()*4);
    ACL(aclrtMemcpy(weights,4*w.size(),w.data(),4*w.size(),ACL_MEMCPY_HOST_TO_DEVICE));
    vector<void*> ws;
    for(int i=0;i<ns;++i){
        aclrtStream q;
        ACL(aclrtCreateStream(&q));
        mem.queues.push_back(q);
        ws.push_back(mem.alloc(scratch));
    }
    vector<Batch> batches;
    {
    Map s(dir+"s.bin",n*is);


    for(size_t start=0;start<size_t(n);start+=m){
        size_t len=min(size_t(m),n-start);
        batches.push_back({start,len,mem.alloc(ix*4*len),mem.alloc(iy*4*len),mem.alloc(ds*4*len),
                           mem.alloc(ds*4*len),mem.alloc(ix*4*len,true),mem.alloc(iy*4*len,true)});
        for(size_t j=0;j<len;j++){
            transform(s.p+is*(start+j),init.data(),false);
            vector<__fp16> shadow(22*12288);
            int plan[2232];memcpy(plan,w.data(),sizeof(plan));
            size_t off=0;
            for(int g=0;g<278;g++){
                int* op=plan+8+8*g;
                if(op[0]!=22 || (op[5]>>26)!=2)continue;
                if(off+12288>shadow.size())throw runtime_error("bad h count");
                for(int a=0;a<12288;a++)shadow[off++]=init[(op[5]&0x3ffffff)+a];
            }
            if(off!=shadow.size())throw runtime_error("h count");
            ACL(aclrtMemcpy((float*)batches.back().state+j*ds+is,shadow.size()*2,shadow.data(),shadow.size()*2,ACL_MEMCPY_HOST_TO_DEVICE));
            ACL(aclrtMemcpy((float*)batches.back().state+j*ds,is*4,init.data(),is*4,ACL_MEMCPY_HOST_TO_DEVICE));
        }
    }
    }
    auto run=[&](){
        auto begin=chrono::steady_clock::now();
        size_t j=0;
        for(auto& b:batches){
            auto q=mem.queues[j];
            for(size_t u=0;u<b.n;++u)
                memcpy((float*)b.hin+ix*u,x.data()+ix*(b.start+u),4*ix);
            ACL(aclrtMemcpyAsync(b.in,ix*4*b.n,b.hin,ix*4*b.n,ACL_MEMCPY_HOST_TO_DEVICE,q));
            launch(q,b.in,b.state,weights,b.out,b.next,ws[j],int(b.n),blocks);
            ACL(aclrtMemcpyAsync(b.hout,iy*4*b.n,b.out,iy*4*b.n,ACL_MEMCPY_DEVICE_TO_HOST,q));
            j=(j+1)%ns;
        }
        for(auto q:mem.queues)ACL(aclrtSynchronizeStream(q));
        for(auto& b:batches){
            for(size_t u=0;u<b.n;++u)
                memcpy(output.data()+iy*(b.start+u),(float*)b.hout+iy*u,4*iy);
            swap(b.state,b.next);
        }
        return chrono::duration<double,milli>(chrono::steady_clock::now()-begin).count();
    };
    auto snapshot=mem.alloc(n*ds*4);
    for(auto& b:batches)
        ACL(aclrtMemcpy((float*)snapshot+ds*b.start,ds*4*b.n,b.state,ds*4*b.n,ACL_MEMCPY_DEVICE_TO_DEVICE));
    auto bench=[&]()->int{
    cout.precision(12);
    cout<<"N="<<n<<" micro="<<m<<" streams="<<ns<<" blocks="<<blocks<<" scratch="<<scratch
        <<" rounds="<<rounds<<" warmup="<<warmup;
    double first=run();cout<<" first_ms="<<first<<endl;
    bool cold_limit=first>19.5;
    // Optional subsequent frames in DATA/1, DATA/2, ... use actual device states.
    const int frames=getenv("CHECK_FRAMES")?stoi(getenv("CHECK_FRAMES")):1;
    if(frames<=0)throw runtime_error("CHECK_FRAMES must be positive");
    for(int frame=0;frame<frames;++frame){
        if(frame){
            const auto sub=dir+to_string(frame)+"/";
            x=load(sub+"x.bin",n); y=load(sub+"y.bin",n);
            if(x.size()!=n*ix||y.size()!=n*iy)throw runtime_error("Invalid frame size");
            double elapsed=run();cold_limit|=elapsed>19.5;cout<<"frame="<<frame<<" ms="<<elapsed<<endl;
        }

        bool ok=check("output",output,y,n);
        string sub=frame?dir+to_string(frame)+"/":dir;
        Map next(sub+"next.bin",is*n);
        ofstream dump;
        if(getenv("DUMP_RESULTS")){
            auto save=[&](string name,const Buffer& data){
                ofstream f(dir+name+to_string(frame)+".bin",ios::binary);
                if(!f.write((const char*)data.data(),data.size()*4))throw runtime_error("dump error");
            };
            if(getenv("DEBUG_WS")){
                ofstream f(dir+"ws_"+to_string(frame)+".bin",ios::binary);
                Buffer tmp(1<<18);
                for(size_t i=0;i<scratch;i+=tmp.size()*4){
                    size_t len=min(scratch-i,tmp.size()*4);
                    ACL(aclrtMemcpy(tmp.data(),len,(char*)ws[0]+i,len,ACL_MEMCPY_DEVICE_TO_HOST));
                    if(!f.write((const char*)tmp.data(),len))throw runtime_error("ws dump");
                }
            }
            save("measured_y_",output);
            dump.open(dir+"measured_next_"+to_string(frame)+".bin",ios::binary);
            if(!dump)throw runtime_error("open dump");
        }
        double worst=0,lowest=1;
        size_t wm=0,wc=0;
        for(auto& b:batches) for(size_t j=0;j<b.n;++j){
            size_t u=b.start+j;
            if(n==128 && (u%16!=u/16))continue;
            ACL(aclrtMemcpy(state.data(),4*is,(float*)b.state+j*ds,4*is,ACL_MEMCPY_DEVICE_TO_HOST));
            transform(state.data(),init.data(),true);state.swap(init);
            if(dump.is_open()&&!dump.write((const char*)state.data(),4*is))throw runtime_error("dump error");
            // Compare each of the 53 state tensors separately. Skip padding in running normalization.
            size_t off=0;
            for(int t=0;t<53;++t){
                size_t width=(t>=22&&t<26)?257:(t==0||t==13||t==26||t==27||t==52)?24576:12288;
                double a=0,b2=0,c=0,e=0;
                for(size_t k=off;k<off+width;++k){
                    double g=next.p[u*is+k],v=state[k];
                    if(!isfinite(g)||!isfinite(v))throw runtime_error("nonfinite state");
                    a+=g*g;b2+=v*v;c+=v*g;e+=(v-g)*(v-g);
                }
                double sim=(a*b2>0)?c/sqrt(a*b2):double(a==b2);
                if(e/width>worst){worst=e/width;wm=u*53+t;}
                if(sim<lowest){lowest=sim;wc=u*53+t;}
                off+=width==257?264:width;
            }
            if(off!=is)throw runtime_error("state size");
        }
        cout<<"state worst_mse="<<worst<<" user="<<wm/53<<" field="<<wm%53
            <<" min_cos="<<lowest<<" user="<<wc/53<<" field="<<wc%53<<endl;
        ok=ok && worst<1e-5 && lowest>0.99999;
        if(!ok)return 2;
    }
    for(int i=0;i<warmup;++i)run();
    vector<double> times(rounds);
    for(auto& t:times){
        t=run();
        for(float v:output)if(!isfinite(v))throw runtime_error("nonfinite streaming output");
    }
    if(const char* path=getenv("LATENCY_CSV")){
        ofstream f(path);f.precision(12);
        f<<"round,latency_ms\n";
        for(size_t i=0;i<times.size();++i)f<<i<<","<<times[i]<<"\n";
        if(!f)throw runtime_error("Failed to write latency CSV");
    }
    sort(times.begin(),times.end());
    auto p=[&](double q){return times[size_t(ceil(q*rounds))-1];};
    int missed=times.end()-upper_bound(times.begin(),times.end(),19.5);
    cout<<"ms avg="<<accumulate(times.begin(),times.end(),0.)/rounds<<" p50="<<p(.50)
        <<" p95="<<p(.95)<<" p99="<<p(.99)<<" max="<<times.back()<<" over19.5="<<missed<<endl;
    return (missed||cold_limit)?3:0;
    };
    int code=0;
    const auto x0=x,y0=y;
    for(int a=9;a<argc;++a){
        x=x0;y=y0;
        for(auto& b:batches)
            ACL(aclrtMemcpy(b.state,ds*4*b.n,(float*)snapshot+ds*b.start,ds*4*b.n,ACL_MEMCPY_DEVICE_TO_DEVICE));
        launch=variants.at(a-9);
        cout<<"variant "<<argv[a]<<endl;
        int rc=0;
        cout<<"output_users=all state_users=0,17,34,51,68,85,102,119"<<endl;
        try {rc=bench();} catch(const exception& ex){
            if(string(ex.what()).find("output nonfinite")!=0)throw;
            cout<<ex.what()<<endl;rc=2;
        }
        cout<<"exit "<<rc<<endl;
        if(rc==2)code=2;
    }
    return code;
} catch(const exception& ex){cerr<<ex.what()<<endl;return 1;}
