#include "spatial_net_fusion_tiling.h"
#include "kernel_operator.h"
using namespace AscendC;
using G=GlobalTensor<float>;
using L=LocalTensor<float>;
#define SYNC PipeBarrier<PIPE_ALL>()
#define V PipeBarrier<PIPE_V>()
#define AI __aicore__ inline
struct Engine {bool cheapA=false,cheapB=false;
    bool sharedSlope=false;
    float slope=0.f;
    bool take=false,keep=false;
    int pieces=0;int swapA=0;int mulkind=0,mula=0,mulb=0;int feed=0,leak=0;
    L buf{TPosition::VECCALC,0,64512};
    __gm__ float* base[6];
    AI G ptr(int a){
        G t;t.SetGlobalBuffer(base[a>>26]+(a&0x3ffffff));return t;
    }
    template<int groups> AI void spread(L target,L input){
    uint64_t src[16],dst[16];
    #pragma unroll
    for(int j=0;j<16;j++){
      src[j]=(uint64_t)input.GetPhyAddr()+4*((j/8)*groups*4);
      dst[j]=(uint64_t)target.GetPhyAddr()+4*((j/2)*8+(j%2)*groups*32);
    }
    TransDataTo5HD<float>(dst,src,{false,false,groups/2,8,1});
  }
  AI void across(G z,G x,G gamma,G beta){
        L a=buf,t=buf[12288],s=buf[24576],b=buf[31000],c=buf[32000],bc=buf[33000];
        DataCopy(b,gamma,256);DataCopy(c,beta,256);SYNC;
        Mul(a,a,a,12288);V;
        for(int phase=0;phase<2;phase++){
            if(phase){Mul(t,a,a,12288);V;}
            L v=phase?t:a;
            Add(s,v,v[6144],6144);V;
            for(int n=3072;n>=48;n/=2){Add(s,s,s[n],n);V;}
            Muls(s,s,1.f/256,48);V;
            if(phase){
                Adds(s,s,1.e-5f,48);V;Sqrt(s,s,48);Duplicate(t,1.f,48);V;Div(s,t,s,48);V;
            }
            for(int j=0;j<12288;j+=6144){
                if(phase)Mul(a[j],a[j],s,48,128,{1,1,1,6,6,0});
                else Sub(a[j],a[j],s,48,128,{1,1,1,6,6,0});
            }
            V;
        }
        spread<32>(bc,b);spread<32>(bc[2048],c);V;
        for(int j=0;j<2;j++)Mul(a[j*6144],a[j*6144],bc[j*1024],48,128,{1,1,0,6,6,1});V;
        for(int j=0;j<2;j++)Add(a[j*6144],a[j*6144],bc[2048+j*1024],48,128,{1,1,0,6,6,1});SYNC;
        V;
    }
    AI void row(G z,G x,G w,G bias,int code,int m,int n){
        L a=buf,b=buf[12664],c=buf[25280],t=buf[37632],u=buf[50176],s=buf[63360];
        if(code==16&&m==48&&n==64){
            a=buf[33000];V;
            WholeReduceMax<float>(s,a,64,48,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);V;
            spread<6>(u,s);V;
            Sub(a,a,u,64,48,{1,1,0,8,8,1});V;
            Exp(a,a,3072);V;
            BlockReduceSum<float>(t,a,48,64,1,1,8);V;BlockReduceSum<float>(s,t,6,64,1,1,8);V;Duplicate(t,1.f,48);V;Div(s,t,s,48);V;
            spread<6>(u,s);V;
            Mul(a,a,u,64,48,{1,1,0,8,8,1});SYNC;
            return;
        }
        if(code==2&&n==256&&m==48){
            DataCopy(a,x,12288);DataCopy(b,w,256);DataCopy(c,bias,256);SYNC;
            for(int phase=0;phase<2;++phase){
                if(phase){Mul(t,a,a,12288);V;}
                L v=phase?t:a;
                Add(u,v,v[64],64,48,{1,1,1,8,32,32});
                Add(u[3072],v[128],v[192],64,48,{1,1,1,8,32,32});V;
                Add(u,u,u[3072],3072);V;
                BlockReduceSum<float>(u[7168],u,48,64,1,1,8);V;BlockReduceSum<float>(u[8192],u[7168],6,64,1,1,8);V;
                Muls(u,u[8192],1.0f,48);
                V;Muls(u,u,1.0f/256,48);V;
                if(phase){Adds(u,u,1.e-5f,48);V;Sqrt(u,u,48);V;Duplicate(t,1.f,48);V;Div(u,t,u,48);V;}
                spread<6>(s,u);V;
                for(int j=0;j<256;j+=64){
                    if(phase)Mul(a[j],a[j],s,64,48,{1,1,0,32,32,1});
                    else Sub(a[j],a[j],s,64,48,{1,1,0,32,32,1});
                }
                V;
            }
            for(int j=0;j<256;j+=64)Mul(a[j],a[j],b[j],64,48,{1,1,1,32,32,0});V;
            for(int j=0;j<256;j+=64)Add(a[j],a[j],c[j],64,48,{1,1,1,32,32,0});SYNC;
            DataCopy(z,a,12288);SYNC;return;
        }
        if(code==2){
            if(!mulkind){DataCopy(a,x,n);SetFlag<HardEvent::MTE2_V>(EVENT_ID1);}
            DataCopy(b,w,n);DataCopy(c,bias,n);SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        }
        for(int j=0;j<m;j++){
            if(mulkind==4){t=buf[50176];u=buf[62528];V;}else if(mulkind==3){a=buf[37760];t=buf;}else if(mulkind){
                if(mulkind==1){
                    u=buf[62528];L gate=buf[49920];

                    V;Mul(a,gate,t,12288);
                    V;Sub(gate,t,a,12288);V;SetFlag<HardEvent::V_MTE3>(EVENT_ID1);WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                    DataCopy(x,a,12288);SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                }else{
                    a=buf[49920];u=buf[62528];V;
                }
            }else if(code==2){WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);}else{DataCopy(a,x[j*n],n);SYNC;}
            if(code==2){
                BlockReduceSum<float>(u,a[0],192,64,1,1,8);V;BlockReduceSum<float>(t,u,24,64,1,1,8);V;BlockReduceSum<float>(u,t,3,64,1,1,8);V;WholeReduceSum<float>(s,u,24,1,1,1,1);V;
                Muls(s,s,-1.0f/n,8);V;Brcb(u,s,1,{1,8});V;if(mulkind==1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);Add(a,a,u,64,192,{1,1,0,8,8,0});V;
                Mul(t,a,a,n);V;

                BlockReduceSum<float>(u,t[0],192,64,1,1,8);V;BlockReduceSum<float>(b[12304],u,24,64,1,1,8);V;BlockReduceSum<float>(u,b[12304],3,64,1,1,8);V;WholeReduceSum<float>(s,u,24,1,1,1,1);V;
                Adds(s,s,12288.e-5f,8);V;Sqrt(s,s,8);Duplicate(t,110.85125168440814f,8);V;Div(s,t,s,8);V;Brcb(u,s,1,{1,8});V;Mul(a,a,u,64,192,{1,1,0,8,8,0});V;WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);Mul(a,a,b,n);V;if(mulkind==3||mulkind==2)Add(buf,a,c,n);else Add(a,a,c,n);V;
            }else{
                ReduceMax<float>(s,a,u,n,false);V;Muls(s,s,-1.0f,8);SYNC;
                Adds(a,a,s.GetValue(0),n);V;Exp(a,a,n);V;
                ReduceSum<float>(s,a,u,n);SYNC;Duplicate(t,s.GetValue(0),n);V;
                Div(a,a,t,n);V;
            }
            if(mulkind==2){a=buf;
                LocalTensor<half> cache(TPosition::A1,196608,13056);
                auto pad=buf[16000].ReinterpretCast<half>();
                Duplicate(pad,(half)0,48);Duplicate(pad[12336],(half)0,48);
                Cast(pad[48],a,RoundMode::CAST_NONE,12288);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID3);WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
                for(int col=0;col<3;col++)DataCopy(cache[col*4352],pad[col*16],DataCopyParams{258,1,2,0});
                SYNC;
            }else{SYNC;if(!feed){DataCopy(z[j*n],a,n);SYNC;}}
        }
    }
    #include "dynamic.h"
    G pref,prefB;
    #include "lstm.h"
    #include "fconv.h"
    #include "band.h"
    #include "front.h"
    AI void run(int code,G z,G x,G y,int m,int k,int n,int p,int idx){
        if(code==21){fconv(z,x,y,ptr(m),ptr(k),ptr(n));return;}
        if(code==23){band(z,x,y,ptr(m),ptr(k),ptr(n),ptr(p));return;}
        if(code==24){front(z,x,y,ptr(m),ptr(k));return;}
        if(code==22){lstm(z,x,y,ptr(m),ptr(k),ptr(n),ptr(idx==79872?61440:idx+((idx>>26)==4?12288:-24576)),ptr(p),k,idx);return;}
        if(code==18||code==25){cube(z,x,y,ptr(p),m,k,n,code==25);return;}

        if(code==2||code==16){row(z,x,y,ptr(p),code,m,n);return;}
        L a=buf,b=buf[12544],c=buf[25088],t=buf[37632],u=buf[50176],s=buf[63360];
        if(code==0){
            if(m==1){DataCopy(a,x,n);SYNC;DataCopy(z,a,n);SYNC;return;}
            if(k==48&&k<n&&(m==128||m==256)&&p==n){
                DataCopy(a,x,m*48+n-48);SYNC;
                for(int i=0;i<n;i+=48){
                    Adds(c[i],a[i],0.0f,48,128,{1,1,(uint8_t)(n/8),6});
                    if(m==256)Adds(c[i+128*n],a[i+6144],0.0f,48,128,{1,1,(uint8_t)(n/8),6});
                }
                SYNC;DataCopy(z,c,m*n);SYNC;return;
            }
            if(k<n){for(int j=0;j<m;j++)DataCopy(a[j*n],x[j*k],n);SYNC;DataCopy(z,a,m*n);SYNC;return;}
            for(int j=0;j<m;j+=128){
                int h=m-j<128?m-j:128;
                DataCopy(a,x[j*k],DataCopyParams{(uint16_t)h,(uint16_t)(n/8),(uint16_t)((k-n)/8),0});SYNC;
                DataCopy(z[j*p],a,DataCopyParams{(uint16_t)h,(uint16_t)(n/8),0,(uint16_t)((p-n)/8)});SYNC;
            }
            return;
        }
        if(code==3){
            DataCopy(a,x,m*n);SYNC;
            if(n==48){
                uint64_t dst[16],src[16];
                for(int r=0;r<n;r+=16){
                    for(int i=0;i<16;i++){
                        src[i]=(uint64_t)a.GetPhyAddr()+4*((i%8)*n+(i/8)*8+r);
                        dst[i]=(uint64_t)b.GetPhyAddr()+4*((r+i/2+i%2*8)*m);
                    }
                    TransDataTo5HD<float>(dst,src,{false,false,(uint8_t)(m/8),1,(uint16_t)n});
                }
                SYNC;DataCopy(z,b,m*n);SYNC;return;
            }
            if((m==8 || m==48) && n>=64){
                uint64_t dst[16],src[16];
                for(int r=0;r<m;r+=8){
                    for(int i=0;i<16;i++){
                        src[i]=(uint64_t)a.GetPhyAddr()+4*((r+i%8)*n+(i/8)*8);
                        dst[i]=(uint64_t)b.GetPhyAddr()+4*(r+(i/2+i%2*8)*m);
                    }
                    TransDataTo5HD<float>(dst,src,{false,false,(uint8_t)(n/16),(uint16_t)(2*m),2});
                }
                SYNC;DataCopy(z,b,m*n);SYNC;return;
            }
            if(n<256){
               for(int i=0;i<n;i++){
                   uint64_t mask[2]={0x0101010101010101ULL<<(i%8),0};
                   BlockReduceSum<float>(b[i*m],a[(i/8)*8],m/8,mask,1,n/8,n);
               }
               SYNC;DataCopy(z,b,m*n);SYNC;return;
            }
            for(int j=0;j<m;j+=128){
                int h=m-j<128?m-j:128;
                for(int i=0;i<n;i++){
                    uint64_t mask[2]={1ULL<<(i%8),0};
                    WholeReduceSum<float>(b[i*m+j],a[j*n+(i/8)*8],mask,h,1,1,n/8);
                }
            }
            SYNC;DataCopy(z,b,m*n);SYNC;return;
        }
        if(code==14){
            DataCopy(a,x,m*n);DataCopy(b,y,m);SYNC;
            Mul(c,a,a,m*n);V;ReduceSum<float>(s,c,u,m*n);V;Sqrt(s,s,8);V;
            Adds(s,s,1.e-8f,8);SYNC;Duplicate(t,1.f,8);V;Div(s,t,s,8);SYNC;Muls(c,a,s.GetValue(0),m*n);SYNC;
            if(n==48&&m==128){spread<16>(u,b);V;Mul(a,c,u,48,128,{1,1,0,6,6,1});}
            else for(int j=0;j<m;j++)Muls(a[j*n],c[j*n],b.GetValue(j),n);
            SYNC;DataCopy(z,a,m*n);SYNC;return;
        }
        if(code==6){
            DataCopy(a,x,m*n);DataCopy(b,y,n);SYNC;
            Mins(t,a,0.0f,m*n);Maxs(c,a,0.0f,m*n);V;
            if(n==48&&m==128)Mul(a,t,b,48,128,{1,1,1,6,6,0});
            else for(int j=0;j<m;j++)Mul(a[j*n],t[j*n],b,n);
            V;Add(a,c,a,m*n);SYNC;DataCopy(z,a,m*n);SYNC;return;
        }
        for(int q=0;q<n;q+=12288){
            int h=n-q<12288?n-q:12288;
            DataCopy(a,x[q],h);
            if(code==4||code==5||code==12||code==13)DataCopy(b,y[q],h);
            SYNC;
            if(code==4)Add(c,a,b,h);
            if(code==5)Mul(c,a,b,h);
            if(code==7||code==8||code==9){
                Muls(t,a,code==9?-2.0f:-1.0f,h);V;Exp(t,t,h);V;Adds(t,t,1.0f,h);V;
                Duplicate(b,code==9?2.0f:1.0f,h);V;Div(c,b,t,h);V;
                if(code==7)Mul(c,c,a,h);
                if(code==9)Adds(c,c,-1.0f,h);
            }
            if(code==10){
                Muls(t,a,0.7071067811865475f,h);V;
                Erf<float>(c,t,buf[50176].ReinterpretCast<uint8_t>(),h);V;
                Adds(c,c,1.0f,h);V;Muls(c,c,0.5f,h);V;Mul(c,c,a,h);
            }
            if(code==11)Sqrt(c,a,h);
            if(code==12){Muls(t,a,0.99f,h);Muls(c,b,0.01f,h);V;Add(c,t,c,h);}
            if(code==13){Sqrt(t,b,h);V;Adds(t,t,1.e-8f,h);V;Div(c,a,t,h);}
            if(code==15){Muls(c,a,-1.0f,h);V;Adds(c,c,1.0f,h);}
            if(code==17){Mins(t,a,0.0f,h);Maxs(c,a,0.0f,h);V;Muls(t,t,0.01f,h);V;Add(c,c,t,h);}
            SYNC;DataCopy(z[q],c,h);SYNC;
        }
    }

    __aicore__ __attribute__((noinline)) void reverse10(int zi){
        GlobalTensor<half> w;w.SetGlobalBuffer((__gm__ half*)ptr(337321992).GetPhyAddr());
        LocalTensor<half> a1(TPosition::A1,0,16384),b1(TPosition::B1,65536,3072);
        LocalTensor<half> a2(TPosition::A2,0,16384),b2(TPosition::B2,0,3072);
        L acc(TPosition::CO1,0,12288),u(TPosition::CO2,0,12288);
        auto fp=buf[16000].ReinterpretCast<half>();L b=buf[18000],bc=buf[19000],dest=buf[37632];
        DataCopy(b,ptr(335994920),256);SetFlag<HardEvent::MTE2_V>(EVENT_ID2);DataCopy(a1,w,16384);SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        Cast(fp,buf[33000],RoundMode::CAST_NONE,3072);WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);spread<32>(bc,b);FWAIT(V_MTE3);
        for(int j=0;j<3;j++)DataCopy(b1[j*1024],fp[j*16],DataCopyParams{64,1,2,0});
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);for(int j=0;j<8;j++)LoadData(a2[j/4*8192+j%4*256],a1[j*2048],LoadData2DParams{0,8,1,0,3,false,0});
        FWAIT(MTE3_MTE1);
        for(int j=0;j<4;j++)LoadData(b2[j*768],b1[j*256],LoadData2DParams{0,3,4,0,0,true,0});
        FWAIT(MTE1_M);MmadParams par;par.m=256;par.n=48;par.k=64;par.cmatrixInitVal=true;
        Mmad(acc,a2,b2,par);FWAIT(M_V);
        DataCopyEnhancedParams ep;ep.blockMode=BlockMode::BLOCK_MODE_MATRIX;
        DataCopy(u,acc,DataCopyParams{1,48,0,0},ep);V;
        for(int j=0;j<3;j++)for(int t=0;t<2;t++)
            Add(dest[j*16+t*6144],u[j*4096+t*2048],bc[t*1024],16,128,{1,1,0,6,2,1});
        V;
        FWAIT(V_MTE2);        FWAIT(M_MTE1);FWAIT(MTE1_MTE2);
    }
__aicore__ __attribute__((noinline)) void split(){
    LocalTensor<half> a1(TPosition::A1,0,4096),b1(TPosition::B1,65536,65536);
    LocalTensor<half> a2(TPosition::A2,0,4096),b2(TPosition::B2,0,32768);
    L c(TPosition::CO1,0,4096),u(TPosition::CO2,0,4096);
    L x=buf[5120],sl=buf[5504],pos=buf[5760],neg=buf[6016],b=buf[6400];
    auto fp=buf[7200].ReinterpretCast<half>();
    GlobalTensor<half> B;B.SetGlobalBuffer((__gm__ half*)ptr(335978536).GetPhyAddr());
    DataCopy(x,ptr(67113088),128);DataCopy(sl[128],ptr(335995176),128);DataCopy(sl,ptr(335978408),128);
    DataCopy(b,ptr(335994920),256);DataCopy(b[256],ptr(336011688),128);
    FWAIT(MTE2_V);
    DataCopy(b1,B,32768);SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
    DataCopy(b1[32768],B[33536],32768);SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
    Duplicate(fp,(half)0,4096);FWAIT(V_MTE3);DataCopy(a1,fp,4096);FWAIT(MTE3_V);
    DataCopyEnhancedParams ep;ep.blockMode=BlockMode::BLOCK_MODE_MATRIX;
    #pragma unroll
    for(int step=0;step<2;step++){
        int K=step?256:128,N=step?128:256;
        Mins(neg,x,0.f,K);Maxs(pos,x,0.f,K);V;
        Mul(neg,neg,sl[step*128],128);if(step)Mul(neg[128],neg[128],sl[128],128);V;
        Add(x,neg,pos,K);V;Cast(fp,x,RoundMode::CAST_NONE,K);FWAIT(V_MTE3);
        DataCopy(a1,fp,DataCopyParams{(uint16_t)(K/16),1,0,15});
        if(step)WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);else WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        LoadData(b2,b1[step*32768],LoadData2DParams{0,128,1,0,0,false,0});
        FWAIT(MTE3_MTE1);LoadData(a2,a1,LoadData2DParams{0,(uint8_t)(K/16),1,0,0,false,0});FWAIT(MTE1_M);
        MmadParams mp;mp.m=16;mp.k=K;mp.n=128;mp.cmatrixInitVal=true;
        Mmad(c,a2,b2,mp);if(!step)Mmad(c[2048],a2,b2[16384],mp);FWAIT(M_V);
        DataCopy(u,c,DataCopyParams{1,(uint16_t)(N/16),0,0},ep);V;
        DataCopy(pos,u,DataCopyParams{(uint16_t)(N/16),2,30,0});V;
        Add(x,pos,b[step*256],N);SYNC;
    }
    L orig=buf[52000],sq=buf[10000],scratch=buf[17000],norm=buf[23040],dest=buf[24576],bc=buf[32000];

    Mul(sq,orig,orig,6144);V;ReduceSum<float>(norm,sq,scratch,6144);V;Sqrt(norm,norm,8);V;
    Adds(norm,norm,1.e-8f,8);V;Duplicate(sq,1.f,8);V;Div(norm,sq,norm,8);V;
    Brcb(bc,norm,1,{1,8});V;Mul(dest,orig,bc,64,96,{1,1,0,8,8,0});V;
    spread<16>(bc,x);V;Mul(dest,dest,bc,48,128,{1,1,0,6,6,1});SYNC;
    V;
}

    __aicore__ __attribute__((noinline)) void direct0(){
        pitch=0;inputs=0;post=0;
        run(24,ptr(0),ptr(67108864),ptr(134512640),268730368,2048,0,0,0);
    }
    __aicore__ __attribute__((noinline)) void direct1(int z,int x,int y,int m,int k,int n,int p,int h,int count,int act){
        pitch=h;inputs=count;post=act;
        run(18,ptr(z),ptr(x),ptr(y),m,k,n,p,z);
    }
    int bnext,fnext,downidx,mididx,upidx;
    __aicore__ __attribute__((noinline)) void trip(int z,int x,int y,int wb,int down0,int fb0,int up0,int ww,int alpha,int alpha2,int lo,int lo2){
        secondF=false;bnext=wb;fnext=ww;downidx=down0;mididx=fb0;upidx=up0;
        fconv(ptr(z),ptr(x),ptr(y),ptr(y-192),ptr(y-240),ptr(alpha),lo);
        band(ptr(z),ptr(x),ptr(wb),ptr(wb),ptr(down0),ptr(fb0),ptr(up0));
        fconv(ptr(z),ptr(x),ptr(ww),ptr(ww-192),ptr(ww-240),ptr(alpha2),lo2);
    }
    template<bool FAST=false,bool A=true,bool EXT=true,bool OUT=true,bool LOW=true>
    __aicore__ __attribute__((noinline)) void direct4(int z,int x,int y,int m,int k,int n,int p){
        pitch=0;inputs=0;post=0;
        lstm<FAST,A,EXT,OUT,LOW>(ptr(z),ptr(x),ptr(y),ptr(m),ptr(k),ptr(n),ptr(z==79872?61440:z+((z>>26)==4?12288:-24576)),ptr(p),k,z);
    }
    __aicore__ __attribute__((noinline)) void direct5(int z,int x,int m,int k,int n,int p){
        pitch=0;inputs=0;post=0;
        run(0,ptr(z),ptr(x),ptr(0),m,k,n,p,z);
    }
    __aicore__ __attribute__((noinline)) void direct6(int z,int x,int m){
        pitch=0;inputs=0;post=0;
        run(6,ptr(z),ptr(x),ptr(335978408),m,0,128,0,z);
    }
    __aicore__ __attribute__((noinline)) void direct7(){
        pitch=0;inputs=0;post=0;
        run(14,ptr(10624),ptr(4096),ptr(10496),128,0,48,0,10624);
    }
    __aicore__ __attribute__((noinline)) void direct8(){
        pitch=0;inputs=0;post=0;
        run(8,ptr(10240),ptr(4096),ptr(0),1,0,6144,0,10240);
    }
    __aicore__ __attribute__((noinline)) void direct9(int z,int x,int y,int n){
        pitch=0;inputs=0;post=0;
        if(n==12288){
          Mul(buf,buf[37632],buf[49920],12288);V;
        }else run(5,ptr(z),ptr(x),ptr(y),1,0,n,0,z);
    }
    __aicore__ __attribute__((noinline)) void direct10(int z,int x,int g,int b){
        pitch=0;inputs=0;post=0;
        run(2,ptr(z),ptr(x),ptr(g),1,0,12288,b,z);
    }
    __aicore__ __attribute__((noinline)) void direct11(int z,int x,int y,int p){
        pitch=0;inputs=0;post=leak;
        run(25,ptr(z),ptr(x),ptr(y),256,144,48,p,z);
    }
    __aicore__ __attribute__((noinline)) void direct12(int z,int x){
        pitch=0;inputs=0;post=0;
        run(15,ptr(z),ptr(x),ptr(0),1,0,12288,0,z);
    }
    __aicore__ __attribute__((noinline)) void direct13(int z,int x,int m,int n){
        pitch=0;inputs=0;post=0;
        run(3,ptr(z),ptr(x),ptr(0),m,0,n,0,z);
    }
    __aicore__ __attribute__((noinline)) void direct14(){
        pitch=0;inputs=0;post=0;
        run(16,ptr(3072),ptr(0),ptr(0),48,0,64,0,3072);
    }
    __aicore__ __attribute__((noinline)) void direct15(int z,int x){
        pitch=0;inputs=0;post=0;
        run(17,ptr(z),ptr(x),ptr(0),1,0,12288,0,z);
    }
    __aicore__ __attribute__((noinline)) void direct16(int z,int x,int y){
        pitch=0;inputs=0;post=0;
        run(4,ptr(z),ptr(x),ptr(y),1,0,12288,0,z);
    }
    __aicore__ __attribute__((noinline)) void direct17(int z,int x){
        pitch=0;inputs=0;post=0;
        run(9,ptr(z),ptr(x),ptr(0),1,0,2048,0,z);
    }
    __aicore__ __attribute__((noinline)) void cross8(int z,int x,int g,int b) {
       across(ptr(z),ptr(x),ptr(g),ptr(b));
    }
    #include "native_io.h"
};
extern "C" __global__ __aicore__ void spatial_net_fusion(
    GM_ADDR in0,
    GM_ADDR in1,
    GM_ADDR in2,
    GM_ADDR in3,
    GM_ADDR in4,
    GM_ADDR in5,
    GM_ADDR in6,
    GM_ADDR in7,
    GM_ADDR in8,
    GM_ADDR in9,
    GM_ADDR in10,
    GM_ADDR in11,
    GM_ADDR in12,
    GM_ADDR in13,
    GM_ADDR in14,
    GM_ADDR in15,
    GM_ADDR in16,
    GM_ADDR in17,
    GM_ADDR in18,
    GM_ADDR in19,
    GM_ADDR in20,
    GM_ADDR in21,
    GM_ADDR in22,
    GM_ADDR in23,
    GM_ADDR in24,
    GM_ADDR in25,
    GM_ADDR in26,
    GM_ADDR in27,
    GM_ADDR in28,
    GM_ADDR in29,
    GM_ADDR in30,
    GM_ADDR in31,
    GM_ADDR in32,
    GM_ADDR in33,
    GM_ADDR in34,
    GM_ADDR in35,
    GM_ADDR in36,
    GM_ADDR in37,
    GM_ADDR in38,
    GM_ADDR in39,
    GM_ADDR in40,
    GM_ADDR in41,
    GM_ADDR in42,
    GM_ADDR in43,
    GM_ADDR in44,
    GM_ADDR in45,
    GM_ADDR in46,
    GM_ADDR in47,
    GM_ADDR in48,
    GM_ADDR in49,
    GM_ADDR in50,
    GM_ADDR in51,
    GM_ADDR in52,
    GM_ADDR in53,
    GM_ADDR in54,
    GM_ADDR in55,
    GM_ADDR in56,
    GM_ADDR in57,
    GM_ADDR plan,
    GM_ADDR out0,
    GM_ADDR out1,
    GM_ADDR out2,
    GM_ADDR out3,
    GM_ADDR out4,
    GM_ADDR out5,
    GM_ADDR out6,
    GM_ADDR out7,
    GM_ADDR out8,
    GM_ADDR out9,
    GM_ADDR out10,
    GM_ADDR out11,
    GM_ADDR out12,
    GM_ADDR out13,
    GM_ADDR out14,
    GM_ADDR out15,
    GM_ADDR out16,
    GM_ADDR out17,
    GM_ADDR out18,
    GM_ADDR out19,
    GM_ADDR out20,
    GM_ADDR out21,
    GM_ADDR out22,
    GM_ADDR out23,
    GM_ADDR out24,
    GM_ADDR out25,
    GM_ADDR out26,
    GM_ADDR out27,
    GM_ADDR out28,
    GM_ADDR out29,
    GM_ADDR out30,
    GM_ADDR out31,
    GM_ADDR out32,
    GM_ADDR out33,
    GM_ADDR out34,
    GM_ADDR out35,
    GM_ADDR out36,
    GM_ADDR out37,
    GM_ADDR out38,
    GM_ADDR out39,
    GM_ADDR out40,
    GM_ADDR out41,
    GM_ADDR out42,
    GM_ADDR out43,
    GM_ADDR out44,
    GM_ADDR out45,
    GM_ADDR out46,
    GM_ADDR out47,
    GM_ADDR out48,
    GM_ADDR out49,
    GM_ADDR out50,
    GM_ADDR out51,
    GM_ADDR out52,
    GM_ADDR out53,
    GM_ADDR workspace,
    GM_ADDR tiling){
    REGISTER_TILING_DEFAULT(SpatialNetFusionTilingData);
    GET_TILING_DATA(data, tiling);
    Engine e;
    e.base[0]=(__gm__ float*)GetUserWorkspace(workspace)+GetBlockIdx()*1689920;
    e.base[5]=(__gm__ float*)plan+2232;
    e.base[1]=e.base[0]+86016;
    e.base[2]=e.base[1]+4352;
    e.base[4]=e.base[2]+799776;
    for(int r=GetBlockIdx();r<data.size;r+=GetBlockNum()){
        e.slotIndex=0;
        e.base[3]=(__gm__ float*)out0+r*1024;
        e.channels(in57,r,640032,false);
        G emb;emb.SetGlobalBuffer((__gm__ float*)in4+r*128);
        DataCopy(e.buf[30000],emb,128);SYNC;
        DataCopy(e.ptr(67108864+4224),e.buf[30000],128);SYNC;
        e.rawInput.SetGlobalBuffer((__gm__ float*)in0+r*1028);e.readSpec(in0,r,0,4);
        e.readSpec(in1,r,1056,4);
        e.readSpec(in2,r,2112,4);
        e.readSpec(in3,r,3168,4);
        e.readSpec(in27,r,4352,1);
        e.readSpec(in28,r,4616,1);
        e.readSpec(in29,r,4880,1);
        e.readSpec(in30,r,5144,1);

        SYNC;
SYNC;
        for(int j=0;j<20;j++){
            int pos=(j<16?0:128)+j*264;
            e.buf.SetValue(pos+256,e.buf.GetValue(20000+pos+7));
        }
        e.direct0();
        e.saveSpec(out23,r,4352);e.saveSpec(out24,r,4616);
        e.saveSpec(out25,r,4880);e.saveSpec(out26,r,5144);SYNC;
e.bands(335544320,6144);
e.externalH=true;e.cheapA=false;e.pre0=339017992;e.cheapB=true;e.pre1=339052472;e.layerB=false;
e.prefB.SetGlobalBuffer((__gm__ float*)in8+r*12288);e.pref.SetGlobalBuffer((__gm__ float*)in6+r*12288);e.take=0;e.keep=1;e.trip(16384,4096,337370608,337376376,337376368,335621624,335621576,337442920,335555120,335628552,0,0);
e.take=1;e.keep=1;e.hh.SetGlobalBuffer((__gm__ float*)in6+r*12288);e.cc.SetGlobalBuffer((__gm__ float*)in7+r*12288);e.direct4<false,false,true,false,false>(47104,16384,337449208,337448680,134242304,134254592,10240);
e.slotIndex++;
e.take=1;e.keep=0;e.hh.SetGlobalBuffer((__gm__ float*)in8+r*12288);e.cc.SetGlobalBuffer((__gm__ float*)in9+r*12288);e.direct4<false,false,true,false,false>(79872,10240,337479688,337479160,134266880,134279168,4096);
e.slotIndex--;
e.externalH=false;e.cheapA=false;e.pre0=339017992;e.cheapB=true;e.pre1=339052472;e.layerB=false;
e.take=0;e.keep=1;e.trip(4096,10240,337370608,337376376,337376368,335621624,335621576,337442920,335555120,335628552,0,0);
e.take=1;e.keep=1;e.oh.SetGlobalBuffer((__gm__ float*)out2+r*12288);e.oc.SetGlobalBuffer((__gm__ float*)out3+r*12288);e.direct4<false,false,false,true,false>(268460032,4096,337449208,337448680,47104,22528,16384);
e.take=1;e.keep=0;e.oh.SetGlobalBuffer((__gm__ float*)out4+r*12288);e.oc.SetGlobalBuffer((__gm__ float*)out5+r*12288);e.direct4<false,false,false,true,false>(268484608,16384,337479688,337479160,79872,61440,10240);
e.args[0]=4096;
e.args[1]=10240;
e.shape<128,96,48,2,0,0,0,0,0>(4096,16384,335689560,335691864);
e.ci.SetGlobalBuffer((__gm__ float*)in5+r*24576);e.co.SetGlobalBuffer((__gm__ float*)out1+r*24576);
e.args[0]=134217728;
e.args[1]=268435456;
e.args[4]=4096;
e.shape<128,240,48,5,0,0,0,0,0>(4096,10240,335691912,335697672);
e.externalH=true;e.cheapA=true;e.pre0=339086952;e.cheapB=true;e.pre1=339121432;e.layerB=false;
e.prefB.SetGlobalBuffer((__gm__ float*)in12+r*12288);e.pref.SetGlobalBuffer((__gm__ float*)in10+r*12288);e.take=1;e.keep=1;e.trip(10240,4096,337509880,337515648,337515640,335770128,335770080,337582192,335703624,335777056,0,0);
e.take=1;e.keep=1;e.hh.SetGlobalBuffer((__gm__ float*)in10+r*12288);e.cc.SetGlobalBuffer((__gm__ float*)in11+r*12288);e.oh.SetGlobalBuffer((__gm__ float*)out6+r*12288);e.oc.SetGlobalBuffer((__gm__ float*)out7+r*12288);e.direct4<false,false,true,true,false>(268509184,10240,337588480,337587952,134291456,134303744,4096);
e.take=1;e.keep=1;e.hh.SetGlobalBuffer((__gm__ float*)in12+r*12288);e.cc.SetGlobalBuffer((__gm__ float*)in13+r*12288);e.oh.SetGlobalBuffer((__gm__ float*)out8+r*12288);e.oc.SetGlobalBuffer((__gm__ float*)out9+r*12288);e.direct4<false,false,true,true,false>(268533760,4096,337618960,337618432,134316032,134328320,10240);
e.externalH=true;e.cheapA=true;e.pre0=339155912;e.cheapB=true;e.pre1=339190392;e.layerB=false;
e.prefB.SetGlobalBuffer((__gm__ float*)in16+r*12288);e.pref.SetGlobalBuffer((__gm__ float*)in14+r*12288);e.take=1;e.keep=1;e.trip(4096,10240,337649152,337654920,337654912,335910472,335910424,337721464,335843968,335917400,0,339867128);
e.take=1;e.keep=1;e.hh.SetGlobalBuffer((__gm__ float*)in14+r*12288);e.cc.SetGlobalBuffer((__gm__ float*)in15+r*12288);e.oh.SetGlobalBuffer((__gm__ float*)out10+r*12288);e.oc.SetGlobalBuffer((__gm__ float*)out11+r*12288);e.direct4<false,false,true,true,false>(268558336,4096,337727752,337727224,134340608,134352896,10240);
e.take=1;e.keep=1;e.hh.SetGlobalBuffer((__gm__ float*)in16+r*12288);e.cc.SetGlobalBuffer((__gm__ float*)in17+r*12288);e.oh.SetGlobalBuffer((__gm__ float*)out12+r*12288);e.oc.SetGlobalBuffer((__gm__ float*)out13+r*12288);e.direct4<false,false,true,true,false>(268582912,10240,337758232,337757704,134365184,134377472,4096);
e.split();
e.ci.SetGlobalBuffer((__gm__ float*)in18+r*24576);e.co.SetGlobalBuffer((__gm__ float*)out14+r*24576);
e.args[0]=134389760;
e.args[1]=268607488;
e.args[4]=10624;
e.shape<128,240,48,5,0,0,0,0,0>(4096,16768,336011816,336017576);
e.externalH=true;e.cheapA=true;e.pre0=339224872;e.cheapB=true;e.pre1=339259352;e.layerB=false;
e.prefB.SetGlobalBuffer((__gm__ float*)in21+r*12288);e.pref.SetGlobalBuffer((__gm__ float*)in19+r*12288);e.take=1;e.keep=1;e.trip(10240,4096,337788424,337794192,337794184,336090032,336089984,337860736,336023528,336096960,0,0);
e.take=1;e.keep=1;e.hh.SetGlobalBuffer((__gm__ float*)in19+r*12288);e.cc.SetGlobalBuffer((__gm__ float*)in20+r*12288);e.oh.SetGlobalBuffer((__gm__ float*)out15+r*12288);e.oc.SetGlobalBuffer((__gm__ float*)out16+r*12288);e.direct4<false,false,true,true,false>(268632064,10240,337867024,337866496,134414336,134426624,4096);
e.take=1;e.keep=1;e.hh.SetGlobalBuffer((__gm__ float*)in21+r*12288);e.cc.SetGlobalBuffer((__gm__ float*)in22+r*12288);e.oh.SetGlobalBuffer((__gm__ float*)out17+r*12288);e.oc.SetGlobalBuffer((__gm__ float*)out18+r*12288);e.direct4<false,false,true,true,false>(268656640,4096,337897504,337896976,134438912,134451200,10240);
e.externalH=true;e.cheapA=true;e.pre0=339293832;e.cheapB=true;e.pre1=339328312;e.layerB=false;
e.prefB.SetGlobalBuffer((__gm__ float*)in25+r*12288);e.pref.SetGlobalBuffer((__gm__ float*)in23+r*12288);e.take=1;e.keep=1;e.trip(4096,10240,337927696,337933464,337933456,336230376,336230328,338000008,336163872,336237304,0,0);
e.take=1;e.keep=1;e.hh.SetGlobalBuffer((__gm__ float*)in23+r*12288);e.cc.SetGlobalBuffer((__gm__ float*)in24+r*12288);e.oh.SetGlobalBuffer((__gm__ float*)out19+r*12288);e.oc.SetGlobalBuffer((__gm__ float*)out20+r*12288);e.direct4<false,false,true,true,false>(268681216,4096,338006296,338005768,134463488,134475776,10240);
e.take=1;e.keep=0;e.hh.SetGlobalBuffer((__gm__ float*)in25+r*12288);e.cc.SetGlobalBuffer((__gm__ float*)in26+r*12288);e.oh.SetGlobalBuffer((__gm__ float*)out21+r*12288);e.oc.SetGlobalBuffer((__gm__ float*)out22+r*12288);e.direct4<false,false,true,true,false>(268705792,10240,338036776,338036248,134488064,134500352,4096);
e.direct8();
e.bands2(336298312,12288);
e.externalH=true;e.cheapA=false;e.pre0=339362792;e.cheapB=false;e.pre1=339397272;e.layerB=false;
e.prefB.SetGlobalBuffer((__gm__ float*)in35+r*12288);e.pref.SetGlobalBuffer((__gm__ float*)in33+r*12288);e.take=0;e.keep=1;e.trip(22528,4096,338066968,338072736,338072728,336375616,336375568,338139280,336309112,336382544,0,0);
e.take=1;e.keep=1;e.hh.SetGlobalBuffer((__gm__ float*)in33+r*12288);e.cc.SetGlobalBuffer((__gm__ float*)in34+r*12288);e.direct4<false,false,true,false,false>(53248,22528,338145568,338145040,134562848,134575136,16384);
e.slotIndex++;
e.take=1;e.keep=0;e.hh.SetGlobalBuffer((__gm__ float*)in35+r*12288);e.cc.SetGlobalBuffer((__gm__ float*)in36+r*12288);e.direct4<false,false,true,false,false>(79872,16384,338176048,338175520,134587424,134599712,0);
e.slotIndex--;
e.externalH=false;e.cheapA=false;e.pre0=339362792;e.cheapB=false;e.pre1=339397272;e.layerB=false;
e.take=0;e.keep=1;e.trip(0,16384,338066968,338072736,338072728,336375616,336375568,338139280,336309112,336382544,0,0);
e.take=1;e.keep=1;e.oh.SetGlobalBuffer((__gm__ float*)out29+r*12288);e.oc.SetGlobalBuffer((__gm__ float*)out30+r*12288);e.direct4<false,false,false,true,false>(268780576,0,338145568,338145040,53248,28672,22528);
e.take=1;e.keep=0;e.oh.SetGlobalBuffer((__gm__ float*)out31+r*12288);e.oc.SetGlobalBuffer((__gm__ float*)out32+r*12288);e.direct4<false,false,false,true,false>(268805152,22528,338176048,338175520,79872,61440,16384);
e.args[0]=0;
e.args[1]=16384;
e.dense<2>(34816,22528,336443552,335691864,338909272);
e.ci.SetGlobalBuffer((__gm__ float*)in31+r*24576);e.co.SetGlobalBuffer((__gm__ float*)out27+r*24576);
e.args[0]=134513696;
e.args[1]=268731424;
e.args[4]=34816;
e.dense<5>(22528,40960,336445856,336451616,338911576);
e.externalH=true;e.cheapA=true;e.pre0=339431752;e.cheapB=false;e.pre1=339466232;e.layerB=false;
e.prefB.SetGlobalBuffer((__gm__ float*)in43+r*12288);e.pref.SetGlobalBuffer((__gm__ float*)in41+r*12288);e.take=1;e.keep=1;e.trip(28672,22528,338206240,338212008,338212000,336524072,336524024,338278552,336457568,336531000,0,0);
e.take=1;e.keep=1;e.hh.SetGlobalBuffer((__gm__ float*)in41+r*12288);e.cc.SetGlobalBuffer((__gm__ float*)in42+r*12288);e.oh.SetGlobalBuffer((__gm__ float*)out37+r*12288);e.oc.SetGlobalBuffer((__gm__ float*)out38+r*12288);e.direct4<false,false,true,true,false>(268878880,28672,338284840,338284312,134661152,134673440,22528);
e.take=1;e.keep=1;e.hh.SetGlobalBuffer((__gm__ float*)in43+r*12288);e.cc.SetGlobalBuffer((__gm__ float*)in44+r*12288);e.oh.SetGlobalBuffer((__gm__ float*)out39+r*12288);e.oc.SetGlobalBuffer((__gm__ float*)out40+r*12288);e.direct4<false,false,true,true,false>(268903456,22528,338315320,338314792,134685728,134698016,28672);
e.externalH=true;e.cheapA=true;e.pre0=339500712;e.cheapB=false;e.pre1=339535192;e.layerB=false;
e.prefB.SetGlobalBuffer((__gm__ float*)in47+r*12288);e.pref.SetGlobalBuffer((__gm__ float*)in45+r*12288);e.take=1;e.keep=1;e.trip(22528,28672,338345512,338351280,338351272,336664416,336664368,338417824,336597912,336671344,0,0);
e.take=1;e.keep=1;e.hh.SetGlobalBuffer((__gm__ float*)in45+r*12288);e.cc.SetGlobalBuffer((__gm__ float*)in46+r*12288);e.oh.SetGlobalBuffer((__gm__ float*)out41+r*12288);e.oc.SetGlobalBuffer((__gm__ float*)out42+r*12288);e.direct4<false,false,true,true,false>(268928032,22528,338424112,338423584,134710304,134722592,28672);
e.take=1;e.keep=0;e.hh.SetGlobalBuffer((__gm__ float*)in47+r*12288);e.cc.SetGlobalBuffer((__gm__ float*)in48+r*12288);e.oh.SetGlobalBuffer((__gm__ float*)out43+r*12288);e.oc.SetGlobalBuffer((__gm__ float*)out44+r*12288);e.direct4<false,false,true,true,false>(268952608,28672,338454592,338454064,134734880,134747168,22528);
e.ci.SetGlobalBuffer((__gm__ float*)in32+r*24576);e.co.SetGlobalBuffer((__gm__ float*)out28+r*24576);
e.args[0]=134538272;
e.args[1]=268756000;
e.args[4]=22528;
e.dense<5>(22528,28672,336732352,336738112,338917336);
e.externalH=true;e.cheapA=true;e.pre0=339569672;e.cheapB=true;e.pre1=339604152;e.layerB=false;
e.prefB.SetGlobalBuffer((__gm__ float*)in51+r*12288);e.pref.SetGlobalBuffer((__gm__ float*)in49+r*12288);e.take=1;e.keep=1;e.trip(28672,22528,338484784,338490552,338490544,336810568,336810520,338557096,336744064,336817496,0,338971480);
e.take=1;e.keep=1;e.hh.SetGlobalBuffer((__gm__ float*)in49+r*12288);e.cc.SetGlobalBuffer((__gm__ float*)in50+r*12288);e.oh.SetGlobalBuffer((__gm__ float*)out45+r*12288);e.oc.SetGlobalBuffer((__gm__ float*)out46+r*12288);e.direct4<false,false,true,true,false>(268977184,28672,338563384,338562856,134759456,134771744,22528);
e.take=1;e.keep=1;e.hh.SetGlobalBuffer((__gm__ float*)in51+r*12288);e.cc.SetGlobalBuffer((__gm__ float*)in52+r*12288);e.oh.SetGlobalBuffer((__gm__ float*)out47+r*12288);e.oc.SetGlobalBuffer((__gm__ float*)out48+r*12288);e.direct4<false,false,true,true,false>(269001760,22528,338593864,338593336,134784032,134796320,28672);
e.externalH=true;e.cheapA=true;e.pre0=339638632;e.cheapB=true;e.pre1=339673112;e.layerB=false;
e.prefB.SetGlobalBuffer((__gm__ float*)in55+r*12288);e.pref.SetGlobalBuffer((__gm__ float*)in53+r*12288);e.take=1;e.keep=1;e.trip(22528,28672,338624056,338629824,338629816,336950912,336950864,338696368,336884408,336957840,0,0);
e.take=1;e.keep=1;e.hh.SetGlobalBuffer((__gm__ float*)in53+r*12288);e.cc.SetGlobalBuffer((__gm__ float*)in54+r*12288);e.oh.SetGlobalBuffer((__gm__ float*)out49+r*12288);e.oc.SetGlobalBuffer((__gm__ float*)out50+r*12288);e.direct4<false,false,true,true,false>(269026336,22528,338702656,338702128,134808608,134820896,28672);
e.take=1;e.keep=0;e.hh.SetGlobalBuffer((__gm__ float*)in55+r*12288);e.cc.SetGlobalBuffer((__gm__ float*)in56+r*12288);e.oh.SetGlobalBuffer((__gm__ float*)out51+r*12288);e.oc.SetGlobalBuffer((__gm__ float*)out52+r*12288);e.direct4<false,false,true,true,false>(269050912,28672,338733136,338732608,134833184,134845472,22528);
e.direct9(28672,22528,10240,6144);
e.dense<1>(6144,28672,337018848,335691864,338923096);
e.pair239(6144,22528,337020000,337022304,338924248);
e.externalH=true;e.cheapA=true;e.pre0=339707592;e.cheapB=true;e.pre1=339742072;e.layerB=false;
e.prefB.SetGlobalBuffer((__gm__ float*)in39+r*12288);e.pref.SetGlobalBuffer((__gm__ float*)in37+r*12288);e.take=1;e.keep=1;e.trip(12288,0,338763328,338769096,338769088,337094760,337094712,338835640,337028256,337101688,0,0);
e.take=1;e.keep=1;e.hh.SetGlobalBuffer((__gm__ float*)in37+r*12288);e.cc.SetGlobalBuffer((__gm__ float*)in38+r*12288);e.direct4<false,false,true,false,false>(43008,12288,338841928,338841400,134612000,134624288,6144);
e.slotIndex++;
e.take=1;e.keep=0;e.hh.SetGlobalBuffer((__gm__ float*)in39+r*12288);e.cc.SetGlobalBuffer((__gm__ float*)in40+r*12288);e.direct4<false,false,true,false,false>(79872,6144,338872408,338871880,134636576,134648864,0);
e.slotIndex--;
e.externalH=false;e.cheapA=true;e.pre0=339707592;e.cheapB=true;e.pre1=339742072;e.layerB=false;
e.take=0;e.keep=1;e.trip(0,6144,338763328,338769096,338769088,337094760,337094712,338835640,337028256,337101688,0,0);
e.take=1;e.keep=1;e.oh.SetGlobalBuffer((__gm__ float*)out33+r*12288);e.oc.SetGlobalBuffer((__gm__ float*)out34+r*12288);e.direct4<false,false,false,true,false>(268829728,0,338841928,338841400,43008,18432,12288);
e.take=1;e.keep=0;e.oh.SetGlobalBuffer((__gm__ float*)out35+r*12288);e.oc.SetGlobalBuffer((__gm__ float*)out36+r*12288);e.direct4<false,false,false,true,false>(268854304,12288,338872408,338871880,79872,61440,6144);
e.geluBands();
e.projectBands();
e.feed=1;
e.mulkind=4;e.direct10(12288,24576,337226488,337238776);e.mulkind=0;
e.shape<256,48,48,0,8,0,1,0,0>(12288,12288,337251064,337252216);
e.feed=0;
e.shape<256,48,48,0,0,0,3,0,0>(36864,24576,337252264,337253416);
e.mulkind=1;e.mula=12288;e.mulb=36864;
e.feed=1;
e.direct10(49152,24576,337253464,337265752);
e.mulkind=0;
e.tailConv<true>(24576,337278040,337281496,338902360);
e.feed=0;
e.mulkind=2;e.mula=12288;e.mulb=36864;
e.direct10(36864,12288,337281544,337293832);
e.mulkind=0;
e.cross8(49152,36864,337306120,337306376);
e.shape<256,144,48,0,0,1,1,0,0>(12288,49152,337306632,337310088);
e.swapA=1;
e.shape<48,256,64,0,0,0,0,1,0>(0,12288,337310136,337318328);
e.swapA=0;
e.direct14();
e.swapA=1;
e.pieces=1;
e.shape<64,48,96,0,10,0,0,1,1>(12288,3072,337318392,337320696);
e.swapA=0;
e.pieces=2;
e.shape<64,48,48,0,0,0,0,0,2>(3072,15360,337320792,337321944);
e.pieces=0;
e.reverse10(49152);
e.shape<256,144,48,0,0,1,4,0,0>(12288,36864,337330184,337333640);
e.shape<256,144,48,0,0,1,5,0,0>(36864,49152,337333688,337337144);
e.direct9(49152,12288,36864,12288);
e.shape<256,48,48,0,0,0,2,0,0>(12288,49152,337337192,337338344);
e.feed=1;e.mulkind=3;
e.direct10(36864,12288,337338392,337350680);e.mulkind=0;
e.leak=17;
e.tailConv<true,true>(269075488,337362968,337366424,339000280);
e.leak=0;e.feed=0;

e.args[0]=134857760;
e.args[1]=134870048;
e.args[2]=269075488;
e.left=24576;e.right=49152;
e.tailConv<false>(49152,337366472,337369928,338905816);
e.finishMask(0,0);
e.feed=1;
e.direct10(0,61440,337226488,337238776);
e.shape<256,48,48,0,8,0,1,0,0>(0,0,337251064,337252216);
e.feed=0;
e.shape<256,48,48,0,0,0,3,0,0>(49152,61440,337252264,337253416);
e.mulkind=1;e.mula=0;e.mulb=49152;
e.feed=1;
e.direct10(24576,12288,337253464,337265752);
e.mulkind=0;
e.tailConv<true>(12288,337278040,337281496,338902360);
e.feed=0;
e.mulkind=2;e.mula=0;e.mulb=49152;
e.direct10(24576,0,337281544,337293832);
e.mulkind=0;
e.cross8(49152,24576,337306120,337306376);
e.shape<256,144,48,0,0,1,1,0,0>(0,49152,337306632,337310088);
e.swapA=1;
e.shape<48,256,64,0,0,0,0,1,0>(0,0,337310136,337318328);
e.swapA=0;
e.direct14();
e.swapA=1;
e.pieces=1;
e.shape<64,48,96,0,10,0,0,1,1>(0,3072,337318392,337320696);
e.swapA=0;
e.pieces=2;
e.shape<64,48,48,0,0,0,0,0,2>(3072,3072,337320792,337321944);
e.pieces=0;
e.reverse10(0);
e.shape<256,144,48,0,0,1,4,0,0>(49152,24576,337330184,337333640);
e.shape<256,144,48,0,0,1,5,0,0>(24576,0,337333688,337337144);
e.direct9(0,49152,24576,12288);
e.shape<256,48,48,0,0,0,2,0,0>(24576,0,337337192,337338344);
e.feed=1;e.mulkind=3;
e.direct10(0,24576,337338392,337350680);e.mulkind=0;
e.leak=17;
e.tailConv<true,true>(269087776,337362968,337366424,339000280);
e.leak=0;e.feed=0;

e.args[0]=134870048;
e.args[1]=269075488;
e.args[2]=269087776;
e.left=12288;e.right=24576;
e.tailConv<false>(24576,337366472,337369928,338905816);
e.finishMask(1,12288);SYNC;




        e.channels(out53,r,640032,true);
    }
}
