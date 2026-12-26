G rawInput;
int post=0;
int inputs=0,args[5];
#include "corr2.h"
#define DW(e) do{SetFlag<HardEvent::e>(EVENT_ID3);WaitFlag<HardEvent::e>(EVENT_ID3);}while(0)
G ci,co;
__aicore__ __attribute__((noinline)) void slide4(int addr){
    L raw=buf,src=buf[30720],tail=buf[55296];
    DataCopy(src,ci,24576);if(addr!=10624&&addr!=4096)DataCopy(buf[24576],ptr(addr),6144);
    DW(MTE2_V);DW(MTE2_MTE3);
    DataCopy(co,src[128],DataCopyParams{48,48,16,16});
    for(int i=0;i<48;i+=16){
        uint64_t dst[16],from[16];
        for(int j=0;j<16;j++){
            from[j]=(uint64_t)src.GetPhyAddr()+4*(i+j)*512;
            dst[j]=(uint64_t)raw.GetPhyAddr()+4*(i+j/2*48+j%2*8);
        }
        TransDataTo5HD<float>(dst,from,{false,false,64,48,1});
    }
    for(int i=0;i<48;i+=8){
        uint64_t dst[16],from[16];
        for(int j=0;j<16;j++){
            from[j]=(uint64_t)buf[24576].GetPhyAddr()+4*(j*48+i);
            dst[j]=(uint64_t)tail.GetPhyAddr()+4*((i+j/2)*128+j%2*8);
        }
        TransDataTo5HD<float>(dst,from,{false,false,8,2,96});
    }
    DW(V_MTE3);DataCopy(co[384],tail,DataCopyParams{48,16,0,48});DW(MTE3_V);V;
}
#include "dense.h"
int pitch=0;
AI void cube(G z,G x,G w,G bias,int m,int k,int n,bool slide){
    if(pitch)m*=2;
    int K=(k+15)&~15,N=n<16?16:n,T=(N==256||N==384)?128:N;
    GlobalTensor<half> B;B.SetGlobalBuffer((__gm__ half*)w.GetPhyAddr());
    LocalTensor<half> a1(TPosition::A1,(uint32_t)(pitch==-2?2*goff:0),32768),b1(TPosition::B1,65536,65536);
    LocalTensor<half> a2(TPosition::A2,0,32768),b2(TPosition::B2,0,32768);
    L c(TPosition::CO1,0,32768),u(TPosition::CO2,0,32768);
    L bb=buf[62000];
    DataCopy(b1,B,K*N);SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
    DataCopy(bb,bias,n);
    int step=(m==256 && K==48)?256:128; for(int r=0;r<m;r+=step){
        int h=m-r>step?step:m-r,M=(h+15)&~15;
        L raw=buf;
        auto fp=buf[pitch<0?22016:30720].ReinterpretCast<half>();

        if(inputs){
            if(inputs==5){
                slide4(args[4]);

            }else for(int l=0;l<inputs;++l) DataCopy(raw[l*h*48],ptr(args[l])[r*48],h*48);
            DW(MTE2_V);Cast(fp,raw,RoundMode::CAST_NONE,h*K);DW(V_MTE3);
            for(int j=0;j<K/16;j++)DataCopy(a1[j*16*M],fp[(j/3)*h*48+(j%3)*16],DataCopyParams{(uint16_t)M,1,2,0});
        }else if(slide){
            if(!r){
                if(!feed)DataCopy(raw,x,12288);
                Duplicate(fp,(half)0,48);Duplicate(fp[12336],(half)0,48);
                DW(MTE2_V);V;
                Cast(fp[48],raw,RoundMode::CAST_NONE,12288);DW(V_MTE3);
                for(int j=0;j<3;j++)DataCopy(a1[j*4352],fp[j*16],DataCopyParams{258,1,2,0});
            }
        }else{
        if(pitch!=-2 && (K!=k||h!=M)){Duplicate(raw,0.f,M*K);SYNC;}
        if(pitch==-2){raw=buf[33000];}else if(pitch==-1){
            DataCopy(raw,x,(h/2)*K);DataCopy(raw[h/2*K],x[6144],(h/2)*K);
        }else if(pitch>0){
            for(int i=0;i<2;i++)
                DataCopy(raw[i*h/2*K],x[i*2048],DataCopyParams{(uint16_t)(h/2),(uint16_t)(k/8),0,(uint16_t)((K-k)/8)});
        }else if(pieces==2){raw=buf[46000];}else if(feed){}else if(K==k) DataCopy(raw,x[r*k],h*k); else DataCopy(raw,x[r*k],DataCopyParams{(uint16_t)h,(uint16_t)(k/8),0,(uint16_t)((K-k)/8)});
        if(pitch!=-2){DW(MTE2_V);Cast(fp,raw,RoundMode::CAST_NONE,M*K);DW(V_MTE3);}

        if(swapA){for(int j=0;j<M;j+=16)DataCopy(a1[j*K],fp[j],DataCopyParams{(uint16_t)K,1,(uint16_t)(M/16-1),0});}
        else if(pitch!=-2)for(int j=0;j<K;j+=16)DataCopy(a1[j*M],fp[j],DataCopyParams{(uint16_t)M,1,(uint16_t)(K/16-1),0});
        }
        if(!r)WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
        DW(MTE3_MTE1);
        if(slide){
            for(int j=0;j<8;j++){
                for(int k0=0;k0<3;k0++){
                    LoadData(a2[j*2304+k0*768],a1[(j*16+r+k0)*16],LoadData2DParams{0,3,17,0,0,false,0});
                }
            }
        }else if(swapA){
           LoadData(a2,a1,LoadData2DParams{0,(uint8_t)(K*M/256),1,0,0,true,0});
        }else for(int j=0;j<M;j+=16)LoadData(a2[j*K],a1[j*16],LoadData2DParams{0,(uint8_t)(K/16),(uint16_t)(M/16),0,0,false,0});
        for(int q=0;q<N;q+=T){

            LoadData(b2,b1[q*K],LoadData2DParams{0,(uint8_t)(K*T/256),1,0,0,false,0});DW(MTE1_M);
            MmadParams p;p.m=M;p.n=T;p.k=K;p.cmatrixInitVal=true;
            Mmad(c,a2,b2,p);DW(M_V);
            DataCopyEnhancedParams ep;ep.blockMode=BlockMode::BLOCK_MODE_MATRIX;
            DataCopy(u,c,DataCopyParams{1,(uint16_t)(M*T/256),0,0},ep);
            L d=buf[inputs==5?52000:33000];
            V;
            int f=n==8?8:T;
            for(int j=0;j<f;j+=16)for(int l=0;l<h;l+=128)
                Add(d[j+l*f],u[j*M+l*16],bb[q+j],(uint64_t)(f==8?8:16),(uint8_t)(h-l>128?128:h-l),BinaryRepeatParams{1,1,1,(uint8_t)(f/8),2,0});
            if(post){
                V;L tmp=buf[14000];int count=h*f;
                if(post==10){
                    Muls(tmp,d,0.7071067811865475f,count);V;
                    if(count>6144){Erf<float>(u,tmp,buf[50176].ReinterpretCast<uint8_t>(),6144);V;
                    Erf<float>(u[6144],tmp[6144],buf[50176].ReinterpretCast<uint8_t>(),6144);}
                    else Erf<float>(u,tmp,buf[50176].ReinterpretCast<uint8_t>(),count);V;
                    Adds(u,u,1.f,count);V;Muls(u,u,0.5f,count);V;Mul(d,u,d,count);
                }else if(post==8){
                    Muls(tmp,d,-1.f,count);Duplicate(u,1.f,count);V;
                    Exp(tmp,tmp,count);V;Adds(tmp,tmp,1.f,count);V;Div(d,u,tmp,count);
                }else{
                    LeakyRelu(d,d,0.01f,count);
                }
            }
            if(inputs==5){SYNC;continue;}
            if(pieces==1){V;
                DataCopy(buf[42000],d,DataCopyParams{64,6,6,0});DataCopy(buf[46000],d[48],DataCopyParams{64,6,6,0});SYNC;continue;}
            if(pieces==2){V;Mul(d,d,buf[42000],3072);SYNC;continue;}
            if(pitch==-1){V;Cast(fp,d,RoundMode::CAST_NONE,M*96);DW(V_MTE3);for(int jj=0;jj<6;jj++)DataCopy(a1[jj*M*16],fp[jj*16],DataCopyParams{(uint16_t)M,1,5,0});DW(V_MTE2);continue;}DW(V_MTE3);if(pitch==-2){DataCopy(z,d,h/2*f);DataCopy(z[36864],d[h/2*f],h/2*f);}else if(pitch>0){DataCopy(z,d,h*24);DataCopy(z[pitch],d[h*24],h*24);} else if(f==n)DataCopy(z[r*n],d,h*f);else DataCopy(z[r*n+q],d,DataCopyParams{(uint16_t)h,(uint16_t)(f/8),0,(uint16_t)((n-f)/8)});SYNC;
        }
    }
}
template<int M0,int K0,int N0,int I0,int P0,int S0,int F0,int A0,int C0>
__aicore__ __attribute__((noinline)) void shape(int z0,int x0,int w0,int b0){
    G z=ptr(z0),x=ptr(x0),w=ptr(w0),bias=ptr(b0);
    int m=M0,k=K0,n=N0;
    constexpr int pitch=0,inputs=I0,post=P0,feed=F0,swapA=A0,pieces=C0;
    constexpr bool slide=S0!=0;

    if(pitch)m*=2;
    int K=(k+15)&~15,N=n<16?16:n,T=(N==256||N==384)?128:N;
    GlobalTensor<half> B;B.SetGlobalBuffer((__gm__ half*)w.GetPhyAddr());
    LocalTensor<half> a1(TPosition::A1,(uint32_t)(F0==4?196608:pitch==-2?2*goff:0),32768),b1(TPosition::B1,65536,65536);
    LocalTensor<half> a2(TPosition::A2,0,32768),b2(TPosition::B2,0,32768);
    L c(TPosition::CO1,0,32768),u(TPosition::CO2,0,32768);
    L bb=buf[62464];
    DataCopy(b1,B,K*N);SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
    DataCopy(bb,bias,n);
    if constexpr(M0==256 && S0==1 && K0==144 && N0==48){
       // KDA P3. Both halves use the same L1 input and B2 weights.
       auto ph=buf[30720].ReinterpretCast<half>();
       if constexpr(F0!=4){
          L raw=buf[F0==5?37632:0];
          Duplicate(ph,(half)0,48);Duplicate(ph[12336],(half)0,48);
          DW(MTE2_V);V;Cast(ph[48],raw,RoundMode::CAST_NONE,12288);DW(V_MTE3);
          for(int j=0;j<3;j++)DataCopy(a1[j*4352],ph[j*16],DataCopyParams{258,1,2,0});
       }
       WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
       LoadData(b2,b1,LoadData2DParams{0,27,1,0,0,false,0});
       DW(MTE3_MTE1);
       MmadParams mm;mm.m=128;mm.k=144;mm.n=48;mm.cmatrixInitVal=true;
       for(int h=0;h<2;h++){
          if(h)DW(M_MTE1);
          for(int k0=0;k0<3;k0++)for(int g0=0;g0<3;g0++)
            LoadData(a2[k0*768+g0*256],a1[g0*4352+h*2048+k0*16],LoadData2DParams{0,8,1,0,8,false,0});
          DW(MTE1_M);Mmad(c[h*6144],a2,b2,mm);
       }
       DW(M_V);DW(MTE2_V);
       DataCopyEnhancedParams ep;ep.blockMode=BlockMode::BLOCK_MODE_MATRIX;
       DataCopy(u,c,DataCopyParams{1,48,0,0},ep);V;
       L out=buf[F0==4?49920:F0==5?37632:33000];
       for(int h=0;h<2;h++)for(int j=0;j<3;j++)for(int k0=0;k0<16;k0+=8)
          if constexpr(F0==1){Add(out[j*4096+h*2048+k0],u[h*6144+j*2048+k0],bb[j*16+k0],64,16,{2,2,0,16,16,0});}else{Add(out[h*6144+j*16+k0],u[h*6144+j*2048+k0],bb[j*16+k0],64,16,{6,2,0,48,16,0});}
       if constexpr(F0==1){V;}
       SYNC;return;
    }
    int step=(m==256 && K==48)?256:128; for(int r=0;r<m;r+=step){
        int h=m-r>step?step:m-r,M=(h+15)&~15;
        L raw=buf;
        auto fp=buf[M0==48 && K0==256 && N0==64?16000:pitch<0?22016:30720].ReinterpretCast<half>();

        if(inputs){
            if(inputs==5){
                slide4(args[4]);

            }else for(int l=0;l<(inputs==3?2:inputs);++l) DataCopy(raw[l*h*48],ptr(args[l])[r*48],h*48);
            if(inputs==3)Cast(fp[12288],raw[12288+r*48],RoundMode::CAST_NONE,6144);
            DW(MTE2_V);Cast(fp,raw,RoundMode::CAST_NONE,inputs==3?12288:h*K);DW(V_MTE3);
            if(I0==3&&r){DW(V_MTE2);DataCopy(buf[18432],ptr(left),12288);}
            for(int j=0;j<K/16;j++)DataCopy(a1[j*16*M],fp[(j/3)*h*48+(j%3)*16],DataCopyParams{(uint16_t)M,1,2,0});
        }else if(slide){
            if(!r&&F0!=4){
                if(F0==5)raw=buf[37632];else if(!feed)DataCopy(raw,x,12288);
                Duplicate(fp,(half)0,48);Duplicate(fp[12336],(half)0,48);
                DW(MTE2_V);V;
                Cast(fp[48],raw,RoundMode::CAST_NONE,12288);DW(V_MTE3);
                for(int j=0;j<3;j++)DataCopy(a1[j*4352],fp[j*16],DataCopyParams{258,1,2,0});
            }
        }else{
        if(pitch!=-2 && (K!=k||h!=M)){Duplicate(raw,0.f,M*K);SYNC;}
        if(pitch==-2){raw=buf[33000];}else if(pitch==-1){
            DataCopy(raw,x,(h/2)*K);DataCopy(raw[h/2*K],x[6144],(h/2)*K);
        }else if(pitch>0){
            for(int i=0;i<2;i++)
                DataCopy(raw[i*h/2*K],x[i*2048],DataCopyParams{(uint16_t)(h/2),(uint16_t)(k/8),0,(uint16_t)((K-k)/8)});
        }else if(M0==48 && K0==256 && N0==64){raw=buf[33000];}else if(pieces==2){raw=buf[46000];}else if(C0==1){raw=buf[33000];}else if constexpr(F0==3){if(x0==24576)raw=buf[37632];else DataCopy(raw,x[r*k],h*k);}else if(feed&&F0!=3){}else if(N0==8){Add(raw,buf[48000],buf[18432],12288);V;}else if(K==k) DataCopy(raw,x[r*k],h*k); else DataCopy(raw,x[r*k],DataCopyParams{(uint16_t)h,(uint16_t)(k/8),0,(uint16_t)((K-k)/8)});
        if(pitch!=-2){DW(MTE2_V);Cast(fp,raw,RoundMode::CAST_NONE,M*K);DW(V_MTE3);}

        if constexpr(M0==48 && K0==256 && N0==64){DataCopy(a1,fp,12288);}else if(swapA){for(int j=0;j<M;j+=16)DataCopy(a1[j*K],fp[j],DataCopyParams{(uint16_t)K,1,(uint16_t)(M/16-1),0});}
        else if(pitch!=-2)for(int j=0;j<K;j+=16)DataCopy(a1[j*M],fp[j],DataCopyParams{(uint16_t)M,1,(uint16_t)(K/16-1),0});
        }
        if(!r)WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
        DW(MTE3_MTE1);
        if(slide){
            for(int j=0;j<8;j++){
                for(int k0=0;k0<3;k0++){
                    LoadData(a2[j*2304+k0*768],a1[(j*16+r+k0)*16],LoadData2DParams{0,3,17,0,0,false,0});
                }
            }
        }else if(swapA){
           LoadData(a2,a1,LoadData2DParams{0,(uint8_t)(K*M/256),1,0,0,true,0});
        }else for(int j=0;j<M;j+=16)LoadData(a2[j*K],a1[j*16],LoadData2DParams{0,(uint8_t)(K/16),(uint16_t)(M/16),0,0,false,0});
        for(int q=0;q<N;q+=T){

            LoadData(b2,b1[q*K],LoadData2DParams{0,(uint8_t)(K*T/256),1,0,0,false,0});DW(MTE1_M);
            MmadParams p;p.m=M;p.n=T;p.k=K;p.cmatrixInitVal=true;
            Mmad(c,a2,b2,p);DW(M_V);
            DataCopyEnhancedParams ep;ep.blockMode=BlockMode::BLOCK_MODE_MATRIX;
            DataCopy(u,c,DataCopyParams{1,(uint16_t)(M*T/256),0,0},ep);
            L d=buf[I0==2?24576:F0==4?49920+r*48:F0==5?37632+r*48:slide&&P0==17?12288+r*48:I0==3?48000+r*48:P0==8?49920:F0==3?37632:F0==2?37760:(inputs==5?52000:33000)];
            V;
            int f=n==8?8:T;
            if constexpr(N0>=16 && M0%8==0 && N0<=240){
             if(h%8==0 && f%16==0 && f<=240 && h<=1024){
               for(int j=0;j<f;j+=16)for(int k8=0;k8<16;k8+=8)
                 Add(d[j+k8],u[j*M+k8],bb[q+j+k8],64,h/8,{(uint8_t)(f/8),2,0,(uint8_t)f,16,0});
             }else{
            for(int j=0;j<f;j+=16)for(int l=0;l<h;l+=128)
                Add(d[j+l*f],u[j*M+l*16],bb[q+j],(uint64_t)(f==8?8:16),(uint8_t)(h-l>128?128:h-l),BinaryRepeatParams{1,1,1,(uint8_t)(f/8),2,0});
             }
            }else{
            for(int j=0;j<f;j+=16)for(int l=0;l<h;l+=128)
                Add(d[j+l*f],u[j*M+l*16],bb[q+j],(uint64_t)(f==8?8:16),(uint8_t)(h-l>128?128:h-l),BinaryRepeatParams{1,1,1,(uint8_t)(f/8),2,0});
            }
            if(post){
                V;L tmp=buf[14000];int count=h*f;
                if(post==10){
                    Muls(tmp,d,0.7071067811865475f,count);V;
                    if(count>6144){Erf<float>(u,tmp,buf[50176].ReinterpretCast<uint8_t>(),6144);V;
                    Erf<float>(u[6144],tmp[6144],buf[50176].ReinterpretCast<uint8_t>(),6144);}
                    else Erf<float>(u,tmp,buf[50176].ReinterpretCast<uint8_t>(),count);V;
                    if(count==6144 && false){L half189=buf[46464];Duplicate(half189,0.5f,64);V;FusedMulAdd(u,half189,half189,64,96,{1,1,1,8,0,0});V;Mul(d,u,d,count);}else{Adds(u,u,1.f,count);V;Muls(u,u,0.5f,count);V;Mul(d,u,d,count);}
                }else if(post==8){
                    Muls(tmp,d,-1.f,count);Duplicate(u,1.f,count);V;
                    if(P0==8 && M0==256 && N0==48 && false){Exp(tmp,tmp,count);V;Adds(tmp,tmp,1.f,count);V;Reciprocal(d,tmp,count);V;Mul(tmp,tmp,d,count);V;Duplicate(u,2.f,64);V;Sub(tmp,u,tmp,64,192,{1,1,1,8,0,8});V;Mul(d,d,tmp,count);}else{Exp(tmp,tmp,count);V;Adds(tmp,tmp,1.f,count);V;Div(d,u,tmp,count);}
                }else{
                    LeakyRelu(d,d,0.01f,count);
                }
            }
            if(inputs==5){SYNC;continue;}
            if(pieces==1){V;
                DataCopy(buf[42000],d,DataCopyParams{64,6,6,0});DataCopy(buf[46000],d[48],DataCopyParams{64,6,6,0});SYNC;continue;}
            if(pieces==2){V;Mul(d,d,buf[42000],3072);SYNC;continue;}
            if(I0==2||F0>=4||I0==3||N0==8||N0==64||F0==2||P0==8||F0==3){SYNC;continue;}
            if(pitch==-1){V;Cast(fp,d,RoundMode::CAST_NONE,M*96);DW(V_MTE3);for(int jj=0;jj<6;jj++)DataCopy(a1[jj*M*16],fp[jj*16],DataCopyParams{(uint16_t)M,1,5,0});DW(V_MTE2);continue;}DW(V_MTE3);if(pitch==-2){DataCopy(z,d,h/2*f);DataCopy(z[36864],d[h/2*f],h/2*f);}else if(pitch>0){DataCopy(z,d,h*24);DataCopy(z[pitch],d[h*24],h*24);} else if(f==n)DataCopy(z[r*n],d,h*f);else DataCopy(z[r*n+q],d,DataCopyParams{(uint16_t)h,(uint16_t)(f/8),0,(uint16_t)((n-f)/8)});SYNC;
        }
    }
}


__aicore__ __attribute__((noinline)) void bands(int w0,int stride){
    LocalTensor<half> a1(TPosition::A1,0,32768),b1(TPosition::B1,65536,65536);
    LocalTensor<half> a2(TPosition::A2,0,32768),b2(TPosition::B2,0,32768);
    L c(TPosition::CO1,0,32768),u(TPosition::CO2,0,32768);
    L bb=buf[62000],out=buf[33000];
    auto fp=buf[16384].ReinterpretCast<half>();
    GlobalTensor<half> B;B.SetGlobalBuffer((__gm__ half*)ptr(w0).GetPhyAddr());
    Duplicate(buf,0.f,12288);
DataCopy(b1[0],B[0],768);DataCopy(bb[0],ptr(w0+384),48);
DataCopy(b1[768],B[864],768);DataCopy(bb[48],ptr(w0+816),48);
DataCopy(b1[1536],B[1728],1536);DataCopy(bb[96],ptr(w0+1632),48);
DataCopy(b1[3072],B[3360],1536);DataCopy(bb[144],ptr(w0+2448),48);
DataCopy(b1[4608],B[4992],2304);DataCopy(bb[192],ptr(w0+3648),48);
DataCopy(b1[6912],B[7392],2304);DataCopy(bb[240],ptr(w0+4848),48);
DW(V_MTE2);
DataCopy(buf[0],ptr(0),DataCopyParams{64,1,0,1});
DataCopy(buf[1024],ptr(2048),DataCopyParams{64,1,0,1});
DataCopy(buf[2048],ptr(512),DataCopyParams{32,2,0,0});
DataCopy(buf[2560],ptr(2560),DataCopyParams{32,2,0,0});
DataCopy(buf[3072],ptr(1024),DataCopyParams{12,3,0,1});
DataCopy(buf[3456],ptr(3072),DataCopyParams{12,3,0,1});
DataCopy(buf[4096],ptr(1312),DataCopyParams{11,4,0,0});
DataCopy(buf[4448],ptr(3360),DataCopyParams{11,4,0,0});
DataCopy(buf[5120],ptr(1664),DataCopyParams{6,5,0,1});
DataCopy(buf[5408],ptr(3712),DataCopyParams{6,5,0,1});
DataCopy(buf[5888],ptr(1904),DataCopyParams{3,6,0,0});
DataCopy(buf[6032],ptr(3952),DataCopyParams{3,6,0,0});
DW(MTE2_V);Cast(fp,buf,RoundMode::CAST_NONE,6656);DW(V_MTE3);
DataCopy(a1[0],fp[0],DataCopyParams{128,1,0,0});
DataCopy(a1[2048],fp[2048],DataCopyParams{64,1,0,0});
DataCopy(a1[3072],fp[3072],DataCopyParams{32,1,1,0});
DataCopy(a1[3584],fp[3088],DataCopyParams{32,1,1,0});
DataCopy(a1[4096],fp[4096],DataCopyParams{32,1,1,0});
DataCopy(a1[4608],fp[4112],DataCopyParams{32,1,1,0});
DataCopy(a1[5120],fp[5120],DataCopyParams{16,1,2,0});
DataCopy(a1[5376],fp[5136],DataCopyParams{16,1,2,0});
DataCopy(a1[5632],fp[5152],DataCopyParams{16,1,2,0});
DataCopy(a1[5888],fp[5888],DataCopyParams{16,1,2,0});
DataCopy(a1[6144],fp[5904],DataCopyParams{16,1,2,0});
DataCopy(a1[6400],fp[5920],DataCopyParams{16,1,2,0});
DW(MTE3_MTE1);DW(MTE2_MTE1);
LoadData(a2[0],a1[0],LoadData2DParams{0,1,8,0,0,false,0});
LoadData(a2[256],a1[256],LoadData2DParams{0,1,8,0,0,false,0});
LoadData(a2[512],a1[512],LoadData2DParams{0,1,8,0,0,false,0});
LoadData(a2[768],a1[768],LoadData2DParams{0,1,8,0,0,false,0});
LoadData(a2[1024],a1[1024],LoadData2DParams{0,1,8,0,0,false,0});
LoadData(a2[1280],a1[1280],LoadData2DParams{0,1,8,0,0,false,0});
LoadData(a2[1536],a1[1536],LoadData2DParams{0,1,8,0,0,false,0});
LoadData(a2[1792],a1[1792],LoadData2DParams{0,1,8,0,0,false,0});
LoadData(b2[0],b1[0],LoadData2DParams{0,3,1,0,0,false,0});
DW(MTE1_M);{MmadParams mp;mp.m=128;mp.n=48;mp.k=16;mp.cmatrixInitVal=true;Mmad(c[0],a2[0],b2[0],mp);}
LoadData(a2[2048],a1[2048],LoadData2DParams{0,1,4,0,0,false,0});
LoadData(a2[2304],a1[2304],LoadData2DParams{0,1,4,0,0,false,0});
LoadData(a2[2560],a1[2560],LoadData2DParams{0,1,4,0,0,false,0});
LoadData(a2[2816],a1[2816],LoadData2DParams{0,1,4,0,0,false,0});
LoadData(b2[768],b1[768],LoadData2DParams{0,3,1,0,0,false,0});
DW(MTE1_M);{MmadParams mp;mp.m=64;mp.n=48;mp.k=16;mp.cmatrixInitVal=true;Mmad(c[6144],a2[2048],b2[768],mp);}
LoadData(a2[3072],a1[3072],LoadData2DParams{0,2,2,0,0,false,0});
LoadData(a2[3584],a1[3328],LoadData2DParams{0,2,2,0,0,false,0});
LoadData(b2[1536],b1[1536],LoadData2DParams{0,6,1,0,0,false,0});
DW(MTE1_M);{MmadParams mp;mp.m=32;mp.n=48;mp.k=32;mp.cmatrixInitVal=true;Mmad(c[9216],a2[3072],b2[1536],mp);}
LoadData(a2[4096],a1[4096],LoadData2DParams{0,2,2,0,0,false,0});
LoadData(a2[4608],a1[4352],LoadData2DParams{0,2,2,0,0,false,0});
LoadData(b2[3072],b1[3072],LoadData2DParams{0,6,1,0,0,false,0});
DW(MTE1_M);{MmadParams mp;mp.m=32;mp.n=48;mp.k=32;mp.cmatrixInitVal=true;Mmad(c[10752],a2[4096],b2[3072],mp);}
LoadData(a2[5120],a1[5120],LoadData2DParams{0,3,1,0,0,false,0});
LoadData(b2[4608],b1[4608],LoadData2DParams{0,9,1,0,0,false,0});
DW(MTE1_M);{MmadParams mp;mp.m=16;mp.n=48;mp.k=48;mp.cmatrixInitVal=true;Mmad(c[12288],a2[5120],b2[4608],mp);}
LoadData(a2[5888],a1[5888],LoadData2DParams{0,3,1,0,0,false,0});
LoadData(b2[6912],b1[6912],LoadData2DParams{0,9,1,0,0,false,0});
DW(MTE1_M);{MmadParams mp;mp.m=16;mp.n=48;mp.k=48;mp.cmatrixInitVal=true;Mmad(c[13056],a2[5888],b2[6912],mp);}
DW(M_V);DataCopyEnhancedParams ep;ep.blockMode=BlockMode::BLOCK_MODE_MATRIX;
DataCopy(u,c,DataCopyParams{1,54,0,0},ep);V;
Add(out[0],u[0],bb[0],(uint64_t)16,(uint8_t)64,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[16],u[2048],bb[16],(uint64_t)16,(uint8_t)64,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[32],u[4096],bb[32],(uint64_t)16,(uint8_t)64,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[6144],u[1024],bb[0],(uint64_t)16,(uint8_t)64,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[6160],u[3072],bb[16],(uint64_t)16,(uint8_t)64,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[6176],u[5120],bb[32],(uint64_t)16,(uint8_t)64,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[3072],u[6144],bb[48],(uint64_t)16,(uint8_t)32,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[3088],u[7168],bb[64],(uint64_t)16,(uint8_t)32,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[3104],u[8192],bb[80],(uint64_t)16,(uint8_t)32,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[9216],u[6656],bb[48],(uint64_t)16,(uint8_t)32,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[9232],u[7680],bb[64],(uint64_t)16,(uint8_t)32,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[9248],u[8704],bb[80],(uint64_t)16,(uint8_t)32,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[4608],u[9216],bb[96],(uint64_t)16,(uint8_t)12,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[4624],u[9728],bb[112],(uint64_t)16,(uint8_t)12,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[4640],u[10240],bb[128],(uint64_t)16,(uint8_t)12,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[10752],u[9408],bb[96],(uint64_t)16,(uint8_t)12,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[10768],u[9920],bb[112],(uint64_t)16,(uint8_t)12,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[10784],u[10432],bb[128],(uint64_t)16,(uint8_t)12,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[5184],u[10752],bb[144],(uint64_t)16,(uint8_t)11,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[5200],u[11264],bb[160],(uint64_t)16,(uint8_t)11,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[5216],u[11776],bb[176],(uint64_t)16,(uint8_t)11,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[11328],u[10928],bb[144],(uint64_t)16,(uint8_t)11,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[11344],u[11440],bb[160],(uint64_t)16,(uint8_t)11,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[11360],u[11952],bb[176],(uint64_t)16,(uint8_t)11,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[5712],u[12288],bb[192],(uint64_t)16,(uint8_t)6,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[5728],u[12544],bb[208],(uint64_t)16,(uint8_t)6,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[5744],u[12800],bb[224],(uint64_t)16,(uint8_t)6,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[11856],u[12384],bb[192],(uint64_t)16,(uint8_t)6,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[11872],u[12640],bb[208],(uint64_t)16,(uint8_t)6,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[11888],u[12896],bb[224],(uint64_t)16,(uint8_t)6,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[6000],u[13056],bb[240],(uint64_t)16,(uint8_t)3,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[6016],u[13312],bb[256],(uint64_t)16,(uint8_t)3,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[6032],u[13568],bb[272],(uint64_t)16,(uint8_t)3,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[12144],u[13104],bb[240],(uint64_t)16,(uint8_t)3,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[12160],u[13360],bb[256],(uint64_t)16,(uint8_t)3,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[12176],u[13616],bb[272],(uint64_t)16,(uint8_t)3,BinaryRepeatParams{1,1,1,6,2,0});
DW(V_MTE3);DataCopy(ptr(4096),out,6144);DataCopy(ptr(4096+stride),out[6144],6144);SYNC;}
__aicore__ __attribute__((noinline)) void bands2(int w0,int stride){
    LocalTensor<half> a1(TPosition::A1,0,32768),b1(TPosition::B1,65536,65536);
    LocalTensor<half> a2(TPosition::A2,0,32768),b2(TPosition::B2,0,32768);
    L c(TPosition::CO1,0,32768),u(TPosition::CO2,0,32768);
    L bb=buf[62000],out=buf[33000];
    auto fp=buf[16384].ReinterpretCast<half>();
    GlobalTensor<half> B;B.SetGlobalBuffer((__gm__ half*)ptr(w0).GetPhyAddr());
    Duplicate(buf,0.f,12288);
DataCopy(b1[0],B[0],768);DataCopy(bb[0],ptr(w0+384),48);
DataCopy(b1[768],B[864],768);DataCopy(bb[48],ptr(w0+816),48);
DataCopy(b1[1536],B[1728],1536);DataCopy(bb[96],ptr(w0+1632),48);
DataCopy(b1[3072],B[3360],1536);DataCopy(bb[144],ptr(w0+2448),48);
DataCopy(b1[4608],B[4992],2304);DataCopy(bb[192],ptr(w0+3648),48);
DataCopy(b1[6912],B[7392],2304);DataCopy(bb[240],ptr(w0+4848),48);
DW(V_MTE2);
DataCopy(buf[0],ptr(0),DataCopyParams{64,1,0,1});
DataCopy(buf[1024],ptr(2048),DataCopyParams{64,1,0,1});
DataCopy(buf[2048],ptr(512),DataCopyParams{32,2,0,0});
DataCopy(buf[2560],ptr(2560),DataCopyParams{32,2,0,0});
DataCopy(buf[3072],ptr(1024),DataCopyParams{12,3,0,1});
DataCopy(buf[3456],ptr(3072),DataCopyParams{12,3,0,1});
DataCopy(buf[4096],ptr(1312),DataCopyParams{11,4,0,0});
DataCopy(buf[4448],ptr(3360),DataCopyParams{11,4,0,0});
DataCopy(buf[5120],ptr(1664),DataCopyParams{6,5,0,1});
DataCopy(buf[5408],ptr(3712),DataCopyParams{6,5,0,1});
DataCopy(buf[5888],ptr(1904),DataCopyParams{3,6,0,0});
DataCopy(buf[6032],ptr(3952),DataCopyParams{3,6,0,0});
DW(MTE2_V);Cast(fp,buf,RoundMode::CAST_NONE,6656);DW(V_MTE3);
DataCopy(a1[0],fp[0],DataCopyParams{128,1,0,0});
DataCopy(a1[2048],fp[2048],DataCopyParams{64,1,0,0});
DataCopy(a1[3072],fp[3072],DataCopyParams{32,1,1,0});
DataCopy(a1[3584],fp[3088],DataCopyParams{32,1,1,0});
DataCopy(a1[4096],fp[4096],DataCopyParams{32,1,1,0});
DataCopy(a1[4608],fp[4112],DataCopyParams{32,1,1,0});
DataCopy(a1[5120],fp[5120],DataCopyParams{16,1,2,0});
DataCopy(a1[5376],fp[5136],DataCopyParams{16,1,2,0});
DataCopy(a1[5632],fp[5152],DataCopyParams{16,1,2,0});
DataCopy(a1[5888],fp[5888],DataCopyParams{16,1,2,0});
DataCopy(a1[6144],fp[5904],DataCopyParams{16,1,2,0});
DataCopy(a1[6400],fp[5920],DataCopyParams{16,1,2,0});

 auto low233=buf[20480].ReinterpretCast<half>();
 GlobalTensor<half> R;R.SetGlobalBuffer((__gm__ half*)ptr(338926552).GetPhyAddr());
 DataCopy(b1[9216],R,9216);
 L tmp=buf[18000];
 Cast(buf[8192],fp,RoundMode::CAST_NONE,6656);V;Sub(buf,buf,buf[8192],6656);V;
 Muls(buf,buf,1024.f,6656);V;Cast(low233,buf,RoundMode::CAST_NONE,6656);DW(V_MTE3);
 DataCopy(a1[6656],low233[0],DataCopyParams{128,1,0,0});
DataCopy(a1[8704],low233[2048],DataCopyParams{64,1,0,0});
DataCopy(a1[9728],low233[3072],DataCopyParams{32,1,1,0});
DataCopy(a1[10240],low233[3088],DataCopyParams{32,1,1,0});
DataCopy(a1[10752],low233[4096],DataCopyParams{32,1,1,0});
DataCopy(a1[11264],low233[4112],DataCopyParams{32,1,1,0});
DataCopy(a1[11776],low233[5120],DataCopyParams{16,1,2,0});
DataCopy(a1[12032],low233[5136],DataCopyParams{16,1,2,0});
DataCopy(a1[12288],low233[5152],DataCopyParams{16,1,2,0});
DataCopy(a1[12544],low233[5888],DataCopyParams{16,1,2,0});
DataCopy(a1[12800],low233[5904],DataCopyParams{16,1,2,0});
DataCopy(a1[13056],low233[5920],DataCopyParams{16,1,2,0});
DW(MTE3_MTE1);DW(MTE2_MTE1);
LoadData(a2[6656],a1[6656],LoadData2DParams{0,1,8,0,0,false,0});
LoadData(a2[6912],a1[6912],LoadData2DParams{0,1,8,0,0,false,0});
LoadData(a2[7168],a1[7168],LoadData2DParams{0,1,8,0,0,false,0});
LoadData(a2[7424],a1[7424],LoadData2DParams{0,1,8,0,0,false,0});
LoadData(a2[7680],a1[7680],LoadData2DParams{0,1,8,0,0,false,0});
LoadData(a2[7936],a1[7936],LoadData2DParams{0,1,8,0,0,false,0});
LoadData(a2[8192],a1[8192],LoadData2DParams{0,1,8,0,0,false,0});
LoadData(a2[8448],a1[8448],LoadData2DParams{0,1,8,0,0,false,0});
LoadData(b2[9216],b1[9216],LoadData2DParams{0,3,1,0,0,false,0});
LoadData(a2[8704],a1[8704],LoadData2DParams{0,1,4,0,0,false,0});
LoadData(a2[8960],a1[8960],LoadData2DParams{0,1,4,0,0,false,0});
LoadData(a2[9216],a1[9216],LoadData2DParams{0,1,4,0,0,false,0});
LoadData(a2[9472],a1[9472],LoadData2DParams{0,1,4,0,0,false,0});
LoadData(b2[9984],b1[9984],LoadData2DParams{0,3,1,0,0,false,0});
LoadData(a2[9728],a1[9728],LoadData2DParams{0,2,2,0,0,false,0});
LoadData(a2[10240],a1[9984],LoadData2DParams{0,2,2,0,0,false,0});
LoadData(b2[10752],b1[10752],LoadData2DParams{0,6,1,0,0,false,0});
LoadData(a2[10752],a1[10752],LoadData2DParams{0,2,2,0,0,false,0});
LoadData(a2[11264],a1[11008],LoadData2DParams{0,2,2,0,0,false,0});
LoadData(b2[12288],b1[12288],LoadData2DParams{0,6,1,0,0,false,0});
LoadData(a2[11776],a1[11776],LoadData2DParams{0,3,1,0,0,false,0});
LoadData(b2[13824],b1[13824],LoadData2DParams{0,9,1,0,0,false,0});
LoadData(a2[12544],a1[12544],LoadData2DParams{0,3,1,0,0,false,0});
LoadData(b2[16128],b1[16128],LoadData2DParams{0,9,1,0,0,false,0});
LoadData(a2[0],a1[0],LoadData2DParams{0,1,8,0,0,false,0});
LoadData(a2[256],a1[256],LoadData2DParams{0,1,8,0,0,false,0});
LoadData(a2[512],a1[512],LoadData2DParams{0,1,8,0,0,false,0});
LoadData(a2[768],a1[768],LoadData2DParams{0,1,8,0,0,false,0});
LoadData(a2[1024],a1[1024],LoadData2DParams{0,1,8,0,0,false,0});
LoadData(a2[1280],a1[1280],LoadData2DParams{0,1,8,0,0,false,0});
LoadData(a2[1536],a1[1536],LoadData2DParams{0,1,8,0,0,false,0});
LoadData(a2[1792],a1[1792],LoadData2DParams{0,1,8,0,0,false,0});
LoadData(b2[0],b1[0],LoadData2DParams{0,3,1,0,0,false,0});
LoadData(a2[2048],a1[2048],LoadData2DParams{0,1,4,0,0,false,0});
LoadData(a2[2304],a1[2304],LoadData2DParams{0,1,4,0,0,false,0});
LoadData(a2[2560],a1[2560],LoadData2DParams{0,1,4,0,0,false,0});
LoadData(a2[2816],a1[2816],LoadData2DParams{0,1,4,0,0,false,0});
LoadData(b2[768],b1[768],LoadData2DParams{0,3,1,0,0,false,0});
LoadData(a2[3072],a1[3072],LoadData2DParams{0,2,2,0,0,false,0});
LoadData(a2[3584],a1[3328],LoadData2DParams{0,2,2,0,0,false,0});
LoadData(b2[1536],b1[1536],LoadData2DParams{0,6,1,0,0,false,0});
LoadData(a2[4096],a1[4096],LoadData2DParams{0,2,2,0,0,false,0});
LoadData(a2[4608],a1[4352],LoadData2DParams{0,2,2,0,0,false,0});
LoadData(b2[3072],b1[3072],LoadData2DParams{0,6,1,0,0,false,0});
LoadData(a2[5120],a1[5120],LoadData2DParams{0,3,1,0,0,false,0});
LoadData(b2[4608],b1[4608],LoadData2DParams{0,9,1,0,0,false,0});
LoadData(a2[5888],a1[5888],LoadData2DParams{0,3,1,0,0,false,0});
LoadData(b2[6912],b1[6912],LoadData2DParams{0,9,1,0,0,false,0});
DW(MTE1_M);{MmadParams mp;mp.m=128;mp.n=48;mp.k=16;mp.cmatrixInitVal=true;Mmad(c[0],a2[6656],b2[0],mp);}
DW(MTE1_M);{MmadParams mp;mp.m=64;mp.n=48;mp.k=16;mp.cmatrixInitVal=true;Mmad(c[6144],a2[8704],b2[768],mp);}
DW(MTE1_M);{MmadParams mp;mp.m=32;mp.n=48;mp.k=32;mp.cmatrixInitVal=true;Mmad(c[9216],a2[9728],b2[1536],mp);}
DW(MTE1_M);{MmadParams mp;mp.m=32;mp.n=48;mp.k=32;mp.cmatrixInitVal=true;Mmad(c[10752],a2[10752],b2[3072],mp);}
DW(MTE1_M);{MmadParams mp;mp.m=16;mp.n=48;mp.k=48;mp.cmatrixInitVal=true;Mmad(c[12288],a2[11776],b2[4608],mp);}
DW(MTE1_M);{MmadParams mp;mp.m=16;mp.n=48;mp.k=48;mp.cmatrixInitVal=true;Mmad(c[13056],a2[12544],b2[6912],mp);}
PipeBarrier<PIPE_M>();
DW(MTE1_M);{MmadParams mp;mp.m=128;mp.n=48;mp.k=16;mp.cmatrixInitVal=false;Mmad(c[0],a2[0],b2[9216],mp);}
DW(MTE1_M);{MmadParams mp;mp.m=64;mp.n=48;mp.k=16;mp.cmatrixInitVal=false;Mmad(c[6144],a2[2048],b2[9984],mp);}
DW(MTE1_M);{MmadParams mp;mp.m=32;mp.n=48;mp.k=32;mp.cmatrixInitVal=false;Mmad(c[9216],a2[3072],b2[10752],mp);}
DW(MTE1_M);{MmadParams mp;mp.m=32;mp.n=48;mp.k=32;mp.cmatrixInitVal=false;Mmad(c[10752],a2[4096],b2[12288],mp);}
DW(MTE1_M);{MmadParams mp;mp.m=16;mp.n=48;mp.k=48;mp.cmatrixInitVal=false;Mmad(c[12288],a2[5120],b2[13824],mp);}
DW(MTE1_M);{MmadParams mp;mp.m=16;mp.n=48;mp.k=48;mp.cmatrixInitVal=false;Mmad(c[13056],a2[5888],b2[16128],mp);}
DW(M_V);DataCopyEnhancedParams ep;ep.blockMode=BlockMode::BLOCK_MODE_MATRIX;
DataCopy(u,c,DataCopyParams{1,54,0,0},ep);V;
Muls(tmp,u,0.0009765625f,13824);DW(V_M);
 DW(MTE1_M);{MmadParams mp;mp.m=128;mp.n=48;mp.k=16;mp.cmatrixInitVal=true;Mmad(c[0],a2[0],b2[0],mp);}
DW(MTE1_M);{MmadParams mp;mp.m=64;mp.n=48;mp.k=16;mp.cmatrixInitVal=true;Mmad(c[6144],a2[2048],b2[768],mp);}
DW(MTE1_M);{MmadParams mp;mp.m=32;mp.n=48;mp.k=32;mp.cmatrixInitVal=true;Mmad(c[9216],a2[3072],b2[1536],mp);}
DW(MTE1_M);{MmadParams mp;mp.m=32;mp.n=48;mp.k=32;mp.cmatrixInitVal=true;Mmad(c[10752],a2[4096],b2[3072],mp);}
DW(MTE1_M);{MmadParams mp;mp.m=16;mp.n=48;mp.k=48;mp.cmatrixInitVal=true;Mmad(c[12288],a2[5120],b2[4608],mp);}
DW(MTE1_M);{MmadParams mp;mp.m=16;mp.n=48;mp.k=48;mp.cmatrixInitVal=true;Mmad(c[13056],a2[5888],b2[6912],mp);}DW(M_V);DataCopy(u,c,DataCopyParams{1,54,0,0},ep);V;Add(u,u,tmp,13824);V;
 Add(out[0],u[0],bb[0],(uint64_t)16,(uint8_t)64,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[16],u[2048],bb[16],(uint64_t)16,(uint8_t)64,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[32],u[4096],bb[32],(uint64_t)16,(uint8_t)64,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[6144],u[1024],bb[0],(uint64_t)16,(uint8_t)64,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[6160],u[3072],bb[16],(uint64_t)16,(uint8_t)64,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[6176],u[5120],bb[32],(uint64_t)16,(uint8_t)64,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[3072],u[6144],bb[48],(uint64_t)16,(uint8_t)32,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[3088],u[7168],bb[64],(uint64_t)16,(uint8_t)32,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[3104],u[8192],bb[80],(uint64_t)16,(uint8_t)32,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[9216],u[6656],bb[48],(uint64_t)16,(uint8_t)32,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[9232],u[7680],bb[64],(uint64_t)16,(uint8_t)32,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[9248],u[8704],bb[80],(uint64_t)16,(uint8_t)32,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[4608],u[9216],bb[96],(uint64_t)16,(uint8_t)12,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[4624],u[9728],bb[112],(uint64_t)16,(uint8_t)12,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[4640],u[10240],bb[128],(uint64_t)16,(uint8_t)12,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[10752],u[9408],bb[96],(uint64_t)16,(uint8_t)12,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[10768],u[9920],bb[112],(uint64_t)16,(uint8_t)12,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[10784],u[10432],bb[128],(uint64_t)16,(uint8_t)12,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[5184],u[10752],bb[144],(uint64_t)16,(uint8_t)11,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[5200],u[11264],bb[160],(uint64_t)16,(uint8_t)11,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[5216],u[11776],bb[176],(uint64_t)16,(uint8_t)11,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[11328],u[10928],bb[144],(uint64_t)16,(uint8_t)11,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[11344],u[11440],bb[160],(uint64_t)16,(uint8_t)11,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[11360],u[11952],bb[176],(uint64_t)16,(uint8_t)11,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[5712],u[12288],bb[192],(uint64_t)16,(uint8_t)6,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[5728],u[12544],bb[208],(uint64_t)16,(uint8_t)6,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[5744],u[12800],bb[224],(uint64_t)16,(uint8_t)6,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[11856],u[12384],bb[192],(uint64_t)16,(uint8_t)6,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[11872],u[12640],bb[208],(uint64_t)16,(uint8_t)6,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[11888],u[12896],bb[224],(uint64_t)16,(uint8_t)6,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[6000],u[13056],bb[240],(uint64_t)16,(uint8_t)3,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[6016],u[13312],bb[256],(uint64_t)16,(uint8_t)3,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[6032],u[13568],bb[272],(uint64_t)16,(uint8_t)3,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[12144],u[13104],bb[240],(uint64_t)16,(uint8_t)3,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[12160],u[13360],bb[256],(uint64_t)16,(uint8_t)3,BinaryRepeatParams{1,1,1,6,2,0});
Add(out[12176],u[13616],bb[272],(uint64_t)16,(uint8_t)3,BinaryRepeatParams{1,1,1,6,2,0});
DW(V_MTE3);DataCopy(ptr(4096),out,6144);DataCopy(ptr(4096+stride),out[6144],6144);SYNC;}
int goff=0;
__aicore__ __attribute__((noinline)) void geluBands(){
    LocalTensor<half> a1(TPosition::A1,0,32768),b1(TPosition::B1,65536,32768);
    LocalTensor<half> a2(TPosition::A2,0,32768),b2(TPosition::B2,0,32768);
    L c(TPosition::CO1,0,32768),u(TPosition::CO2,0,32768);
    L bb=buf[56000],out=buf[27648];
    auto fp=buf[16384].ReinterpretCast<half>();
    GlobalTensor<half> B;B.SetGlobalBuffer((__gm__ half*)ptr(337162696).GetPhyAddr());
    Duplicate(fp,(half)0,9216);DW(V_MTE3);DataCopy(a1[9216],fp,4608);DataCopy(a1[18432],fp,9216);DW(MTE3_V);
    DataCopy(buf,ptr(0),12288);DW(MTE2_V);Muls(buf,buf,1024.f,12288);V;Cast(fp,buf,RoundMode::CAST_NONE,12288);
DataCopy(b1[0],B[0],4608);DataCopy(bb[0],ptr(337165000),96);
DataCopy(b1[4608],B[9504],4608);DataCopy(bb[96],ptr(337169752),96);
DataCopy(b1[9216],B[23712],4608);DataCopy(bb[192],ptr(337176856),96);
DataCopy(b1[13824],B[42624],4608);DataCopy(bb[288],ptr(337186312),96);
DataCopy(b1[18432],B[66240],4608);DataCopy(bb[384],ptr(337198120),96);
DataCopy(b1[23040],B[94560],4608);DataCopy(bb[480],ptr(337212280),96);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
    {LocalTensor<half> b1(TPosition::B1,131072,96768);L bb=buf[63104];
    GlobalTensor<half> B;B.SetGlobalBuffer((__gm__ half*)ptr(337165096).GetPhyAddr());
DataCopy(b1[0],B[0],4608);DataCopy(bb[0],ptr(337167400),48);
DataCopy(b1[4608],B[9504],9216);DataCopy(bb[48],ptr(337174456),96);
DataCopy(b1[13824],B[23712],13824);DataCopy(bb[144],ptr(337183864),144);
DataCopy(b1[27648],B[42624],18432);DataCopy(bb[288],ptr(337195624),192);
DataCopy(b1[46080],B[66240],23040);DataCopy(bb[480],ptr(337209736),240);
DataCopy(b1[69120],B[94560],27648);DataCopy(bb[720],ptr(337226200),288);
}
DW(V_MTE3);
DataCopy(a1[0],fp[0],DataCopyParams{64,1,2,0});
DataCopy(a1[2048],fp[16],DataCopyParams{64,1,2,0});
DataCopy(a1[4096],fp[32],DataCopyParams{64,1,2,0});
DataCopy(a1[1024],fp[6144],DataCopyParams{64,1,2,0});
DataCopy(a1[3072],fp[6160],DataCopyParams{64,1,2,0});
DataCopy(a1[5120],fp[6176],DataCopyParams{64,1,2,0});
DataCopy(a1[6144],fp[3072],DataCopyParams{32,1,2,0});
DataCopy(a1[7168],fp[3088],DataCopyParams{32,1,2,0});
DataCopy(a1[8192],fp[3104],DataCopyParams{32,1,2,0});
DataCopy(a1[6656],fp[9216],DataCopyParams{32,1,2,0});
DataCopy(a1[7680],fp[9232],DataCopyParams{32,1,2,0});
DataCopy(a1[8704],fp[9248],DataCopyParams{32,1,2,0});
DataCopy(a1[9216],fp[4608],DataCopyParams{12,1,2,0});
DataCopy(a1[9728],fp[4624],DataCopyParams{12,1,2,0});
DataCopy(a1[10240],fp[4640],DataCopyParams{12,1,2,0});
DataCopy(a1[9408],fp[10752],DataCopyParams{12,1,2,0});
DataCopy(a1[9920],fp[10768],DataCopyParams{12,1,2,0});
DataCopy(a1[10432],fp[10784],DataCopyParams{12,1,2,0});
DataCopy(a1[10752],fp[5184],DataCopyParams{11,1,2,0});
DataCopy(a1[11264],fp[5200],DataCopyParams{11,1,2,0});
DataCopy(a1[11776],fp[5216],DataCopyParams{11,1,2,0});
DataCopy(a1[10928],fp[11328],DataCopyParams{11,1,2,0});
DataCopy(a1[11440],fp[11344],DataCopyParams{11,1,2,0});
DataCopy(a1[11952],fp[11360],DataCopyParams{11,1,2,0});
DataCopy(a1[12288],fp[5712],DataCopyParams{6,1,2,0});
DataCopy(a1[12544],fp[5728],DataCopyParams{6,1,2,0});
DataCopy(a1[12800],fp[5744],DataCopyParams{6,1,2,0});
DataCopy(a1[12384],fp[11856],DataCopyParams{6,1,2,0});
DataCopy(a1[12640],fp[11872],DataCopyParams{6,1,2,0});
DataCopy(a1[12896],fp[11888],DataCopyParams{6,1,2,0});
DataCopy(a1[13056],fp[6000],DataCopyParams{3,1,2,0});
DataCopy(a1[13312],fp[6016],DataCopyParams{3,1,2,0});
DataCopy(a1[13568],fp[6032],DataCopyParams{3,1,2,0});
DataCopy(a1[13104],fp[12144],DataCopyParams{3,1,2,0});
DataCopy(a1[13360],fp[12160],DataCopyParams{3,1,2,0});
DataCopy(a1[13616],fp[12176],DataCopyParams{3,1,2,0});
auto lp231=buf.ReinterpretCast<half>();L residual=buf[27648];
    Cast(residual,fp,RoundMode::CAST_NONE,12288);V;Sub(residual,buf,residual,12288);V;
    Cast(lp231,residual,RoundMode::CAST_NONE,12288);DW(V_MTE3);
    GlobalTensor<half> loW;loW.SetGlobalBuffer((__gm__ half*)ptr(339824504).GetPhyAddr());
    LocalTensor<half> lowB(TPosition::B1,327680,27648);DataCopy(lowB,loW,27648);
DataCopy(a1[13824+0],lp231[0],DataCopyParams{64,1,2,0});
DataCopy(a1[13824+2048],lp231[16],DataCopyParams{64,1,2,0});
DataCopy(a1[13824+4096],lp231[32],DataCopyParams{64,1,2,0});
DataCopy(a1[13824+1024],lp231[6144],DataCopyParams{64,1,2,0});
DataCopy(a1[13824+3072],lp231[6160],DataCopyParams{64,1,2,0});
DataCopy(a1[13824+5120],lp231[6176],DataCopyParams{64,1,2,0});
DataCopy(a1[13824+6144],lp231[3072],DataCopyParams{32,1,2,0});
DataCopy(a1[13824+7168],lp231[3088],DataCopyParams{32,1,2,0});
DataCopy(a1[13824+8192],lp231[3104],DataCopyParams{32,1,2,0});
DataCopy(a1[13824+6656],lp231[9216],DataCopyParams{32,1,2,0});
DataCopy(a1[13824+7680],lp231[9232],DataCopyParams{32,1,2,0});
DataCopy(a1[13824+8704],lp231[9248],DataCopyParams{32,1,2,0});
DataCopy(a1[13824+9216],lp231[4608],DataCopyParams{12,1,2,0});
DataCopy(a1[13824+9728],lp231[4624],DataCopyParams{12,1,2,0});
DataCopy(a1[13824+10240],lp231[4640],DataCopyParams{12,1,2,0});
DataCopy(a1[13824+9408],lp231[10752],DataCopyParams{12,1,2,0});
DataCopy(a1[13824+9920],lp231[10768],DataCopyParams{12,1,2,0});
DataCopy(a1[13824+10432],lp231[10784],DataCopyParams{12,1,2,0});
DataCopy(a1[13824+10752],lp231[5184],DataCopyParams{11,1,2,0});
DataCopy(a1[13824+11264],lp231[5200],DataCopyParams{11,1,2,0});
DataCopy(a1[13824+11776],lp231[5216],DataCopyParams{11,1,2,0});
DataCopy(a1[13824+10928],lp231[11328],DataCopyParams{11,1,2,0});
DataCopy(a1[13824+11440],lp231[11344],DataCopyParams{11,1,2,0});
DataCopy(a1[13824+11952],lp231[11360],DataCopyParams{11,1,2,0});
DataCopy(a1[13824+12288],lp231[5712],DataCopyParams{6,1,2,0});
DataCopy(a1[13824+12544],lp231[5728],DataCopyParams{6,1,2,0});
DataCopy(a1[13824+12800],lp231[5744],DataCopyParams{6,1,2,0});
DataCopy(a1[13824+12384],lp231[11856],DataCopyParams{6,1,2,0});
DataCopy(a1[13824+12640],lp231[11872],DataCopyParams{6,1,2,0});
DataCopy(a1[13824+12896],lp231[11888],DataCopyParams{6,1,2,0});
DataCopy(a1[13824+13056],lp231[6000],DataCopyParams{3,1,2,0});
DataCopy(a1[13824+13312],lp231[6016],DataCopyParams{3,1,2,0});
DataCopy(a1[13824+13568],lp231[6032],DataCopyParams{3,1,2,0});
DataCopy(a1[13824+13104],lp231[12144],DataCopyParams{3,1,2,0});
DataCopy(a1[13824+13360],lp231[12160],DataCopyParams{3,1,2,0});
DataCopy(a1[13824+13616],lp231[12176],DataCopyParams{3,1,2,0});
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);LoadData(b2,b1,LoadData2DParams{0,108,1,0,0,false,0});DW(MTE3_MTE1);
LoadData(a2[0],a1[13824+0],LoadData2DParams{0,3,8,0,0,false,0});
LoadData(a2[768],a1[13824+256],LoadData2DParams{0,3,8,0,0,false,0});
LoadData(a2[1536],a1[13824+512],LoadData2DParams{0,3,8,0,0,false,0});
LoadData(a2[2304],a1[13824+768],LoadData2DParams{0,3,8,0,0,false,0});
LoadData(a2[3072],a1[13824+1024],LoadData2DParams{0,3,8,0,0,false,0});
LoadData(a2[3840],a1[13824+1280],LoadData2DParams{0,3,8,0,0,false,0});
LoadData(a2[4608],a1[13824+1536],LoadData2DParams{0,3,8,0,0,false,0});
LoadData(a2[5376],a1[13824+1792],LoadData2DParams{0,3,8,0,0,false,0});
LoadData(a2[6144],a1[13824+6144],LoadData2DParams{0,3,4,0,0,false,0});
LoadData(a2[6912],a1[13824+6400],LoadData2DParams{0,3,4,0,0,false,0});
LoadData(a2[7680],a1[13824+6656],LoadData2DParams{0,3,4,0,0,false,0});
LoadData(a2[8448],a1[13824+6912],LoadData2DParams{0,3,4,0,0,false,0});
LoadData(a2[9216],a1[13824+9216],LoadData2DParams{0,3,2,0,0,false,0});
LoadData(a2[9984],a1[13824+9472],LoadData2DParams{0,3,2,0,0,false,0});
LoadData(a2[10752],a1[13824+10752],LoadData2DParams{0,3,2,0,0,false,0});
LoadData(a2[11520],a1[13824+11008],LoadData2DParams{0,3,2,0,0,false,0});
LoadData(a2[12288],a1[13824+12288],LoadData2DParams{0,3,1,0,0,false,0});
LoadData(a2[13056],a1[13824+13056],LoadData2DParams{0,3,1,0,0,false,0});
DW(MTE1_M);
{MmadParams mp;mp.m=128;mp.k=48;mp.n=96;mp.cmatrixInitVal=true;Mmad(c[0],a2[0],b2[0],mp);}
{MmadParams mp;mp.m=64;mp.k=48;mp.n=96;mp.cmatrixInitVal=true;Mmad(c[12288],a2[6144],b2[4608],mp);}
{MmadParams mp;mp.m=32;mp.k=48;mp.n=96;mp.cmatrixInitVal=true;Mmad(c[18432],a2[9216],b2[9216],mp);}
{MmadParams mp;mp.m=32;mp.k=48;mp.n=96;mp.cmatrixInitVal=true;Mmad(c[21504],a2[10752],b2[13824],mp);}
{MmadParams mp;mp.m=16;mp.k=48;mp.n=96;mp.cmatrixInitVal=true;Mmad(c[24576],a2[12288],b2[18432],mp);}
{MmadParams mp;mp.m=16;mp.k=48;mp.n=96;mp.cmatrixInitVal=true;Mmad(c[26112],a2[13056],b2[23040],mp);}
SYNC;LoadData(b2,lowB,LoadData2DParams{0,108,1,0,0,false,0});
LoadData(a2[0],a1[0],LoadData2DParams{0,3,8,0,0,false,0});
LoadData(a2[768],a1[256],LoadData2DParams{0,3,8,0,0,false,0});
LoadData(a2[1536],a1[512],LoadData2DParams{0,3,8,0,0,false,0});
LoadData(a2[2304],a1[768],LoadData2DParams{0,3,8,0,0,false,0});
LoadData(a2[3072],a1[1024],LoadData2DParams{0,3,8,0,0,false,0});
LoadData(a2[3840],a1[1280],LoadData2DParams{0,3,8,0,0,false,0});
LoadData(a2[4608],a1[1536],LoadData2DParams{0,3,8,0,0,false,0});
LoadData(a2[5376],a1[1792],LoadData2DParams{0,3,8,0,0,false,0});
LoadData(a2[6144],a1[6144],LoadData2DParams{0,3,4,0,0,false,0});
LoadData(a2[6912],a1[6400],LoadData2DParams{0,3,4,0,0,false,0});
LoadData(a2[7680],a1[6656],LoadData2DParams{0,3,4,0,0,false,0});
LoadData(a2[8448],a1[6912],LoadData2DParams{0,3,4,0,0,false,0});
LoadData(a2[9216],a1[9216],LoadData2DParams{0,3,2,0,0,false,0});
LoadData(a2[9984],a1[9472],LoadData2DParams{0,3,2,0,0,false,0});
LoadData(a2[10752],a1[10752],LoadData2DParams{0,3,2,0,0,false,0});
LoadData(a2[11520],a1[11008],LoadData2DParams{0,3,2,0,0,false,0});
LoadData(a2[12288],a1[12288],LoadData2DParams{0,3,1,0,0,false,0});
LoadData(a2[13056],a1[13056],LoadData2DParams{0,3,1,0,0,false,0});
DW(MTE1_MTE2);{LocalTensor<half> bl(TPosition::B1,327680,96768);GlobalTensor<half> wl;wl.SetGlobalBuffer((__gm__ half*)ptr(339776120).GetPhyAddr());DataCopy(bl,wl,96768);}DW(MTE1_M);
{MmadParams mp;mp.m=128;mp.k=48;mp.n=96;mp.cmatrixInitVal=false;Mmad(c[0],a2[0],b2[0],mp);}
{MmadParams mp;mp.m=64;mp.k=48;mp.n=96;mp.cmatrixInitVal=false;Mmad(c[12288],a2[6144],b2[4608],mp);}
{MmadParams mp;mp.m=32;mp.k=48;mp.n=96;mp.cmatrixInitVal=false;Mmad(c[18432],a2[9216],b2[9216],mp);}
{MmadParams mp;mp.m=32;mp.k=48;mp.n=96;mp.cmatrixInitVal=false;Mmad(c[21504],a2[10752],b2[13824],mp);}
{MmadParams mp;mp.m=16;mp.k=48;mp.n=96;mp.cmatrixInitVal=false;Mmad(c[24576],a2[12288],b2[18432],mp);}
{MmadParams mp;mp.m=16;mp.k=48;mp.n=96;mp.cmatrixInitVal=false;Mmad(c[26112],a2[13056],b2[23040],mp);}
DW(M_MTE1);
    LoadData(b2,b1,LoadData2DParams{0,108,1,0,0,false,0});
LoadData(a2[0],a1[0],LoadData2DParams{0,3,8,0,0,false,0});
LoadData(a2[768],a1[256],LoadData2DParams{0,3,8,0,0,false,0});
LoadData(a2[1536],a1[512],LoadData2DParams{0,3,8,0,0,false,0});
LoadData(a2[2304],a1[768],LoadData2DParams{0,3,8,0,0,false,0});
LoadData(a2[3072],a1[1024],LoadData2DParams{0,3,8,0,0,false,0});
LoadData(a2[3840],a1[1280],LoadData2DParams{0,3,8,0,0,false,0});
LoadData(a2[4608],a1[1536],LoadData2DParams{0,3,8,0,0,false,0});
LoadData(a2[5376],a1[1792],LoadData2DParams{0,3,8,0,0,false,0});
LoadData(a2[6144],a1[6144],LoadData2DParams{0,3,4,0,0,false,0});
LoadData(a2[6912],a1[6400],LoadData2DParams{0,3,4,0,0,false,0});
LoadData(a2[7680],a1[6656],LoadData2DParams{0,3,4,0,0,false,0});
LoadData(a2[8448],a1[6912],LoadData2DParams{0,3,4,0,0,false,0});
LoadData(a2[9216],a1[9216],LoadData2DParams{0,3,2,0,0,false,0});
LoadData(a2[9984],a1[9472],LoadData2DParams{0,3,2,0,0,false,0});
LoadData(a2[10752],a1[10752],LoadData2DParams{0,3,2,0,0,false,0});
LoadData(a2[11520],a1[11008],LoadData2DParams{0,3,2,0,0,false,0});
LoadData(a2[12288],a1[12288],LoadData2DParams{0,3,1,0,0,false,0});
LoadData(a2[13056],a1[13056],LoadData2DParams{0,3,1,0,0,false,0});
DW(MTE1_M);
{MmadParams mp;mp.m=128;mp.k=48;mp.n=96;mp.cmatrixInitVal=false;Mmad(c[0],a2[0],b2[0],mp);}
{MmadParams mp;mp.m=64;mp.k=48;mp.n=96;mp.cmatrixInitVal=false;Mmad(c[12288],a2[6144],b2[4608],mp);}
{MmadParams mp;mp.m=32;mp.k=48;mp.n=96;mp.cmatrixInitVal=false;Mmad(c[18432],a2[9216],b2[9216],mp);}
{MmadParams mp;mp.m=32;mp.k=48;mp.n=96;mp.cmatrixInitVal=false;Mmad(c[21504],a2[10752],b2[13824],mp);}
{MmadParams mp;mp.m=16;mp.k=48;mp.n=96;mp.cmatrixInitVal=false;Mmad(c[24576],a2[12288],b2[18432],mp);}
{MmadParams mp;mp.m=16;mp.k=48;mp.n=96;mp.cmatrixInitVal=false;Mmad(c[26112],a2[13056],b2[23040],mp);}
DW(M_V);DataCopyEnhancedParams ep;ep.blockMode=BlockMode::BLOCK_MODE_MATRIX;DataCopy(u,c,DataCopyParams{1,108,0,0},ep);V;Muls(u,u,0.00000095367431640625f,27648);V;
Add(out[0],u[0],bb[0],(uint64_t)16,(uint8_t)128,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[16],u[2048],bb[16],(uint64_t)16,(uint8_t)128,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[32],u[4096],bb[32],(uint64_t)16,(uint8_t)128,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[48],u[6144],bb[48],(uint64_t)16,(uint8_t)128,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[64],u[8192],bb[64],(uint64_t)16,(uint8_t)128,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[80],u[10240],bb[80],(uint64_t)16,(uint8_t)128,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[12288],u[12288],bb[96],(uint64_t)16,(uint8_t)64,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[12304],u[13312],bb[112],(uint64_t)16,(uint8_t)64,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[12320],u[14336],bb[128],(uint64_t)16,(uint8_t)64,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[12336],u[15360],bb[144],(uint64_t)16,(uint8_t)64,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[12352],u[16384],bb[160],(uint64_t)16,(uint8_t)64,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[12368],u[17408],bb[176],(uint64_t)16,(uint8_t)64,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[18432],u[18432],bb[192],(uint64_t)16,(uint8_t)24,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[18448],u[18944],bb[208],(uint64_t)16,(uint8_t)24,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[18464],u[19456],bb[224],(uint64_t)16,(uint8_t)24,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[18480],u[19968],bb[240],(uint64_t)16,(uint8_t)24,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[18496],u[20480],bb[256],(uint64_t)16,(uint8_t)24,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[18512],u[20992],bb[272],(uint64_t)16,(uint8_t)24,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[20736],u[21504],bb[288],(uint64_t)16,(uint8_t)22,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[20752],u[22016],bb[304],(uint64_t)16,(uint8_t)22,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[20768],u[22528],bb[320],(uint64_t)16,(uint8_t)22,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[20784],u[23040],bb[336],(uint64_t)16,(uint8_t)22,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[20800],u[23552],bb[352],(uint64_t)16,(uint8_t)22,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[20816],u[24064],bb[368],(uint64_t)16,(uint8_t)22,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[22848],u[24576],bb[384],(uint64_t)16,(uint8_t)12,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[22864],u[24832],bb[400],(uint64_t)16,(uint8_t)12,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[22880],u[25088],bb[416],(uint64_t)16,(uint8_t)12,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[22896],u[25344],bb[432],(uint64_t)16,(uint8_t)12,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[22912],u[25600],bb[448],(uint64_t)16,(uint8_t)12,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[22928],u[25856],bb[464],(uint64_t)16,(uint8_t)12,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[24000],u[26112],bb[480],(uint64_t)16,(uint8_t)6,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[24016],u[26368],bb[496],(uint64_t)16,(uint8_t)6,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[24032],u[26624],bb[512],(uint64_t)16,(uint8_t)6,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[24048],u[26880],bb[528],(uint64_t)16,(uint8_t)6,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[24064],u[27136],bb[544],(uint64_t)16,(uint8_t)6,BinaryRepeatParams{1,1,1,12,2,0});
Add(out[24080],u[27392],bb[560],(uint64_t)16,(uint8_t)6,BinaryRepeatParams{1,1,1,12,2,0});
V;
    LocalTensor<uint8_t> aux(TPosition::VECCALC,12288*4,12288*4);
    L tmp=buf[6144]; u=buf;
    for(int j=0;j<24576;j+=6144){
       Muls(tmp,out[j],0.7071067811865475f,6144);V;
       Erf<float>(u,tmp,aux,6144);V;
       Adds(u,u,1.f,6144);V;Muls(u,u,512.f,6144);V;Mul(out[j],u,out[j],6144);V;
    }
    auto ph=buf.ReinterpretCast<half>();
    Cast(ph,out,RoundMode::CAST_NONE,24576);DW(V_MTE3);
DataCopy(a1[0],ph[0],DataCopyParams{128,1,5,0});
DataCopy(a1[2048],ph[16],DataCopyParams{128,1,5,0});
DataCopy(a1[4096],ph[32],DataCopyParams{128,1,5,0});
DataCopy(a1[6144],ph[48],DataCopyParams{128,1,5,0});
DataCopy(a1[8192],ph[64],DataCopyParams{128,1,5,0});
DataCopy(a1[10240],ph[80],DataCopyParams{128,1,5,0});
DataCopy(a1[12288],ph[12288],DataCopyParams{64,1,5,0});
DataCopy(a1[13312],ph[12304],DataCopyParams{64,1,5,0});
DataCopy(a1[14336],ph[12320],DataCopyParams{64,1,5,0});
DataCopy(a1[15360],ph[12336],DataCopyParams{64,1,5,0});
DataCopy(a1[16384],ph[12352],DataCopyParams{64,1,5,0});
DataCopy(a1[17408],ph[12368],DataCopyParams{64,1,5,0});
DataCopy(a1[18432],ph[18432],DataCopyParams{24,1,5,0});
DataCopy(a1[18944],ph[18448],DataCopyParams{24,1,5,0});
DataCopy(a1[19456],ph[18464],DataCopyParams{24,1,5,0});
DataCopy(a1[19968],ph[18480],DataCopyParams{24,1,5,0});
DataCopy(a1[20480],ph[18496],DataCopyParams{24,1,5,0});
DataCopy(a1[20992],ph[18512],DataCopyParams{24,1,5,0});
DataCopy(a1[21504],ph[20736],DataCopyParams{22,1,5,0});
DataCopy(a1[22016],ph[20752],DataCopyParams{22,1,5,0});
DataCopy(a1[22528],ph[20768],DataCopyParams{22,1,5,0});
DataCopy(a1[23040],ph[20784],DataCopyParams{22,1,5,0});
DataCopy(a1[23552],ph[20800],DataCopyParams{22,1,5,0});
DataCopy(a1[24064],ph[20816],DataCopyParams{22,1,5,0});
DataCopy(a1[24576],ph[22848],DataCopyParams{12,1,5,0});
DataCopy(a1[24832],ph[22864],DataCopyParams{12,1,5,0});
DataCopy(a1[25088],ph[22880],DataCopyParams{12,1,5,0});
DataCopy(a1[25344],ph[22896],DataCopyParams{12,1,5,0});
DataCopy(a1[25600],ph[22912],DataCopyParams{12,1,5,0});
DataCopy(a1[25856],ph[22928],DataCopyParams{12,1,5,0});
DataCopy(a1[26112],ph[24000],DataCopyParams{6,1,5,0});
DataCopy(a1[26368],ph[24016],DataCopyParams{6,1,5,0});
DataCopy(a1[26624],ph[24032],DataCopyParams{6,1,5,0});
DataCopy(a1[26880],ph[24048],DataCopyParams{6,1,5,0});
DataCopy(a1[27136],ph[24064],DataCopyParams{6,1,5,0});
DataCopy(a1[27392],ph[24080],DataCopyParams{6,1,5,0});
auto low231=out.ReinterpretCast<half>();
    LocalTensor<half> al(TPosition::A1,65536,27648);
    L frac=buf[12288];
    for(int j=0;j<24576;j+=12288){
       Cast(frac,ph[j],RoundMode::CAST_NONE,12288);V;Sub(frac,out[j],frac,12288);V;
       Cast(low231[j],frac,RoundMode::CAST_NONE,12288);V;
    }
    DW(V_MTE3);
DataCopy(al[0],low231[0],DataCopyParams{128,1,5,0});
DataCopy(al[2048],low231[16],DataCopyParams{128,1,5,0});
DataCopy(al[4096],low231[32],DataCopyParams{128,1,5,0});
DataCopy(al[6144],low231[48],DataCopyParams{128,1,5,0});
DataCopy(al[8192],low231[64],DataCopyParams{128,1,5,0});
DataCopy(al[10240],low231[80],DataCopyParams{128,1,5,0});
DataCopy(al[12288],low231[12288],DataCopyParams{64,1,5,0});
DataCopy(al[13312],low231[12304],DataCopyParams{64,1,5,0});
DataCopy(al[14336],low231[12320],DataCopyParams{64,1,5,0});
DataCopy(al[15360],low231[12336],DataCopyParams{64,1,5,0});
DataCopy(al[16384],low231[12352],DataCopyParams{64,1,5,0});
DataCopy(al[17408],low231[12368],DataCopyParams{64,1,5,0});
DataCopy(al[18432],low231[18432],DataCopyParams{24,1,5,0});
DataCopy(al[18944],low231[18448],DataCopyParams{24,1,5,0});
DataCopy(al[19456],low231[18464],DataCopyParams{24,1,5,0});
DataCopy(al[19968],low231[18480],DataCopyParams{24,1,5,0});
DataCopy(al[20480],low231[18496],DataCopyParams{24,1,5,0});
DataCopy(al[20992],low231[18512],DataCopyParams{24,1,5,0});
DataCopy(al[21504],low231[20736],DataCopyParams{22,1,5,0});
DataCopy(al[22016],low231[20752],DataCopyParams{22,1,5,0});
DataCopy(al[22528],low231[20768],DataCopyParams{22,1,5,0});
DataCopy(al[23040],low231[20784],DataCopyParams{22,1,5,0});
DataCopy(al[23552],low231[20800],DataCopyParams{22,1,5,0});
DataCopy(al[24064],low231[20816],DataCopyParams{22,1,5,0});
DataCopy(al[24576],low231[22848],DataCopyParams{12,1,5,0});
DataCopy(al[24832],low231[22864],DataCopyParams{12,1,5,0});
DataCopy(al[25088],low231[22880],DataCopyParams{12,1,5,0});
DataCopy(al[25344],low231[22896],DataCopyParams{12,1,5,0});
DataCopy(al[25600],low231[22912],DataCopyParams{12,1,5,0});
DataCopy(al[25856],low231[22928],DataCopyParams{12,1,5,0});
DataCopy(al[26112],low231[24000],DataCopyParams{6,1,5,0});
DataCopy(al[26368],low231[24016],DataCopyParams{6,1,5,0});
DataCopy(al[26624],low231[24032],DataCopyParams{6,1,5,0});
DataCopy(al[26880],low231[24048],DataCopyParams{6,1,5,0});
DataCopy(al[27136],low231[24064],DataCopyParams{6,1,5,0});
DataCopy(al[27392],low231[24080],DataCopyParams{6,1,5,0});
SYNC;}
__aicore__ __attribute__((noinline)) void projectBands(){
    LocalTensor<half> a1(TPosition::A1,0,32768),b1(TPosition::B1,131072,96768);
    LocalTensor<half> a2(TPosition::A2,0,32768),b2(TPosition::B2,0,32768);
    L c(TPosition::CO1,0,32768),u(TPosition::CO2,0,32768);
    L bb=buf[63104],out=buf[37632];
LocalTensor<half> al(TPosition::A1,65536,27648),bl(TPosition::B1,327680,96768);

LoadData(a2[0],al[0],LoadData2DParams{0,6,8,0,0,false,0});
LoadData(a2[1536],al[256],LoadData2DParams{0,6,8,0,0,false,0});
LoadData(a2[3072],al[512],LoadData2DParams{0,6,8,0,0,false,0});
LoadData(a2[4608],al[768],LoadData2DParams{0,6,8,0,0,false,0});
LoadData(a2[6144],al[1024],LoadData2DParams{0,6,8,0,0,false,0});
LoadData(a2[7680],al[1280],LoadData2DParams{0,6,8,0,0,false,0});
LoadData(a2[9216],al[1536],LoadData2DParams{0,6,8,0,0,false,0});
LoadData(a2[10752],al[1792],LoadData2DParams{0,6,8,0,0,false,0});
LoadData(a2[12288],al[12288],LoadData2DParams{0,6,4,0,0,false,0});
LoadData(a2[13824],al[12544],LoadData2DParams{0,6,4,0,0,false,0});
LoadData(a2[15360],al[12800],LoadData2DParams{0,6,4,0,0,false,0});
LoadData(a2[16896],al[13056],LoadData2DParams{0,6,4,0,0,false,0});
LoadData(a2[18432],al[18432],LoadData2DParams{0,6,2,0,0,false,0});
LoadData(a2[19968],al[18688],LoadData2DParams{0,6,2,0,0,false,0});
LoadData(a2[21504],al[21504],LoadData2DParams{0,6,2,0,0,false,0});
LoadData(a2[23040],al[21760],LoadData2DParams{0,6,2,0,0,false,0});
LoadData(a2[24576],al[24576],LoadData2DParams{0,6,1,0,0,false,0});
LoadData(a2[26112],al[26112],LoadData2DParams{0,6,1,0,0,false,0});
DW(MTE2_MTE1);
LoadData(b2[0],b1[0],LoadData2DParams{0,18,1,0,0,false,0});
LoadData(b2[4608],b1[69120],LoadData2DParams{0,108,1,0,0,false,0});
DW(MTE1_M);
{MmadParams mp;mp.m=128;mp.k=96;mp.n=48;mp.cmatrixInitVal=true;Mmad(c[0],a2[0],b2[0],mp);}
{MmadParams mp;mp.m=16;mp.k=96;mp.n=288;mp.cmatrixInitVal=true;Mmad(c[26880],a2[26112],b2[4608],mp);}
DW(M_MTE1);
LoadData(b2[0],b1[4608],LoadData2DParams{0,36,1,0,0,false,0});
LoadData(b2[9216],b1[46080],LoadData2DParams{0,90,1,0,0,false,0});
DW(MTE1_M);
{MmadParams mp;mp.m=64;mp.k=96;mp.n=96;mp.cmatrixInitVal=true;Mmad(c[6144],a2[12288],b2[0],mp);}
{MmadParams mp;mp.m=16;mp.k=96;mp.n=240;mp.cmatrixInitVal=true;Mmad(c[23040],a2[24576],b2[9216],mp);}
DW(M_MTE1);
LoadData(b2[0],b1[13824],LoadData2DParams{0,54,1,0,0,false,0});
LoadData(b2[13824],b1[27648],LoadData2DParams{0,72,1,0,0,false,0});
DW(MTE1_M);
{MmadParams mp;mp.m=32;mp.k=96;mp.n=144;mp.cmatrixInitVal=true;Mmad(c[12288],a2[18432],b2[0],mp);}
{MmadParams mp;mp.m=32;mp.k=96;mp.n=192;mp.cmatrixInitVal=true;Mmad(c[16896],a2[21504],b2[13824],mp);}
SYNC;
LoadData(a2[0],a1[0],LoadData2DParams{0,6,8,0,0,false,0});
LoadData(a2[1536],a1[256],LoadData2DParams{0,6,8,0,0,false,0});
LoadData(a2[3072],a1[512],LoadData2DParams{0,6,8,0,0,false,0});
LoadData(a2[4608],a1[768],LoadData2DParams{0,6,8,0,0,false,0});
LoadData(a2[6144],a1[1024],LoadData2DParams{0,6,8,0,0,false,0});
LoadData(a2[7680],a1[1280],LoadData2DParams{0,6,8,0,0,false,0});
LoadData(a2[9216],a1[1536],LoadData2DParams{0,6,8,0,0,false,0});
LoadData(a2[10752],a1[1792],LoadData2DParams{0,6,8,0,0,false,0});
LoadData(a2[12288],a1[12288],LoadData2DParams{0,6,4,0,0,false,0});
LoadData(a2[13824],a1[12544],LoadData2DParams{0,6,4,0,0,false,0});
LoadData(a2[15360],a1[12800],LoadData2DParams{0,6,4,0,0,false,0});
LoadData(a2[16896],a1[13056],LoadData2DParams{0,6,4,0,0,false,0});
LoadData(a2[18432],a1[18432],LoadData2DParams{0,6,2,0,0,false,0});
LoadData(a2[19968],a1[18688],LoadData2DParams{0,6,2,0,0,false,0});
LoadData(a2[21504],a1[21504],LoadData2DParams{0,6,2,0,0,false,0});
LoadData(a2[23040],a1[21760],LoadData2DParams{0,6,2,0,0,false,0});
LoadData(a2[24576],a1[24576],LoadData2DParams{0,6,1,0,0,false,0});
LoadData(a2[26112],a1[26112],LoadData2DParams{0,6,1,0,0,false,0});
DW(MTE2_MTE1);
LoadData(b2[0],bl[0],LoadData2DParams{0,18,1,0,0,false,0});
LoadData(b2[4608],bl[69120],LoadData2DParams{0,108,1,0,0,false,0});
DW(MTE1_M);
{MmadParams mp;mp.m=128;mp.k=96;mp.n=48;mp.cmatrixInitVal=false;Mmad(c[0],a2[0],b2[0],mp);}
{MmadParams mp;mp.m=16;mp.k=96;mp.n=288;mp.cmatrixInitVal=false;Mmad(c[26880],a2[26112],b2[4608],mp);}
DW(M_MTE1);
LoadData(b2[0],bl[4608],LoadData2DParams{0,36,1,0,0,false,0});
LoadData(b2[9216],bl[46080],LoadData2DParams{0,90,1,0,0,false,0});
DW(MTE1_M);
{MmadParams mp;mp.m=64;mp.k=96;mp.n=96;mp.cmatrixInitVal=false;Mmad(c[6144],a2[12288],b2[0],mp);}
{MmadParams mp;mp.m=16;mp.k=96;mp.n=240;mp.cmatrixInitVal=false;Mmad(c[23040],a2[24576],b2[9216],mp);}
DW(M_MTE1);
LoadData(b2[0],bl[13824],LoadData2DParams{0,54,1,0,0,false,0});
LoadData(b2[13824],bl[27648],LoadData2DParams{0,72,1,0,0,false,0});
DW(MTE1_M);
{MmadParams mp;mp.m=32;mp.k=96;mp.n=144;mp.cmatrixInitVal=false;Mmad(c[12288],a2[18432],b2[0],mp);}
{MmadParams mp;mp.m=32;mp.k=96;mp.n=192;mp.cmatrixInitVal=false;Mmad(c[16896],a2[21504],b2[13824],mp);}
SYNC;
DW(MTE2_MTE1);
LoadData(b2[0],b1[0],LoadData2DParams{0,18,1,0,0,false,0});
LoadData(b2[4608],b1[69120],LoadData2DParams{0,108,1,0,0,false,0});
DW(MTE1_M);
{MmadParams mp;mp.m=128;mp.k=96;mp.n=48;mp.cmatrixInitVal=false;Mmad(c[0],a2[0],b2[0],mp);}
{MmadParams mp;mp.m=16;mp.k=96;mp.n=288;mp.cmatrixInitVal=false;Mmad(c[26880],a2[26112],b2[4608],mp);}
DW(M_MTE1);
LoadData(b2[0],b1[4608],LoadData2DParams{0,36,1,0,0,false,0});
LoadData(b2[9216],b1[46080],LoadData2DParams{0,90,1,0,0,false,0});
DW(MTE1_M);
{MmadParams mp;mp.m=64;mp.k=96;mp.n=96;mp.cmatrixInitVal=false;Mmad(c[6144],a2[12288],b2[0],mp);}
{MmadParams mp;mp.m=16;mp.k=96;mp.n=240;mp.cmatrixInitVal=false;Mmad(c[23040],a2[24576],b2[9216],mp);}
DW(M_MTE1);
LoadData(b2[0],b1[13824],LoadData2DParams{0,54,1,0,0,false,0});
LoadData(b2[13824],b1[27648],LoadData2DParams{0,72,1,0,0,false,0});
DW(MTE1_M);
{MmadParams mp;mp.m=32;mp.k=96;mp.n=144;mp.cmatrixInitVal=false;Mmad(c[12288],a2[18432],b2[0],mp);}
{MmadParams mp;mp.m=32;mp.k=96;mp.n=192;mp.cmatrixInitVal=false;Mmad(c[16896],a2[21504],b2[13824],mp);}
DW(M_V);DataCopyEnhancedParams ep;ep.blockMode=BlockMode::BLOCK_MODE_MATRIX;DataCopy(u,c,DataCopyParams{1,123,0,0},ep);V;Muls(u,u,0.00000095367431640625f,31488);V;
#pragma unroll
for(int j=0;j<48;j+=16)Add(out[0+j],u[0+j*128],bb[0+j],(uint64_t)16,(uint8_t)64,BinaryRepeatParams{1,1,1,6,2,0});
#pragma unroll
for(int j=0;j<48;j+=16)Add(out[12288+j],u[1024+j*128],bb[0+j],(uint64_t)16,(uint8_t)64,BinaryRepeatParams{1,1,1,6,2,0});
#pragma unroll
for(int j=0;j<96;j+=16)Add(out[3072+j],u[6144+j*64],bb[48+j],(uint64_t)16,(uint8_t)32,BinaryRepeatParams{1,1,1,12,2,0});
#pragma unroll
for(int j=0;j<96;j+=16)Add(out[15360+j],u[6656+j*64],bb[48+j],(uint64_t)16,(uint8_t)32,BinaryRepeatParams{1,1,1,12,2,0});
#pragma unroll
for(int j=0;j<144;j+=16)Add(out[6144+j],u[12288+j*32],bb[144+j],(uint64_t)16,(uint8_t)12,BinaryRepeatParams{1,1,1,18,2,0});
#pragma unroll
for(int j=0;j<144;j+=16)Add(out[18432+j],u[12480+j*32],bb[144+j],(uint64_t)16,(uint8_t)12,BinaryRepeatParams{1,1,1,18,2,0});
#pragma unroll
for(int j=0;j<192;j+=16)Add(out[7872+j],u[16896+j*32],bb[288+j],(uint64_t)16,(uint8_t)11,BinaryRepeatParams{1,1,1,24,2,0});
#pragma unroll
for(int j=0;j<192;j+=16)Add(out[20160+j],u[17072+j*32],bb[288+j],(uint64_t)16,(uint8_t)11,BinaryRepeatParams{1,1,1,24,2,0});
#pragma unroll
for(int j=0;j<240;j+=16)Add(out[9984+j],u[23040+j*16],bb[480+j],(uint64_t)16,(uint8_t)6,BinaryRepeatParams{1,1,1,30,2,0});
#pragma unroll
for(int j=0;j<240;j+=16)Add(out[22272+j],u[23136+j*16],bb[480+j],(uint64_t)16,(uint8_t)6,BinaryRepeatParams{1,1,1,30,2,0});
#pragma unroll
for(int j=0;j<288;j+=16)Add(out[11424+j],u[26880+j*16],bb[720+j],(uint64_t)16,(uint8_t)3,BinaryRepeatParams{1,1,1,36,2,0});
#pragma unroll
for(int j=0;j<288;j+=16)Add(out[23712+j],u[26928+j*16],bb[720+j],(uint64_t)16,(uint8_t)3,BinaryRepeatParams{1,1,1,36,2,0});
DW(V_MTE3);V;DataCopy(buf,out,12288);DataCopy(ptr(61440),out[12288],12288);SYNC;}
int left=0,right=0;
__aicore__ __attribute__((noinline)) void finishMask(int frame,int z){
    L d=buf[33000],m=buf[40000],t=buf[41024],b=buf[42048],c=buf[43072],spec=buf[44128];

    DataCopy(spec,rawInput[264*frame-7*frame],256);DataCopy(spec[256],rawInput[514+257*frame],256);

    L a=buf,v=buf[12288],w=buf[31000],bias=buf[31200];
    DataCopy(w,ptr(337369976),96);DataCopy(bias,ptr(337370360),8);
    Add(a,buf[48000],buf[18432],12288);DW(MTE2_V);DW(MTE2_S);V;
    for(int j=0;j<2;j++){
      for(int h=0;h<2;h++)Mul(v[h*6144],a[h*6144],w[j*48],48,128,{1,1,1,6,6,0});V;
      for(int h=0;h<2;h++){L pair186=buf[25088],sum186=buf[28224];Add(pair186,v[h*6144],v[h*6144+8],64,48,{1,2,2,8,16,16});V;
    Add(sum186,pair186,pair186[16],64,16,{1,3,3,8,24,24});V;Add(sum186,sum186,pair186[8],64,16,{1,1,3,8,8,24});V;
    BlockReduceSum<float>(m[j*256+h*128],sum186,16,64,1,1,8);V;}
      Adds(m[j*256],m[j*256],bias.GetValue(j),256);V;
    }
    Muls(t,m,-2.f,512);Duplicate(b,2.f,512);V;Exp(t,t,512);V;Adds(t,t,1.f,512);V;
    Div(c,b,t,512);V;Adds(c,c,-1.f,512);DW(MTE2_V);V;Mul(m,c,spec,512);DW(V_MTE3);
    DataCopy(ptr(201326592+256*frame),m,DataCopyParams{2,32,0,32});SYNC;
}
#undef DW
