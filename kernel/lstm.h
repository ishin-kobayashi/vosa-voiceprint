G hh,cc,oh,oc;
bool pendingH=false;
bool externalH;
int pre0,pre1;bool layerB;
int slotIndex=0;
#define LW(e) do{SetFlag<HardEvent::e>(EVENT_ID2);WaitFlag<HardEvent::e>(EVENT_ID2);}while(0)
// A full 128-bin LSTM time step, retaining all four gates in UB.
template<bool FAST=false,bool A=true,bool EXT=true,bool OUT=true,bool LOW=true> AI void lstm(G h,G x,G weight,G ln,G hidden,G prev,G cell,G result,int kidx,int zidx){
    const bool nextL=!layerB;
    GlobalTensor<half> B;B.SetGlobalBuffer((__gm__ half*)weight.GetPhyAddr());
    LocalTensor<half> a1(TPosition::A1,0,18432),b1(TPosition::B1,(uint32_t)(layerB?204800:65536),68096);
    LocalTensor<half> a2(TPosition::A2,0,30720),b2(TPosition::B2,0,30720);
    LocalTensor<half> savedH(TPosition::A1,(uint32_t)(kidx==79872?442368:417792),12288);
    LocalTensor<half> saveH(TPosition::A1,(uint32_t)(zidx==79872?442368:417792),12288);
    L acc(TPosition::CO1,0,24576),u(TPosition::CO2,0,12288);
    L a=buf,t=buf[6144],v=buf[12288],bc=buf[58144+0],s=buf[59168+0],b=buf[61600],bias=buf[layerB?60544:61728];
    auto fp=buf[30000].ReinterpretCast<half>();
    L orig=buf[52000];if(!take)DataCopy(orig,x,6144);GlobalTensor<half> hi,ho;
    hi.SetGlobalBuffer((__gm__ half*)((EXT)?base[2]+664608:base[0])+((EXT)?(slotIndex*12288):kidx*2));
    ho.SetGlobalBuffer((__gm__ half*)((OUT)?base[4]+664608:base[0])+((OUT)?(slotIndex*12288):zidx*2));

    LW(MTE2_V);
    if((EXT)&&nextL){

        auto hfp=buf[0].ReinterpretCast<half>();
        Cast(hfp,buf[38000],RoundMode::CAST_NONE,12288);LW(V_MTE3);
        for(int j=0;j<6;j++)DataCopy(a1[6144+j*2048],hfp[j*16],DataCopyParams{128,1,5,0});
        SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID3);SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    }
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

    SetFlag<HardEvent::V_M>(EVENT_ID2);
    if(!nextL)WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    {L pair151=buf[12416+32],total151=buf[18176+96];Add(pair151,orig,orig[8],64,48,{1,2,2,8,16,16});V;Add(total151,pair151,pair151[16],64,16,{1,3,3,8,24,24});V;Add(total151,total151,pair151[8],64,16,{1,1,3,8,8,24});V;BlockReduceSum<float>(s,total151,16,64,1,1,8);V;}Muls(s,s,1.f/48,128);V;
    if(EXT)WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);{
       uint64_t sd[16],dd[16];
       #pragma unroll
       for(int j=0;j<16;j++){
         sd[j]=(uint64_t)s.GetPhyAddr()+4*((j/8)*64);
         dd[j]=(uint64_t)bc.GetPhyAddr()+4*((j/2)*8+(j%2)*512);
       }
       TransDataTo5HD<float>(dd,sd,{false,false,8,8,1});
    }V;Sub(a,orig,bc,48,128,{1,1,0,6,6,1});V;
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
    LoadData(b2,b1,LoadData2DParams{0,120,1,0,0,false,0});
    LocalTensor<half> column(TPosition::A1,(uint32_t)((layerB?204800:65536)+132096),2048);
    LoadData(a2[8192],column,LoadData2DParams{0,8,1,0,6,false,0});
if(EXT)WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID3);auto hx=(EXT)?a1[6144]:savedH;
    LoadData(a2[8448],hx[0],LoadData2DParams{0,8,1,0,6,false,0});
LoadData(a2[8704],hx[2048],LoadData2DParams{0,8,1,0,6,false,0});
LoadData(a2[8960],hx[4096],LoadData2DParams{0,8,1,0,6,false,0});
LoadData(a2[9216],hx[6144],LoadData2DParams{0,8,1,0,6,false,0});
LoadData(a2[9472],hx[8192],LoadData2DParams{0,8,1,0,6,false,0});
LoadData(a2[9728],hx[10240],LoadData2DParams{0,8,1,0,6,false,0});
LW(MTE1_M);WaitFlag<HardEvent::V_M>(EVENT_ID2);
    MmadParams warm;warm.m=128;warm.n=192;warm.k=96;warm.cmatrixInitVal=false;
    warm.k=112;warm.cmatrixInitVal=true;Mmad(acc,a2[8192],b2[9216],warm);
Mul(t,a,a,6144);V;{L pair151=buf[12416+32],total151=buf[18176+96];Add(pair151,t,t[8],64,48,{1,2,2,8,16,16});V;Add(total151,pair151,pair151[16],64,16,{1,3,3,8,24,24});V;Add(total151,total151,pair151[8],64,16,{1,1,3,8,8,24});V;BlockReduceSum<float>(s,total151,16,64,1,1,8);V;}
    Adds(s,s,48.e-5f,128);Duplicate(t,6.928203230275509f,128);V;Sqrt(s,s,128);V;Div(s,t,s,128);V;{
       uint64_t sd[16],dd[16];
       #pragma unroll
       for(int j=0;j<16;j++){
         sd[j]=(uint64_t)s.GetPhyAddr()+4*((j/8)*64);
         dd[j]=(uint64_t)bc.GetPhyAddr()+4*((j/2)*8+(j%2)*512);
       }
       TransDataTo5HD<float>(dd,sd,{false,false,8,8,1});
    }V;Mul(a,a,bc,48,128,{1,1,0,6,6,1});V;

    if(!nextL)WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    Cast(fp,a,RoundMode::CAST_NONE,6144);LW(V_MTE2);LW(V_MTE3);
    for(int j=0;j<3;j++)DataCopy(a1[j*2048],fp[j*16],DataCopyParams{128,1,2,0});
    SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0); WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
    LoadData(a2[2048],a1[0],LoadData2DParams{0,8,1,0,2,false,0});
    LoadData(a2[2304],a1[2048],LoadData2DParams{0,8,1,0,2,false,0});
    LoadData(a2[2560],a1[4096],LoadData2DParams{0,8,1,0,2,false,0});

    MmadParams par;par.m=128;par.n=192;par.k=144;par.cmatrixInitVal=false;
    DataCopyEnhancedParams ep;ep.blockMode=BlockMode::BLOCK_MODE_MATRIX;
    constexpr int D=12288;

    a=buf[32];L i=buf[D+256],f=buf[2*D+256],g=buf[3*D+576],o=buf[D+128];

    L coef1310=buf[63776+0];Duplicate(coef1310,(true?5.42101086242752217e-20f:2.3283064365386963e-10f),64);L coef1313=buf[64160+0];Duplicate(coef1313,0.9999425657083344f,64);L factor=buf[62944+0],center=buf[63072+0];L hf=buf[62816+0];L scale73=buf[63392+0],square73=buf[63264+0];Duplicate(scale73,4294967296.0f,64);Duplicate(square73,1.0f,64);L two=buf[62688+0];Duplicate(two,2.f,64);L one=buf[62560+0];Duplicate(one,1.f,64);
    for(int tile=0;tile<2;tile++){
        if(tile==1){V;}
        if(tile==0){LW(V_M);SetFlag<HardEvent::MTE1_M>(EVENT_ID0); WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);}
        else {LW(V_M);LW(MTE1_M);}
        PipeBarrier<PIPE_M>();
        if(tile==0){par.k=48;par.cmatrixInitVal=false;Mmad(acc,a2[2048],b2,par);}
        else{par.k=16;par.cmatrixInitVal=true;Mmad(acc,a2[8192],b2,par);PipeBarrier<PIPE_M>();par.k=48;par.cmatrixInitVal=false;Mmad(acc,a2[2048],b2[3072],par);PipeBarrier<PIPE_M>();par.k=96;par.cmatrixInitVal=false;Mmad(acc,a2[10240],b2[12288],par);}
if(tile==1){
            V;if(!(nextL?cheapA:cheapB)){FusedMulAdd(i,i,square73,64,192,{1,1,1,8,8,0});FusedMulAdd(f,f,square73,64,192,{1,1,1,8,8,0});V;Mul(i,i,i,2*D);V;Mul(i,i,i,2*D);V;Mul(i,i,i,2*D);V;Mul(i,i,i,2*D);V;Mul(i,i,i,2*D);V;Muls(i,i,0.0000152587890625f,2*D);V;FusedMulAdd(i,i,scale73,64,192,{1,1,1,8,8,0});FusedMulAdd(f,f,scale73,64,192,{1,1,1,8,8,0});V;}else{FusedMulAdd(i,i,square73,64,192,{1,1,1,8,8,0});FusedMulAdd(f,f,square73,64,192,{1,1,1,8,8,0});V;Mul(i,i,i,2*D);V;Mul(i,i,i,2*D);V;Mul(i,i,i,2*D);V;Mul(i,i,i,2*D);V;FusedMulAdd(i,i,scale73,64,192,{1,1,1,8,8,0});FusedMulAdd(f,f,scale73,64,192,{1,1,1,8,8,0});V;}

        }LW(M_MTE1);LW(M_V);

        if(tile==0) LoadData(b2,b1[30720],LoadData2DParams{0,120,1,0,0,false,0});
        else {LocalTensor<half> bb73(TPosition::B1,(uint32_t)(layerB?203072:63808),768);
        LoadData(b2[4608],bb73,LoadData2DParams{0,3,1,0,0,false,0});
        LoadData(b2,b1[61440],LoadData2DParams{0,18,1,0,0,false,0});}
        if(tile==0){LoadData(a2[10240],hx[0],LoadData2DParams{0,8,1,0,5,false,0});
LoadData(a2[10496],hx[2048],LoadData2DParams{0,8,1,0,5,false,0});
LoadData(a2[10752],hx[4096],LoadData2DParams{0,8,1,0,5,false,0});
LoadData(a2[11008],hx[6144],LoadData2DParams{0,8,1,0,5,false,0});
LoadData(a2[11264],hx[8192],LoadData2DParams{0,8,1,0,5,false,0});
LoadData(a2[11520],hx[10240],LoadData2DParams{0,8,1,0,5,false,0});
LoadData(a2[8192],column,LoadData2DParams{0,8,1,0,0,false,0});
}if(tile==0)DataCopy(i,acc,DataCopyParams{1,96,0,0},ep);else DataCopy(g,acc,DataCopyParams{1,48,0,0},ep);
    }
    V;


    if(EXT){for(int j=0;j<6;j++)DataCopy(a[j*2048],cc[j*16],DataCopyParams{128,2,10,0});}else DataCopy(a,prev,D);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
    if(!layerB){GlobalTensor<half> pw;pw.SetGlobalBuffer((__gm__ half*)ptr(pre1-432).GetPhyAddr());
       LocalTensor<half> dst(TPosition::B1,203072,68960);DataCopy(dst,pw,68960);}
    layerB=true;
    if(nextL&&!cheapA){FusedMulAdd(g,g,square73,64,192,{1,1,1,8,8,0});V;Mul(g,g,g,D);V;Mul(g,g,g,D);V;Mul(g,g,g,D);V;Mul(g,g,g,D);V;Mul(g,g,g,D);V;Mul(g,g,g,D);V;Muls(g,g,5.42101086242752217e-20f,D);V;}else{if(true){FusedMulAdd(g,g,square73,64,192,{1,1,1,8,8,0});V;Mul(g,g,g,D);V;Mul(g,g,g,D);V;Mul(g,g,g,D);V;Mul(g,g,g,D);V;Mul(g,g,g,D);V;Muls(g,g,2.32830643653869629e-10f,D);V;}else{FusedMulAdd(g,factor,center,64,192,{1,1,1,8,0,0});V;FusedMulAdd(g,g,hf,64,192,{1,1,1,8,8,0});V;Mul(g,g,g,D);V;Mul(g,g,g,D);V;Mul(g,g,g,D);V;Mul(g,g,g,D);V;Mul(g,g,g,D);V;Mul(g,g,g,D);V;}}

    MulAddDst(i,i,g,D);V;Sub(g,one,g,64,192,{1,1,1,8,0,8});V;Mul(g,g,f,D);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);V;MulAddDst(g,a,i,D);Mul(f,i,f,D);V;if(!(OUT)){Muls(g,g,4294967296.0f,D);V;}a=buf[64];if(false){Reciprocal(a[0],f[0],12288);V;Mul(f[0],g[0],a[0],12288);}else{Reciprocal(a[0],f[0],12288);V;Mul(f[0],f[0],a[0],12288);Mul(g[0],g[0],a[0],12288);V;Sub(f[0],two,f[0],64,192,{1,1,1,8,0,8});V;Mul(f[0],g[0],f[0],12288);}LW(V_MTE3);
    if(OUT){
        V;for(int j=0;j<6;j++)for(int k=0;k<16;k+=8)Muls(a[j*16+k],f[j*2048+k],4294967296.0f,64,16,{12,2,96,16});
        LW(V_MTE3);DataCopy(oc,a,D);
    }else DataCopy(cell,f,D);if(nextL)SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    a=buf[0];V;DataCopy(o,acc[D],DataCopyParams{1,48,0,0},ep);V;if(nextL&&!cheapA){FusedMulAdd(o,o,square73,64,192,{1,1,1,8,8,0});V;Mul(o,o,o,D);V;Mul(o,o,o,D);V;Mul(o,o,o,D);V;Mul(o,o,o,D);V;Mul(o,o,o,D);V;Muls(o,o,0.0000152587890625f,D);V;FusedMulAdd(o,o,scale73,64,192,{1,1,1,8,8,0});V;}else{if(true){FusedMulAdd(o,o,square73,64,192,{1,1,1,8,8,0});V;Mul(o,o,o,D);V;Mul(o,o,o,D);V;Mul(o,o,o,D);V;Mul(o,o,o,D);V;FusedMulAdd(o,o,scale73,64,192,{1,1,1,8,8,0});V;}else{FusedMulAdd(o,factor,center,64,192,{1,1,1,8,0,0});V;FusedMulAdd(o,o,hf,64,192,{1,1,1,8,8,0});V;Mul(o,o,o,D);V;Mul(o,o,o,D);V;Mul(o,o,o,D);V;Mul(o,o,o,D);V;Mul(o,o,o,D);V;FusedMulAdd(o,o,one,64,192,{1,1,1,8,8,0});V;}}
    LW(MTE1_M);LW(V_M);MmadParams pb;pb.m=128;pb.n=48;pb.k=16;pb.cmatrixInitVal=true;Mmad(acc,a2[8192],b2[4608],pb);SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
    L residual=orig;auto ph=buf[D+136].ReinterpretCast<half>();auto hp=(OUT)?a1:saveH;par.n=48;LW(MTE3_V);V;if(OUT){Mins(f,f,9.778887033462525e-10f,D);V;Maxs(f,f,-9.778887033462525e-10f,D);V;Mul(g,f,f,D);V;Muls(a,g,(true?2.49712682999382560e+17f:1.0725078068787633e+27f),D);V;Adds(a,a,(true?4.37769260800164040e-01f:1880204658.3307993f),D);V;FusedMulAdd(a,g,coef1310,64,192,{1,1,1,8,8,0});V;Mul(o,o,a,D);V;Muls(a,g,2.544637396943724e+35f,D);V;Adds(a,a,1.9301395289849457e+18f,D);V;Mul(g,g,a,D);V;Adds(g,g,0.9999425657083344f,D);V;Mul(g,g,f,D);V;}else{Mins(f,f,4.2f,D);V;Maxs(f,f,-4.2f,D);V;Mul(g,f,f,D);V;Muls(a,g,(true?3.15181717049696787e-12f:0.013536951670255733f),D);V;Adds(a,a,(true?1.01926098763980912e-10f:0.43776926080016404f),D);V;Mul(a,a,g,D);V;Adds(a,a,(true?2.32830643653869629e-10f:1.f),D);V;Mul(o,o,a,D);V;Muls(a,g,0.0007478017212496196f,D);V;Adds(a,a,0.10463307352628132f,D);V;FusedMulAdd(g,a,coef1313,64,192,{1,1,1,8,8,0});V;Mul(g,g,f,D);V;}if(nextL && EXT){LW(V_MTE2);DataCopy(f,prefB,12288);SetFlag<HardEvent::MTE2_V>(EVENT_ID4);}SetFlag<HardEvent::V_M>(EVENT_ID2);
    a=buf[0];if(false){Reciprocal(a[0],o[0],10240);V;Mul(g[0],g[0],a[0],10240);}else{Reciprocal(a[0],o[0],10240);V;Mul(o[0],o[0],a[0],10240);Mul(g[0],g[0],a[0],10240);V;Sub(o[0],two,o[0],64,160,{1,1,1,8,0,8});V;Mul(g[0],g[0],o[0],10240);}V;
    Cast(ph[0],g[0],RoundMode::CAST_NONE,10240);LW(V_MTE3);
    DataCopy(hp[0],ph[0],10240);SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);LoadData(a2[0],hp[0],LoadData2DParams{0,8,1,0,4,false,0});
    LoadData(a2[256],hp[2048],LoadData2DParams{0,8,1,0,4,false,0});
    LoadData(a2[512],hp[4096],LoadData2DParams{0,8,1,0,4,false,0});
    LoadData(a2[768],hp[6144],LoadData2DParams{0,8,1,0,4,false,0});
    LoadData(a2[1024],hp[8192],LoadData2DParams{0,8,1,0,4,false,0});

    LW(MTE1_M);
    WaitFlag<HardEvent::V_M>(EVENT_ID2);par.k=80;Mmad(acc,a2[0],b2[0],par);
    if(false){Reciprocal(a[10240],o[10240],2048);V;Mul(g[10240],g[10240],a[10240],2048);}else{Reciprocal(a[10240],o[10240],2048);V;Mul(o[10240],o[10240],a[10240],2048);Mul(g[10240],g[10240],a[10240],2048);V;Sub(o[10240],two,o[10240],64,32,{1,1,1,8,0,8});V;Mul(g[10240],g[10240],o[10240],2048);}V;
    Cast(ph[10240],g[10240],RoundMode::CAST_NONE,2048);LW(V_MTE3);
    DataCopy(hp[10240],ph[10240],2048);SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);

    WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
    LoadData(a2[10240],hp[10240],LoadData2DParams{0,8,1,0,0,false,0});

    LW(MTE1_M);
    PipeBarrier<PIPE_M>();par.k=16;Mmad(acc,a2[10240],b2[3840],par);
    if(nextL && EXT){
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
        auto hfp=buf[6144].ReinterpretCast<half>();
        Cast(hfp,f,RoundMode::CAST_NONE,12288);LW(V_MTE3);
        LW(MTE1_MTE3);
        for(int j=0;j<6;j++)DataCopy(a1[6144+j*2048],hfp[j*16],DataCopyParams{128,1,5,0});
        SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID3);SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
        V;
    }
    if(OUT){V;
        for(int j=0;j<6;j++)for(int k=0;k<16;k+=8)Adds(f[j*16+k],g[j*2048+k],0.f,64,16,{12,2,96,16});
        LW(V_MTE3);DataCopy(oh,f,D);slotIndex++;}
    LW(M_V);
    DataCopy(u,acc,DataCopyParams{1,24,0,0},ep);V;
    for(int j=0;j<3;j++)for(int k=0;k<16;k+=8)Add(orig[j*16+k],u[j*2048+k],residual[j*16+k],64,16,{6,2,6,48,16,48});
    if(!keep)LW(V_MTE3);
    if(!keep)DataCopy(result,orig,6144);
    pendingH=!nextL && keep && zidx!=268582912;
    if(nextL || pendingH){SetFlag<HardEvent::MTE3_V>(EVENT_ID1);V;LW(MTE1_MTE2);LW(M_MTE1);}else {SYNC;}
}







#undef LW
