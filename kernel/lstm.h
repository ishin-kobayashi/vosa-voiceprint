G hh,cc,oh,oc;
bool pendingH=false;
bool externalH;
int pre0,pre1;bool layerB;
int slotIndex=0;
#define LW(e) do{SetFlag<HardEvent::e>(EVENT_ID2);WaitFlag<HardEvent::e>(EVENT_ID2);}while(0)
// A full 128-bin LSTM time step, retaining all four gates in UB.
template<bool FAST=false> AI void lstm(G h,G x,G weight,G ln,G hidden,G prev,G cell,G result,int kidx,int zidx){
    const bool nextL=!layerB;
    GlobalTensor<half> B;B.SetGlobalBuffer((__gm__ half*)weight.GetPhyAddr());
    LocalTensor<half> a1(TPosition::A1,0,18432),b1(TPosition::B1,(uint32_t)(layerB?196608:65536),59904);
    LocalTensor<half> a2(TPosition::A2,0,18432),b2(TPosition::B2,0,27648);
    LocalTensor<half> savedH(TPosition::A1,(uint32_t)(kidx==79872?442368:417792),12288);
    LocalTensor<half> saveH(TPosition::A1,(uint32_t)(zidx==79872?442368:417792),12288);
    L acc(TPosition::CO1,0,24576),u(TPosition::CO2,0,12288);
    L a=buf,t=buf[6144],v=buf[12288],bc=buf[58144],s=buf[59168],b=buf[61600],bias=buf[layerB?60544:61728];
    auto fp=buf[30000].ReinterpretCast<half>();
    L orig=buf[52000];if(!take)DataCopy(orig,x,6144);GlobalTensor<half> hi,ho;
    hi.SetGlobalBuffer((__gm__ half*)((kidx>>26)?base[2]+664608:base[0])+((kidx>>26)?(slotIndex*12288):kidx*2));
    ho.SetGlobalBuffer((__gm__ half*)((zidx>>26)?base[4]+664608:base[0])+((zidx>>26)?(slotIndex*12288):zidx*2));
    
    LW(MTE2_V);
    if(kidx>>26){
        if(layerB){LW(V_MTE2);DataCopy(buf[12320],hh,12288);LW(MTE2_V);}
        auto hfp=buf[0].ReinterpretCast<half>();
        Cast(hfp,buf[layerB?12320:38000],RoundMode::CAST_NONE,12288);LW(V_MTE3);
        for(int j=0;j<6;j++)DataCopy(a1[6144+j*2048],hfp[j*16],DataCopyParams{128,1,5,0});
        SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID3);SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    }
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
    for(int r=0;r<8;r++)BroadCastVecToMM(acc[256*r],bias,12,1,0,7);
    SetFlag<HardEvent::V_M>(EVENT_ID2);
    if(!nextL)WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WholeReduceSum<float>(s,orig,48,128,1,1,6);V;Muls(s,s,1.f/48,128);V;
    if(kidx>>26)WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);Brcb(bc,s,16,{1,8});V;Sub(a,orig,bc,48,128,{1,1,0,6,6,1});V;
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
    LoadData(b2,b1,LoadData2DParams{0,108,1,0,0,false,0});
    if(kidx>>26)WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID3);auto hx=(kidx>>26)?a1[6144]:savedH;
    LoadData(a2[6144],hx[0],LoadData2DParams{0,8,1,0,5,false,0});
    LoadData(a2[6400],hx[2048],LoadData2DParams{0,8,1,0,5,false,0});
    LoadData(a2[6656],hx[4096],LoadData2DParams{0,8,1,0,5,false,0});
    LoadData(a2[6912],hx[6144],LoadData2DParams{0,8,1,0,5,false,0});
    LoadData(a2[7168],hx[8192],LoadData2DParams{0,8,1,0,5,false,0});
    LoadData(a2[7424],hx[10240],LoadData2DParams{0,8,1,0,5,false,0});

    LW(MTE1_M);WaitFlag<HardEvent::V_M>(EVENT_ID2);
    MmadParams warm;warm.m=128;warm.n=192;warm.k=96;warm.cmatrixInitVal=false;
    Mmad(acc,a2[6144],b2[9216],warm);
    Mul(t,a,a,6144);V;WholeReduceSum<float>(s,t,48,128,1,1,6);V;
    Adds(s,s,48.e-5f,128);Duplicate(t,6.928203230275509f,128);V;Sqrt(s,s,128);V;Div(s,t,s,128);V;Brcb(bc,s,16,{1,8});V;Mul(a,a,bc,48,128,{1,1,0,6,6,1});V;
    
    if(!nextL)WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    Cast(fp,a,RoundMode::CAST_NONE,6144);LW(V_MTE2);LW(V_MTE3);
    for(int j=0;j<3;j++)DataCopy(a1[j*2048],fp[j*16],DataCopyParams{128,1,2,0});
    SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0); WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
    LoadData(a2[0],a1[0],LoadData2DParams{0,8,1,0,2,false,0});
    LoadData(a2[256],a1[2048],LoadData2DParams{0,8,1,0,2,false,0});
    LoadData(a2[512],a1[4096],LoadData2DParams{0,8,1,0,2,false,0});

    MmadParams par;par.m=128;par.n=192;par.k=144;par.cmatrixInitVal=false;
    DataCopyEnhancedParams ep;ep.blockMode=BlockMode::BLOCK_MODE_MATRIX;
    constexpr int D=12288;

    L i=buf[D+32],f=buf[2*D+32],g=buf[3*D+96],o=buf[D+32];

    L hf=buf[62784];Duplicate(hf,0.5f,64);L two=buf[62656];Duplicate(two,2.f,64);L one=buf[62528];Duplicate(one,1.f,64);
    for(int tile=0;tile<2;tile++){
        if(tile==1){V;for(int r=0;r<8;r++)BroadCastVecToMM(acc[256*r],bias[192],12,1,0,7);}
        if(tile==0){LW(V_M);SetFlag<HardEvent::MTE1_M>(EVENT_ID0); WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);}
        else {LW(V_M);LW(MTE1_M);}
        PipeBarrier<PIPE_M>();par.k=48;Mmad(acc,a2,b2,par);
        if(tile==1){PipeBarrier<PIPE_M>();Mmad(acc,a2[6144],b2[9216],warm);}
        if(tile==1){
            FusedMulAdd(i,i,hf,64,192,{1,1,1,8,8,0});FusedMulAdd(f,f,hf,64,192,{1,1,1,8,8,0});V;Mul(i,i,i,2*D);V;Mul(i,i,i,2*D);V;Mul(i,i,i,2*D);V;Mul(i,i,i,2*D);V;FusedMulAdd(i,i,one,64,192,{1,1,1,8,8,0});FusedMulAdd(f,f,one,64,192,{1,1,1,8,8,0});V;
            
        }LW(M_MTE1);LW(M_V);
        if(tile==0) LW(MTE2_MTE1);
        if(tile==0) LoadData(b2,b1[27648],LoadData2DParams{0,108,1,0,0,false,0});
        else LoadData(b2,b1[55296],LoadData2DParams{0,18,1,0,0,false,0});
        if(tile==0)DataCopy(i,acc,DataCopyParams{1,96,0,0},ep);else DataCopy(g,acc,DataCopyParams{1,48,0,0},ep);
    }
    V;
    

    if(kidx>>26)DataCopy(a,cc,D);else DataCopy(a,prev,D);
    if(!layerB){GlobalTensor<half> pw;pw.SetGlobalBuffer((__gm__ half*)ptr(pre1).GetPhyAddr());
       LocalTensor<half> dst(TPosition::B1,196608,59904);DataCopy(dst,pw,59904);}
    layerB=true;
    FusedMulAdd(g,g,hf,64,192,{1,1,1,8,8,0});V;Mul(g,g,g,D);V;Mul(g,g,g,D);V;Mul(g,g,g,D);V;Mul(g,g,g,D);V;Mul(g,g,g,D);V;
    
    MulAddDst(i,i,g,D);V;Sub(g,one,g,64,192,{1,1,1,8,0,8});V;Mul(g,g,f,D);
    LW(MTE2_V);V;if(kidx>>26){
        for(int j=0;j<6;j++)for(int k=0;k<16;k+=8)MulAddDst(g[j*2048+k],a[j*16+k],i[j*2048+k],64,16,{2,12,2,16,96,16});
    }else MulAddDst(g,a,i,D);Mul(f,i,f,D);V;if(FAST){Reciprocal(a[0],f[0],12288);V;Mul(f[0],g[0],a[0],12288);}else{Reciprocal(a[0],f[0],12288);V;Mul(f[0],f[0],a[0],12288);Mul(g[0],g[0],a[0],12288);V;Sub(f[0],two,f[0],64,192,{1,1,1,8,0,8});V;Mul(f[0],g[0],f[0],12288);}LW(V_MTE3);
    if(zidx>>26){
        V;for(int j=0;j<6;j++)for(int k=0;k<16;k+=8)Adds(a[j*16+k],f[j*2048+k],0.f,64,16,{12,2,96,16});
        LW(V_MTE3);DataCopy(oc,a,D);
    }else DataCopy(cell,f,D);if(nextL)SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    V;DataCopy(o,acc[D],DataCopyParams{1,48,0,0},ep);V;FusedMulAdd(o,o,hf,64,192,{1,1,1,8,8,0});V;Mul(o,o,o,D);V;Mul(o,o,o,D);V;Mul(o,o,o,D);V;FusedMulAdd(o,o,one,64,192,{1,1,1,8,8,0});V;
    for(int r=0;r<8;r++)BroadCastVecToMM(acc[256*r],bias[384],3,1,0,7);
    L residual=orig;auto ph=buf[D].ReinterpretCast<half>();auto hp=(zidx>>26)?a1:saveH;par.n=48;Mul(g,f,f,D);if(zidx>>26)LW(MTE3_V);V;Adds(a,g,55.01936477748925f,D);V;Mul(a,a,g,D);Muls(g,g,11.528248071989287f,D);V;Adds(a,a,130.6457109385733f,D);Adds(g,g,130.6457109385733f,D);V;Mul(o,o,a,D);Mul(g,g,f,D);V;SetFlag<HardEvent::V_M>(EVENT_ID2);
    if(FAST){Reciprocal(a[0],o[0],10240);V;Mul(g[0],g[0],a[0],10240);}else{Reciprocal(a[0],o[0],10240);V;Mul(o[0],o[0],a[0],10240);Mul(g[0],g[0],a[0],10240);V;Sub(o[0],two,o[0],64,160,{1,1,1,8,0,8});V;Mul(g[0],g[0],o[0],10240);}V;
    Cast(ph[0],g[0],RoundMode::CAST_NONE,10240);LW(V_MTE3);
    DataCopy(hp[0],ph[0],10240);SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
    LoadData(a2[0],hp[0],LoadData2DParams{0,8,1,0,4,false,0});
    LoadData(a2[256],hp[2048],LoadData2DParams{0,8,1,0,4,false,0});
    LoadData(a2[512],hp[4096],LoadData2DParams{0,8,1,0,4,false,0});
    LoadData(a2[768],hp[6144],LoadData2DParams{0,8,1,0,4,false,0});
    LoadData(a2[1024],hp[8192],LoadData2DParams{0,8,1,0,4,false,0});

    LW(MTE1_M);
    WaitFlag<HardEvent::V_M>(EVENT_ID2);par.k=80;Mmad(acc,a2[0],b2[0],par);
    if(FAST){Reciprocal(a[10240],o[10240],2048);V;Mul(g[10240],g[10240],a[10240],2048);}else{Reciprocal(a[10240],o[10240],2048);V;Mul(o[10240],o[10240],a[10240],2048);Mul(g[10240],g[10240],a[10240],2048);V;Sub(o[10240],two,o[10240],64,32,{1,1,1,8,0,8});V;Mul(g[10240],g[10240],o[10240],2048);}V;
    Cast(ph[10240],g[10240],RoundMode::CAST_NONE,2048);LW(V_MTE3);
    DataCopy(hp[10240],ph[10240],2048);SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);

    WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
    LoadData(a2[10240],hp[10240],LoadData2DParams{0,8,1,0,0,false,0});

    LW(MTE1_M);
    PipeBarrier<PIPE_M>();par.k=16;Mmad(acc,a2[10240],b2[3840],par);
    if(zidx>>26){V;
        for(int j=0;j<6;j++)for(int k=0;k<16;k+=8)Adds(f[j*16+k],g[j*2048+k],0.f,64,16,{12,2,96,16});
        LW(V_MTE3);DataCopy(oh,f,D);slotIndex++;}
    LW(M_V);
    DataCopy(u,acc,DataCopyParams{1,24,0,0},ep);V;
    for(int j=0;j<3;j++)Add(orig[j*16],u[j*2048],residual[j*16],16,128,{1,1,1,6,2,6});
    if(!keep)LW(V_MTE3);
    if(!keep)DataCopy(result,orig,6144);
    pendingH=!nextL && keep && zidx!=268582912;
    if(nextL || pendingH){SetFlag<HardEvent::MTE3_V>(EVENT_ID1);V;LW(MTE1_MTE2);LW(M_MTE1);}else {SYNC;}
}







#undef LW
