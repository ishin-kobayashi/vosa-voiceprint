// Full-band residual path. Eight independent 128x128 transforms.
AI void band(G z,G x,G w,G ln,G down,G fb,G up){
    GlobalTensor<half> B;B.SetGlobalBuffer((__gm__ half*)w.GetPhyAddr());
    LocalTensor<half> a1(TPosition::A1,0,16384),b1(TPosition::B1,98304,132608);
    LocalTensor<half> a2(TPosition::A2,0,16384),b2(TPosition::B2,0,32768);
    L acc(TPosition::CO1,0,16384),u(TPosition::CO2,0,16384);
    L orig=buf[52000],a=buf[22528],t=buf[28672],bc=buf[34816],s=buf[35840];
    L b=buf[36096],d=buf[59400],mid=buf[59520],p=buf[59432],v=buf[38000];
    auto fp=buf[46080].ReinterpretCast<half>();
    
    
    V;FWAIT(M_MTE1);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
    LocalTensor<half> wT(TPosition::A1,98304,768),xT(TPosition::B1,0,6144);
    LoadData(a2,wT,LoadData2DParams{0,3,1,0,0,false,0});

    WholeReduceSum<float>(s,orig,48,128,1,1,6);V;Muls(s,s,1.f/48,128);V;
    Brcb(bc,s,16,{1,8});V;Sub(a,orig,bc,48,128,{1,1,0,6,6,1});V;
    Mul(t,a,a,6144);V;WholeReduceSum<float>(s,t,48,128,1,1,6);V;
    Adds(s,s,48.e-5f,128);Duplicate(t,6.928203230275509f,128);V;Sqrt(s,s,128);V;Div(s,t,s,128);V;Brcb(bc,s,16,{1,8});V;Mul(a,a,bc,48,128,{1,1,0,6,6,1});V;
    
    Cast(fp,a,RoundMode::CAST_NONE,6144);FWAIT(V_MTE3);
    for(int j=0;j<3;j++)DataCopy(a1[j*2048],fp[j*16],DataCopyParams{128,1,2,0});
    FWAIT(MTE3_MTE1);
    LoadData(b2,xT,LoadData2DParams{0,24,1,0,0,false,0});
    FWAIT(MTE1_M);MmadParams par;par.m=16;par.n=128;par.k=48;par.cmatrixInitVal=true;
    Mmad(acc,a2,b2,par);FWAIT(M_V);
    FWAIT(M_MTE1);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
    LoadData(b2,b1[768],LoadData2DParams{0,128,1,0,0,false,0});
    DataCopyEnhancedParams ep;ep.blockMode=BlockMode::BLOCK_MODE_MATRIX;
    DataCopy(u,acc,DataCopyParams{1,8,0,0},ep);V;
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);Brcb(bc,d,1,{1,8});V;
    #pragma unroll
    for(int k=0;k<8;k++)
       Add(v[k*128],u[k*16],bc[k*8],16,8,{1,1,0,2,32,0});
    V;
    Muls(t,v,-1.f,1024);V;Adds(t,t,64.f,1024);V;Mul(t,t,t,1024);V;Adds(t,t,4096.f,1024);V;Muls(t,t,0.0001220703125f,1024);V;Mul(t,t,t,1024);V;Mul(t,t,t,1024);V;Mul(t,t,t,1024);V;Mul(t,t,t,1024);V;Mul(t,t,t,1024);V;Mul(t,t,t,1024);V;Adds(t,t,1.f,1024);V;Reciprocal(t,t,1024);V;Mul(v,v,t,1024);
    V;Cast(fp,v,RoundMode::CAST_NONE,1024);FWAIT(V_MTE3);
    DataCopy(a1,fp,DataCopyParams{8,8,0,8});FWAIT(MTE3_MTE1);
    LoadData(a2,a1,LoadData2DParams{0,8,1,0,0,false,0});
    par.m=1;par.n=128;par.k=128;

    for(int j=0;j<8;j++){
        const int slot=j%2;
        if(j>1)WaitFlag<HardEvent::M_MTE1>(slot);
        if(j>1)LoadData(b2[slot*16384],b1[768+j*16384],LoadData2DParams{0,64,1,0,0,false,0});
        SetFlag<HardEvent::MTE1_M>(slot);
        WaitFlag<HardEvent::MTE1_M>(slot);
        Mmad(acc[j*2048],a2[j*256],b2[slot*16384],par);
        if(j<6)SetFlag<HardEvent::M_MTE1>(slot);
    }
    FWAIT(M_V);
    DataCopy(u,acc,DataCopyParams{1,64,0,0},ep);V;
    Add(a,u,mid,16,64,{1,1,1,2,32,2});V;
    FWAIT(M_MTE1);LoadData(b2,b1[131840],LoadData2DParams{0,3,1,0,0,false,0});
    uint64_t dst[16],src[16];
    for(int j=0;j<16;j++){
        src[j]=(uint64_t)a.GetPhyAddr()+4*((j%8)*128+(j/8)*8);
        dst[j]=(uint64_t)t.GetPhyAddr()+4*((j/2+j%2*8)*16);
    }
    Duplicate(t,0.f,2048);V;
    TransDataTo5HD<float>(dst,src,{false,false,8,32,2});V;
    Cast(fp,t,RoundMode::CAST_NONE,2048);FWAIT(V_MTE3);
    DataCopy(a1,fp,2048);FWAIT(MTE3_MTE1);
    LoadData(a2,a1,LoadData2DParams{0,8,1,0,0,false,0});
    FWAIT(MTE1_M);FWAIT(V_M);
    par.m=128;par.k=16;par.n=48;
    Mmad(acc,a2,b2,par);FWAIT(M_V);
    DataCopy(u,acc,DataCopyParams{1,24,0,0},ep);V;
    for(int j=0;j<3;j++)Add(a[j*16],u[j*2048],p[j*16],16,128,{1,1,1,6,2,0});V;
    Muls(t,a,-1.f,6144);V;Adds(t,t,64.f,6144);V;Mul(t,t,t,6144);V;Adds(t,t,4096.f,6144);V;Muls(t,t,0.0001220703125f,6144);V;Mul(t,t,t,6144);V;Mul(t,t,t,6144);V;Mul(t,t,t,6144);V;Mul(t,t,t,6144);V;Mul(t,t,t,6144);V;Mul(t,t,t,6144);V;Adds(t,t,1.f,6144);V;Reciprocal(t,t,6144);V;Mul(a,a,t,6144);V;
    Add(orig,a,orig,6144);V;FWAIT(M_MTE1);
}



