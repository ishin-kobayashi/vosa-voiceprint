// Full-band residual path. Eight independent 128x128 transforms.
AI void band(G z,G x,G w,G ln,G down,G fb,G up){
    GlobalTensor<half> B;B.SetGlobalBuffer((__gm__ half*)w.GetPhyAddr());
    LocalTensor<half> a1(TPosition::A1,0,16384),b1(TPosition::B1,98304,132608);
    LocalTensor<half> a2(TPosition::A2,0,16384),b2(TPosition::B2,0,32768);
    L acc(TPosition::CO1,0,16384),u(TPosition::CO2,0,16384);
    L orig=buf[52000],a=buf[22208],t=buf[28480],bc=buf[34816+0],s=buf[35840+0];
    L b=buf[36096],d=buf[59400],mid=buf[59520],p=buf[59432],v=buf[38000+96];
    auto fp=buf[46080].ReinterpretCast<half>();


    V;FWAIT(M_MTE1);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
    LocalTensor<half> wT(TPosition::A1,98304,768),xT(TPosition::B1,0,6144);
    LoadData(a2,wT,LoadData2DParams{0,3,1,0,0,false,0});

    {L pair151=buf[12416+32],total151=buf[18176+96];Add(pair151,orig,orig[8],64,48,{1,2,2,8,16,16});V;Add(total151,pair151,pair151[16],64,16,{1,3,3,8,24,24});V;Add(total151,total151,pair151[8],64,16,{1,1,3,8,8,24});V;BlockReduceSum<float>(s,total151,16,64,1,1,8);V;}Muls(s,s,1.f/48,128);V;
    {
       uint64_t sd[16],dd[16];
       #pragma unroll
       for(int j=0;j<16;j++){
         sd[j]=(uint64_t)s.GetPhyAddr()+4*((j/8)*64);
         dd[j]=(uint64_t)bc.GetPhyAddr()+4*((j/2)*8+(j%2)*512);
       }
       TransDataTo5HD<float>(dd,sd,{false,false,8,8,1});
    }V;Sub(a,orig,bc,48,128,{1,1,0,6,6,1});V;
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
    {L hf125=buf[39328],one125=buf[39584];Duplicate(hf125,0.5f,64);Duplicate(one125,1.f,64);Muls(t,v,-0.011048543456039806f,1024);V;Adds(t,t,0.7071067811865476f,1024);V;FusedMulAdd(t,t,hf125,64,16,{1,1,1,8,8,0});V;Mul(t,t,t,1024);V;Mul(t,t,t,1024);V;Mul(t,t,t,1024);V;Mul(t,t,t,1024);V;Mul(t,t,t,1024);V;FusedMulAdd(t,t,one125,64,16,{1,1,1,8,8,0});V;}Reciprocal(u,t,1024);V;Mul(t,t,u,1024);Mul(v,v,u,1024);V;Duplicate(u,2.f,64);V;Sub(t,u,t,64,16,{1,1,1,8,0,8});V;Mul(v,v,t,1024);
    V;Cast(fp,v,RoundMode::CAST_NONE,1024);FWAIT(V_MTE3);
    DataCopy(a1,fp,DataCopyParams{8,8,0,8});FWAIT(MTE3_MTE1);
    LoadData(a2,a1,LoadData2DParams{0,8,1,0,0,false,0});
    par.m=1;par.n=128;par.k=128;

    #pragma unroll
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
    for(int j=0;j<3;j++)for(int k=0;k<16;k+=8)Add(a[j*16+k],u[j*2048+k],p[j*16+k],64,16,{6,2,0,48,16,0});V;
    {L hf125=buf[39328],one125=buf[39584];Duplicate(hf125,0.5f,64);Duplicate(one125,1.f,64);Muls(t,a,-0.011048543456039806f,6144);V;Adds(t,t,0.7071067811865476f,6144);V;FusedMulAdd(t,t,hf125,64,96,{1,1,1,8,8,0});V;Mul(t,t,t,6144);V;Mul(t,t,t,6144);V;Mul(t,t,t,6144);V;Mul(t,t,t,6144);V;Mul(t,t,t,6144);V;FusedMulAdd(t,t,one125,64,96,{1,1,1,8,8,0});V;}Reciprocal(u,t,6144);V;Mul(t,t,u,6144);Mul(a,a,u,6144);V;Duplicate(u,2.f,64);V;Sub(t,u,t,64,96,{1,1,1,8,0,8});V;Mul(a,a,t,6144);V;
    Add(orig,a,orig,6144);V;FWAIT(M_MTE1);
}
