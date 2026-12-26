// 128 bins, grouped 5-tap frequency convolution. Read overlapping windows directly into L1.
#define FWAIT(e) do{ SetFlag<HardEvent::e>(0);WaitFlag<HardEvent::e>(0); }while(0)
bool secondF=false;
AI void fconv(G z,G x,G weight,G ln,G bias,G alpha,int lo=0){
    GlobalTensor<half> B;B.SetGlobalBuffer((__gm__ half*)weight.GetPhyAddr());
    LocalTensor<half> a1(TPosition::A1,0,30720),b1(TPosition::B1,(uint32_t)(secondF?393216:65536),11520);
    LocalTensor<half> a2(TPosition::A2,0,30720),b2(TPosition::B2,0,23040);
    L acc(TPosition::CO1,0,12288),u(TPosition::CO2,0,12288);
    L orig=buf[52000],b=buf[14000],p=buf[secondF?59008:22272],c=buf[58760],d=buf[14384];
    L a=buf[15968],t=buf[24096],s=buf[32000],bc=buf[33000+0];
    auto fp=buf[36000].ReinterpretCast<half>();
    if(!secondF){if(!take)DataCopy(orig,x,6144);SetFlag<HardEvent::MTE2_V>(EVENT_ID1);DataCopy(b1,B,11520);SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);}
    if(!secondF){DataCopy(p,bias,48);DataCopy(buf[22656],ln,192);if(!sharedSlope)DataCopy(c,alpha,48);}
    if(secondF){DataCopy(c,alpha,48);FWAIT(MTE2_V);}
    if(pendingH){WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);pendingH=false;}
    Duplicate(fp,(half)0,96);Duplicate(fp[6240],(half)0,96);if(secondF){WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);}else{{WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);}}

    LocalTensor<half> low1(TPosition::B1,475136,11520);
    if(lo){
        GlobalTensor<half> low;low.SetGlobalBuffer((__gm__ half*)ptr(lo).GetPhyAddr());
        DataCopy(low1,low,11520);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
    }
    if(secondF){
       FWAIT(MTE1_MTE2);GlobalTensor<half> wp;wp.SetGlobalBuffer((__gm__ half*)ptr(pre0-432).GetPhyAddr());
       LocalTensor<half> dst(TPosition::B1,63808,68960);
       DataCopy(dst,wp,68960);
    }
    if(!secondF){SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
       GlobalTensor<half> bn,fn;
       bn.SetGlobalBuffer((__gm__ half*)ptr(bnext).GetPhyAddr());
       fn.SetGlobalBuffer((__gm__ half*)ptr(fnext).GetPhyAddr());
       LocalTensor<half> kb(TPosition::B1,98304,132608),kf(TPosition::B1,393216,11520);
       DataCopy(kb,bn,768);
       SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);

       DataCopy(buf[59008],ptr(fnext-240),48);DataCopy(buf[59136],ptr(fnext-192),192);
       DataCopy(buf[59400],ptr(downidx),8);DataCopy(buf[59432],ptr(upidx),48);
       DataCopy(buf[59520],ptr(mididx),1024);
       SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
       DataCopy(kb[768],bn[768],131840);
       SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
       DataCopy(kf,fn,11520);SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
}

    {L pair151=buf[12416+32],total151=buf[30208+96];Add(pair151,orig,orig[8],64,48,{1,2,2,8,16,16});V;Add(total151,pair151,pair151[16],64,16,{1,3,3,8,24,24});V;Add(total151,total151,pair151[8],64,16,{1,1,3,8,8,24});V;BlockReduceSum<float>(s,total151,16,64,1,1,8);V;}Muls(s,s,1.f/48,128);V;
    {
       uint64_t sd[16],dd[16];
       #pragma unroll
       for(int j=0;j<16;j++){
         sd[j]=(uint64_t)s.GetPhyAddr()+4*((j/8)*64);
         dd[j]=(uint64_t)bc.GetPhyAddr()+4*((j/2)*8+(j%2)*512);
       }
       TransDataTo5HD<float>(dd,sd,{false,false,8,8,1});
    }V;Sub(a,orig,bc,48,128,{1,1,0,6,6,1});V;
    Mul(t,a,a,6144);V;{L pair151=buf[12416+32],total151=buf[30208+96];Add(pair151,t,t[8],64,48,{1,2,2,8,16,16});V;Add(total151,pair151,pair151[16],64,16,{1,3,3,8,24,24});V;Add(total151,total151,pair151[8],64,16,{1,1,3,8,8,24});V;BlockReduceSum<float>(s,total151,16,64,1,1,8);V;}
    Adds(s,s,48.e-5f,128);Duplicate(t,6.928203230275509f,128);V;Sqrt(s,s,128);V;Div(s,t,s,128);V;{
       uint64_t sd[16],dd[16];
       #pragma unroll
       for(int j=0;j<16;j++){
         sd[j]=(uint64_t)s.GetPhyAddr()+4*((j/8)*64);
         dd[j]=(uint64_t)bc.GetPhyAddr()+4*((j/2)*8+(j%2)*512);
       }
       TransDataTo5HD<float>(dd,sd,{false,false,8,8,1});
    }V;Mul(a,a,bc,48,128,{1,1,0,6,6,1});V;

    Cast(fp[96],a,RoundMode::CAST_NONE,6144);FWAIT(V_MTE3);
    for(int j=0;j<3;j++)DataCopy(a1[j*2304],fp[j*16],DataCopyParams{132,1,2,0});
    LoadData(b2,b1,LoadData2DParams{0,45,1,0,0,false,0});FWAIT(MTE3_MTE1);
    LoadData(a2[0],a1[0],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[768],a1[16],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[1536],a1[32],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[2304],a1[48],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[3072],a1[64],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[256],a1[2304],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[1024],a1[2320],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[1792],a1[2336],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[2560],a1[2352],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[3328],a1[2368],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[512],a1[4608],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[1280],a1[4624],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[2048],a1[4640],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[2816],a1[4656],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[3584],a1[4672],LoadData2DParams{0,8,1,0,14,false,0});

 FWAIT(MTE1_M);MmadParams par;par.m=128;par.n=48;par.k=240;par.cmatrixInitVal=true;
 Mmad(acc,a2,b2,par);
 if(lo){
         WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
        LoadData(b2[11520],low1,LoadData2DParams{0,45,1,0,0,false,0});
FWAIT(MTE1_M);Mmad(acc[6144],a2,b2[11520],par);
Cast(t,fp[96],RoundMode::CAST_NONE,6144);V;Sub(t,a,t,6144);V;Muls(t,t,1024.f,6144);V;
        auto lower=buf[40000].ReinterpretCast<half>();Duplicate(lower,(half)0,96);Duplicate(lower[6240],(half)0,96);Cast(lower[96],t,RoundMode::CAST_NONE,6144);FWAIT(V_MTE3);
        for(int j=0;j<3;j++)DataCopy(a1[6912+j*2304],lower[j*16],DataCopyParams{132,1,2,0});
        FWAIT(MTE3_MTE1);
FWAIT(M_MTE1);    LoadData(a2[0],a1[6912],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[768],a1[6928],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[1536],a1[6944],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[2304],a1[6960],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[3072],a1[6976],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[256],a1[9216],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[1024],a1[9232],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[1792],a1[9248],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[2560],a1[9264],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[3328],a1[9280],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[512],a1[11520],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[1280],a1[11536],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[2048],a1[11552],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[2816],a1[11568],LoadData2DParams{0,8,1,0,14,false,0});
    LoadData(a2[3584],a1[11584],LoadData2DParams{0,8,1,0,14,false,0});

FWAIT(MTE1_M);par.cmatrixInitVal=false;Mmad(acc[6144],a2,b2,par);
}
    if(secondF&&externalH){FWAIT(MTE3_MTE2);FWAIT(V_MTE2);DataCopy(buf[38000],pref,12288);}
    FWAIT(M_V);
    DataCopyEnhancedParams ep;ep.blockMode=BlockMode::BLOCK_MODE_MATRIX;
    DataCopy(u,acc,DataCopyParams{1,(uint16_t)(lo?48:24),0,0},ep);V;if(lo){Axpy(u,u[6144],.0009765625f,6144);V;}
    if(!secondF)WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    for(int j=0;j<3;j++)for(int k=0;k<16;k+=8)Add(a[j*16+k],u[j*2048+k],p[j*16+k],64,16,{6,2,0,48,16,0});V;
    Add(a,a,buf[secondF?59136:22656],96);Add(a[6048],a[6048],buf[secondF?59232:22752],96);V;if(sharedSlope){LeakyRelu(a,a,slope,6144);V;}
    else{Mul(t,a,c,48,128,{1,1,1,6,6,0});V;Max(a,a,t,6144);V;
    }
    Add(orig,a,orig,6144);FWAIT(V_MTE3);if(secondF){if(!keep){DataCopy(z,orig,6144);SYNC;}else{V;FWAIT(MTE1_MTE2);FWAIT(M_MTE1);}}secondF=!secondF;
}
