// 128 bins, grouped 5-tap frequency convolution. Read overlapping windows directly into L1.
#define FWAIT(e) do{ SetFlag<HardEvent::e>(0);WaitFlag<HardEvent::e>(0); }while(0)
bool secondF=false;
AI void fconv(G z,G x,G weight,G ln,G bias,G alpha,int lo=0){
    GlobalTensor<half> B;B.SetGlobalBuffer((__gm__ half*)weight.GetPhyAddr());
    LocalTensor<half> a1(TPosition::A1,0,30720),b1(TPosition::B1,(uint32_t)(secondF?393216:65536),11520);
    LocalTensor<half> a2(TPosition::A2,0,30720),b2(TPosition::B2,0,23040);
    L acc(TPosition::CO1,0,6144),u(TPosition::CO2,0,6144);
    L orig=buf[52000],b=buf[14000],p=buf[secondF?59008:22272],c=buf[58880],d=buf[14384];
    L a=buf[16000],t=buf[24000],s=buf[32000],bc=buf[33000];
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
       FWAIT(MTE1_MTE2);GlobalTensor<half> wp;wp.SetGlobalBuffer((__gm__ half*)ptr(pre0).GetPhyAddr());
       LocalTensor<half> dst(TPosition::B1,65536,59904);
       DataCopy(dst,wp,59904);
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
       DataCopy(kf,fn,11520);SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);DataCopy(buf[61728],ptr(pre0-432),432);DataCopy(buf[60544],ptr(pre1-432),432);
}
    
    WholeReduceSum<float>(s,orig,48,128,1,1,6);V;Muls(s,s,1.f/48,128);V;
    Brcb(bc,s,16,{1,8});V;Sub(a,orig,bc,48,128,{1,1,0,6,6,1});V;
    Mul(t,a,a,6144);V;WholeReduceSum<float>(s,t,48,128,1,1,6);V;
    Adds(s,s,48.e-5f,128);Duplicate(t,6.928203230275509f,128);V;Sqrt(s,s,128);V;Div(s,t,s,128);V;Brcb(bc,s,16,{1,8});V;Mul(a,a,bc,48,128,{1,1,0,6,6,1});V;
    
    Cast(fp[96],a,RoundMode::CAST_NONE,6144);FWAIT(V_MTE3);
    for(int j=0;j<3;j++)DataCopy(a1[j*2304],fp[j*16],DataCopyParams{132,1,2,0});
    LoadData(b2,b1,LoadData2DParams{0,45,1,0,0,false,0});FWAIT(MTE3_MTE1);
    
    if(lo){
        FWAIT(MTE3_V);Cast(t,fp[96],RoundMode::CAST_NONE,6144);V;Sub(t,a,t,6144);V;Muls(t,t,1024.f,6144);V;
        Cast(fp[96],t,RoundMode::CAST_NONE,6144);FWAIT(V_MTE3);
        for(int j=0;j<3;j++)DataCopy(a1[6912+j*2304],fp[j*16],DataCopyParams{132,1,2,0});
        FWAIT(MTE3_MTE1);
    LoadData(a2[0],a1[6912],LoadData2DParams{0,8,1,0,14,false,0});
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

        FWAIT(MTE1_M);MmadParams mp;mp.m=128;mp.n=48;mp.k=240;mp.cmatrixInitVal=true;
        Mmad(acc,a2,b2,mp);FWAIT(M_MTE1);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
        LoadData(b2[11520],low1,LoadData2DParams{0,45,1,0,0,false,0});
    }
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
    if(lo){
        par.cmatrixInitVal=false;Mmad(acc,a2,b2[11520],par);FWAIT(M_V);
        DataCopyEnhancedParams ep0;ep0.blockMode=BlockMode::BLOCK_MODE_MATRIX;DataCopy(u,acc,DataCopyParams{1,24,0,0},ep0);V;Muls(t,u,.0009765625f,6144);FWAIT(V_M);par.cmatrixInitVal=true;
    }
    if(secondF&&externalH){FWAIT(MTE3_MTE2);FWAIT(V_MTE2);DataCopy(buf[38000],pref,12288);}
    Mmad(acc,a2,b2,par);FWAIT(M_V);
    DataCopyEnhancedParams ep;ep.blockMode=BlockMode::BLOCK_MODE_MATRIX;
    DataCopy(u,acc,DataCopyParams{1,24,0,0},ep);V;if(lo){Add(u,u,t,6144);V;}
    if(!secondF)WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    for(int j=0;j<3;j++)Add(a[j*16],u[j*2048],p[j*16],16,128,{1,1,1,6,2,0});V;
    Add(a,a,buf[secondF?59136:22656],96);Add(a[6048],a[6048],buf[secondF?59232:22752],96);V;if(sharedSlope){LeakyRelu(a,a,slope,6144);V;}
    else{Mins(t,a,0.f,6144);Maxs(a,a,0.f,6144);V;
    Mul(t,t,c,48,128,{1,1,1,6,6,0});V;Add(a,a,t,6144);V;
    }
    Add(orig,a,orig,6144);FWAIT(V_MTE3);if(secondF){if(!keep){DataCopy(z,orig,6144);SYNC;}else{V;FWAIT(MTE1_MTE2);FWAIT(M_MTE1);}}secondF=!secondF;
}


