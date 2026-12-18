#define DW(e) do{SetFlag<HardEvent::e>(EVENT_ID5);WaitFlag<HardEvent::e>(EVENT_ID5);}while(0)
template<bool slide,bool act=false> __aicore__ __attribute__((noinline)) void tailConv(int z,int weight,int bias,int low){
 LocalTensor<half> a1(TPosition::A1,0,36864),b1(TPosition::B1,98304,13824);
 LocalTensor<half> a2(TPosition::A2,0,18432),b2(TPosition::B2,0,13824);
 L acc(TPosition::CO1,0,12288),u(TPosition::CO2,0,6144);
 GlobalTensor<half> W,R;W.SetGlobalBuffer((__gm__ half*)ptr(weight).GetPhyAddr());R.SetGlobalBuffer((__gm__ half*)ptr(low).GetPhyAddr());
 L b=buf[62464],tmp=buf[40960];auto ph=buf[30720].ReinterpretCast<half>();
 SYNC;DataCopy(b1,W,6912);DataCopy(b1[6912],R,6912);DataCopy(b,ptr(bias),48);
 for(int r=0;r<256;r+=128){
    if(slide){
      if(!r){
        Duplicate(ph,(half)0,48);Duplicate(ph[12336],(half)0,48);V;
        Cast(ph[48],buf,RoundMode::CAST_NONE,12288);SYNC;
        for(int j=0;j<3;j++)DataCopy(a1[j*4352],ph[j*16],DataCopyParams{258,1,2,0});
        Cast(buf[12288],ph[48],RoundMode::CAST_NONE,12288);V;Sub(buf,buf,buf[12288],12288);V;
        Muls(buf,buf,1024.f,12288);SYNC;Cast(ph[48],buf,RoundMode::CAST_NONE,12288);SYNC;
        for(int j=0;j<3;j++)DataCopy(a1[13056+j*4352],ph[j*16],DataCopyParams{258,1,2,0});
      }
    }else{
      for(int j=0;j<2;j++)DataCopy(buf[j*6144],ptr(args[j]+r*48),6144);
      SYNC;
      if(r){DataCopy(buf[12288],buf[18432],6144);V;}
      Cast(ph,buf,RoundMode::CAST_NONE,18432);DW(V_MTE3);
      for(int j=0;j<9;j++)DataCopy(a1[j*2048],ph[j/3*6144+j%3*16],DataCopyParams{128,1,2,0});
      for(int l=0;l<3;l++){
        L a=buf[l*6144];
        Cast(tmp,ph[l*6144],RoundMode::CAST_NONE,6144);V;Sub(a,a,tmp,6144);V;
      }
      Muls(buf,buf,1024.f,18432);DW(MTE3_V);V;Cast(ph,buf,RoundMode::CAST_NONE,18432);DW(V_MTE3);
      for(int j=0;j<9;j++)DataCopy(a1[18432+j*2048],ph[j/3*6144+j%3*16],DataCopyParams{128,1,2,0});
      SYNC;
      if(r)DataCopy(buf[18432],ptr(left),12288);
    }
    SYNC;
    if(!r)LoadData(b2,b1,LoadData2DParams{0,54,1,0,0,false,0});
    MmadParams par;par.m=128;par.k=144;par.n=48;par.cmatrixInitVal=true;
    for(int l=1;l>=0;l--){
      for(int j=0;j<8;j++){
        if(slide){
          for(int k=0;k<3;k++)LoadData(a2[j*2304+k*768],a1[l*13056+(j*16+r+k)*16],LoadData2DParams{0,3,17,0,0,false,0});
        }else LoadData(a2[j*2304],a1[l*18432+j*256],LoadData2DParams{0,9,8,0,0,false,0});
      }
      DW(MTE1_M);Mmad(acc,a2,b2[l?0:6912],par);if(l)DW(M_MTE1);par.cmatrixInitVal=false;
    }
    SetFlag<HardEvent::M_V>(EVENT_ID4);PipeBarrier<PIPE_M>();par.cmatrixInitVal=true;Mmad(acc[6144],a2,b2,par);WaitFlag<HardEvent::M_V>(EVENT_ID4);
    DataCopyEnhancedParams ep;ep.blockMode=BlockMode::BLOCK_MODE_MATRIX;
    DataCopy(u,acc,DataCopyParams{1,24,0,0},ep);V;Muls(tmp,u,0.0009765625f,6144);SYNC;
    DataCopy(u,acc[6144],DataCopyParams{1,24,0,0},ep);V;Add(tmp,tmp,u,6144);V;
    L d=buf[act?12288+r*48:slide?33000:48000+r*48];
    for(int j=0;j<3;j++)Add(d[j*16],tmp[j*2048],b[j*16],16,128,{1,1,1,6,2,0});
    if(!slide||act){V;LeakyRelu(d,d,.01f,6144);}SYNC;
    if(slide){DataCopy(ptr(z+r*48),d,6144);SYNC;}
 }
}

#undef DW
