#define DW(e) do{SetFlag<HardEvent::e>(EVENT_ID5);WaitFlag<HardEvent::e>(EVENT_ID5);}while(0)
template<bool slide,bool act=false> __aicore__ __attribute__((noinline)) void tailConv(int z,int weight,int bias,int low){
 LocalTensor<half> a1(TPosition::A1,0,36864),b1(TPosition::B1,98304,13824);
 LocalTensor<half> a2(TPosition::A2,0,18432),b2(TPosition::B2,0,13824);
 constexpr bool together=slide?(act?false:false):true;L acc(TPosition::CO1,0,24576),u(TPosition::CO2,0,24576);
 GlobalTensor<half> W,R;W.SetGlobalBuffer((__gm__ half*)ptr(weight).GetPhyAddr());R.SetGlobalBuffer((__gm__ half*)ptr(low).GetPhyAddr());
 L b=buf[62464],tmp=buf[40960];auto ph=buf[slide?31232:30720].ReinterpretCast<half>();
 SYNC;DataCopy(b1,W,6912);DataCopy(b1[6912],R,6912);DataCopy(b,ptr(bias),48);
 for(int r=0;r<256;r+=128){
    if(slide){
      if(!r){
        auto lo204=buf[24576].ReinterpretCast<half>();Duplicate(lo204,(half)0,48);Duplicate(lo204[12336],(half)0,48);Duplicate(ph,(half)0,48);Duplicate(ph[12336],(half)0,48);V;
        Cast(ph[48],buf,RoundMode::CAST_NONE,12288);DW(V_MTE3);
        for(int j=0;j<3;j++)DataCopy(a1[j*4352],ph[j*16],DataCopyParams{258,1,2,0});
        Cast(buf[12288],ph[48],RoundMode::CAST_NONE,12288);V;Sub(buf,buf,buf[12288],12288);V;
        Muls(buf,buf,1024.f,12288);V;Cast(lo204[48],buf,RoundMode::CAST_NONE,12288);DW(V_MTE3);
        for(int j=0;j<3;j++)DataCopy(a1[13056+j*4352],lo204[j*16],DataCopyParams{258,1,2,0});
      }
    }else{
      for(int j=0;j<2;j++)DataCopy(buf[j*6144],ptr(args[j]+r*48),6144);
      SYNC;
      if(r){DataCopy(buf[12288],buf[18432],6144);V;}
      tmp=buf[r?18432:24576];auto stage204=buf[r?36864:43008].ReinterpretCast<half>();Cast(stage204,buf,RoundMode::CAST_NONE,18432);DW(V_MTE3);
      for(int j=0;j<9;j++)DataCopy(a1[j*2048],stage204[j/3*6144+j%3*16],DataCopyParams{128,1,2,0});
      Cast(tmp,stage204,RoundMode::CAST_NONE,18432);V;Sub(buf,buf,tmp,18432);V;Muls(buf,buf,1024.f,18432);V;auto low233=tmp.ReinterpretCast<half>();Cast(low233,buf,RoundMode::CAST_NONE,18432);DW(V_MTE3);
      for(int j=0;j<9;j++)DataCopy(a1[18432+j*2048],low233[j/3*6144+j%3*16],DataCopyParams{128,1,2,0});
      DW(V_MTE2);
      if(r&&!together)DataCopy(buf[18432],ptr(left),12288);
    }
    SYNC;
    if(!r)LoadData(b2,b1,LoadData2DParams{0,54,1,0,0,false,0});
    MmadParams par;par.m=128;par.k=144;par.n=48;par.cmatrixInitVal=true;
    for(int l=1;l>=0;l--){
      if(slide){
        for(int k=0;k<3;k++)for(int j=0;j<3;j++)
         LoadData(a2[k*768+j*256],a1[l*13056+j*4352+(r+k)*16],LoadData2DParams{0,8,1,0,8,false,0});
      }else{
        for(int j=0;j<9;j++)LoadData(a2[j*256],a1[l*18432+j*2048],LoadData2DParams{0,8,1,0,8,false,0});
      }
      DW(MTE1_M);Mmad(acc[together?12288+r*48:0],a2,b2[l?0:6912],par);if(l)DW(M_MTE1);par.cmatrixInitVal=false;
    }
    PipeBarrier<PIPE_M>();par.cmatrixInitVal=true;Mmad(acc[together?r*48:6144],a2,b2,par);if(together&&!r){DW(M_MTE1);continue;}DW(M_V);
    DataCopyEnhancedParams ep;ep.blockMode=BlockMode::BLOCK_MODE_MATRIX;

    if constexpr(together){
      DataCopy(u,acc,DataCopyParams{1,96,0,0},ep);V;Axpy(u,u[12288],0.0009765625f,12288);V;
      if constexpr(!slide){DW(V_MTE2);DataCopy(buf[18432],ptr(left),12288);}
      L d=buf[slide?12288:48000];
      for(int h=0;h<2;h++)for(int j=0;j<3;j++)for(int k=0;k<16;k+=8)
        Add(d[h*6144+j*16+k],u[h*6144+j*2048+k],b[j*16+k],64,16,{6,2,0,48,16,0});
      if(!slide||act){V;LeakyRelu(d,d,.01f,12288);}SYNC;
      if(slide){DataCopy(ptr(z),d,12288);SYNC;}
    }else{
     DataCopy(u,acc,DataCopyParams{1,48,0,0},ep);V;Axpy(u[6144],u,0.0009765625f,6144);V;
    L d=buf[act?12288+r*48:slide?33000:48000+r*48];
    for(int j=0;j<3;j++)for(int k=0;k<16;k+=8)Add(d[j*16+k],u[6144+j*2048+k],b[j*16+k],64,16,{6,2,0,48,16,0});
    if(!slide||act){V;LeakyRelu(d,d,.01f,6144);}SYNC;
    if(slide){DataCopy(ptr(z+r*48),d,6144);SYNC;}
    }
 }
}

#undef DW
