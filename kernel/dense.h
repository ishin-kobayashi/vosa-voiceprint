template<int J> __aicore__ __attribute__((noinline)) void dense(int z,int x,int w,int b,int lo){
 constexpr int K=48*J,D=128*K;
 LocalTensor<half> a1(TPosition::A1,0,2*D),b1(TPosition::B1,131072,2*K*48);
 LocalTensor<half> a2(TPosition::A2,0,D),b2(TPosition::B2,0,2*K*48);
 L c(TPosition::CO1,0,12288),u(TPosition::CO2,0,12288);
 GlobalTensor<half> B,R;B.SetGlobalBuffer((__gm__ half*)ptr(w).GetPhyAddr());R.SetGlobalBuffer((__gm__ half*)ptr(lo).GetPhyAddr());
 auto fp=buf[32768].ReinterpretCast<half>();L t=buf[48128],bb=buf[62528];
 DataCopy(b1,B,K*48);DataCopy(b1[K*48],R,K*48);DataCopy(bb,ptr(b),48);
 if(J==5){slide4(args[4]);}
 else for(int j=0;j<J;j++)DataCopy(buf[j*6144],ptr(J==1?x:args[j]),6144);
 DW(MTE2_V);

 Cast(fp,buf,RoundMode::CAST_NONE,D);DW(V_MTE3);
 for(int j=0;j<J*3;j++)DataCopy(a1[j*2048],fp[(j/3)*6144+j%3*16],DataCopyParams{128,1,2,0});
 auto tail229=buf.ReinterpretCast<half>();
 #pragma unroll
 for(int j=0;j<J;j+=2){
   int count=(j+1<J)?12288:6144;
   Cast(t,fp[j*6144],RoundMode::CAST_NONE,count);V;
   Sub(t,buf[j*6144],t,count);V;Muls(t,t,1024.f,count);V;

   Cast(tail229[j*6144],t,RoundMode::CAST_NONE,count);V;
 }
  DW(V_MTE3);
 for(int j=0;j<J*3;j++)DataCopy(a1[D+j*2048],tail229[(j/3)*6144+j%3*16],DataCopyParams{128,1,2,0});
 DW(MTE2_MTE1);LoadData(b2,b1,LoadData2DParams{0,6*K/16,1,0,0,false,0});
 DW(MTE3_MTE1);
 MmadParams mp;mp.m=128;mp.n=48;mp.k=K;mp.cmatrixInitVal=true;
 for(int l=1;l>=0;l--){
   for(int j=0;j<8;j++)LoadData(a2[j*K*16],a1[l*D+j*256],LoadData2DParams{0,K/16,8,0,0,false,0});
   DW(MTE1_M);Mmad(c,a2,b2[l?0:K*48],mp);DW(M_MTE1);mp.cmatrixInitVal=false;
 }
 PipeBarrier<PIPE_M>();mp.cmatrixInitVal=true;Mmad(c[6144],a2,b2,mp);DW(M_V);
 DataCopyEnhancedParams ep;ep.blockMode=BlockMode::BLOCK_MODE_MATRIX;
 DataCopy(u,c,DataCopyParams{1,48,0,0},ep);V;Axpy(u[6144],u,0.0009765625f,6144);V;t=u[6144];
  for(int j=0;j<3;j++)for(int k=0;k<16;k+=8)Add(buf[j*16+k],t[j*2048+k],bb[j*16+k],64,16,{6,2,0,48,16,0});
 V;if(J==1){SYNC;return;}if(J==5){DataCopy(buf[52000],buf,6144);}else{DW(V_MTE3);DataCopy(ptr(z),buf,6144);}SYNC;
}

__aicore__ __attribute__((noinline)) void pair239(int z,int x,int w,int b,int lo){
 constexpr int J=4,K=96,D=256*K;
 LocalTensor<half> a1(TPosition::A1,0,2*D),b1(TPosition::B1,131072,2*K*48);
 LocalTensor<half> a2(TPosition::A2,0,D),b2(TPosition::B2,0,2*K*48);
 L c(TPosition::CO1,0,24576),u(TPosition::CO2,0,24576);
 GlobalTensor<half> B,R;B.SetGlobalBuffer((__gm__ half*)ptr(w).GetPhyAddr());R.SetGlobalBuffer((__gm__ half*)ptr(lo).GetPhyAddr());
 auto fp=buf[32768].ReinterpretCast<half>();L t=buf[48128],bb=buf[62528];
 DataCopy(b1,B,K*48);DataCopy(b1[K*48],R,K*48);DataCopy(bb,ptr(b),48);
DataCopy(buf[6144],ptr(0),6144);DataCopy(buf[18432],ptr(16384),6144); DW(MTE2_V);

 DataCopy(buf[12288],buf,6144);V;Cast(fp,buf,RoundMode::CAST_NONE,D);DW(V_MTE3);
 for(int j=0;j<6;j++)DataCopy(a1[j*4096],fp[(j/3)*6144+j%3*16],DataCopyParams{128,1,2,0});
 for(int j=0;j<6;j++)DataCopy(a1[j*4096+2048],fp[12288+(j/3)*6144+j%3*16],DataCopyParams{128,1,2,0});
 auto tail229=buf.ReinterpretCast<half>();
 #pragma unroll
 for(int j=0;j<J;j+=2){
   int count=(j+1<J)?12288:6144;
   Cast(t,fp[j*6144],RoundMode::CAST_NONE,count);V;
   Sub(t,buf[j*6144],t,count);V;Muls(t,t,1024.f,count);V;

   Cast(tail229[j*6144],t,RoundMode::CAST_NONE,count);V;
 }
  DW(V_MTE3);
 for(int j=0;j<6;j++)DataCopy(a1[D+j*4096],tail229[(j/3)*6144+j%3*16],DataCopyParams{128,1,2,0});
 for(int j=0;j<6;j++)DataCopy(a1[D+j*4096+2048],tail229[12288+(j/3)*6144+j%3*16],DataCopyParams{128,1,2,0});
 DW(MTE2_MTE1);LoadData(b2,b1,LoadData2DParams{0,6*K/16,1,0,0,false,0});
 DW(MTE3_MTE1);
 MmadParams mp;mp.m=256;mp.n=48;mp.k=K;mp.cmatrixInitVal=true;
 for(int l=1;l>=0;l--){
   for(int j=0;j<16;j++)LoadData(a2[j*K*16],a1[l*D+j*256],LoadData2DParams{0,K/16,16,0,0,false,0});
   DW(MTE1_M);Mmad(c,a2,b2[l?0:K*48],mp);DW(M_MTE1);mp.cmatrixInitVal=false;
 }
 PipeBarrier<PIPE_M>();mp.cmatrixInitVal=true;Mmad(c[12288],a2,b2,mp);DW(M_V);
 DataCopyEnhancedParams ep;ep.blockMode=BlockMode::BLOCK_MODE_MATRIX;
 DataCopy(u,c,DataCopyParams{1,96,0,0},ep);V;Axpy(u[12288],u,0.0009765625f,12288);V;t=u[12288];
  for(int j=0;j<3;j++)for(int k=0;k<16;k+=8)Add(buf[32768+j*16+k],t[j*4096+k],bb[j*16+k],64,32,{6,2,0,48,16,0});
 V;DW(V_MTE3);DataCopy(ptr(6144),buf[38912],6144);DataCopy(buf[52000],buf[32768],6144);SYNC;}
