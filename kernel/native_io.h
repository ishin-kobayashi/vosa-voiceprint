// Per-core staging for the public SpatialNet tensors. All copies are in the same launch.
#define IO_FN __aicore__ __attribute__((noinline)) void
// 310P DMA requires 32-byte transfers. The last transfer overlaps seven
// identical words; never touch the next request or bytes past this tensor.
IO_FN spectrum(GM_ADDR ptr0,int row,int pos,int count,bool reverse){
    G external,internal;
    external.SetGlobalBuffer((__gm__ float*)ptr0+row*count*257);
    internal.SetGlobalBuffer((count==4?base[1]:base[reverse?4:2])+pos);
    for(int i=0;i<count;i++){
        if(reverse){
            DataCopy(buf,internal[i*264],264);SYNC;
            for(int k=0;k<8;k++)buf.SetValue(264+k,buf.GetValue(249+k));
            SYNC;DataCopy(external[i*257],buf,256);SYNC;
            DataCopy(external[i*257+249],buf[264],8);SYNC;
        }else{
            DataCopy(buf,external[i*257],256);
            DataCopy(buf[264],external[i*257+249],8);SYNC;
            buf.SetValue(256,buf.GetValue(271));
            for(int k=257;k<264;k++)buf.SetValue(k,0.f);
            SYNC;DataCopy(internal[i*264],buf,264);SYNC;
        }
    }
}
IO_FN recurrent(GM_ADDR ptr0,int row,int pos,int slot,bool reverse){
    G external,internal;
    external.SetGlobalBuffer((__gm__ float*)ptr0+row*12288);
    internal.SetGlobalBuffer(base[reverse?4:2]+pos);
    if(reverse){
        DataCopy(buf,internal,12288);SYNC;
        for(int k=0;k<6;k++)DataCopy(external[k*16],buf[k*2048],DataCopyParams{128,2,0,10});
    }else{
        for(int k=0;k<6;k++)DataCopy(buf[k*2048],external[k*16],DataCopyParams{128,2,10,0});
        SYNC;DataCopy(internal,buf,12288);
        if(slot>=0){
            GlobalTensor<half> shadow;
            shadow.SetGlobalBuffer((__gm__ half*)(base[2]+664608)+slot*12288);
            auto halves=buf[12288].ReinterpretCast<half>();
            Cast(halves,buf,RoundMode::CAST_NONE,12288);SYNC;
            DataCopy(shadow,halves,12288);
        }
    }
    SYNC;
}
IO_FN channels(GM_ADDR ptr0,int row,int pos,bool reverse){
    G external,internal;
    external.SetGlobalBuffer((__gm__ float*)ptr0+row*24576);
    internal.SetGlobalBuffer(base[reverse?4:2]+pos);
    if(reverse)DataCopy(buf,internal,24576);
    else DataCopy(buf,external,24576);
    SYNC;
    int rows=reverse?512:48,cols=reverse?48:512;
    L out=buf[24576];
    for(int i=0;i<rows;i+=16){
        uint64_t dst[16],src[16];
        for(int j=0;j<16;j++){
            src[j]=(uint64_t)buf.GetPhyAddr()+4*((i+j)*cols);
            dst[j]=(uint64_t)out.GetPhyAddr()+4*(i+j/2*rows+j%2*8);
        }
        TransDataTo5HD<float>(dst,src,{false,false,(uint8_t)(cols/8),(uint16_t)rows,1});
    }
    SYNC;
    if(reverse)DataCopy(external,out,24576);
    else DataCopy(internal,out,24576);
    SYNC;
}
#undef IO_FN
