// Per-core staging for the public SpatialNet tensors. All copies are in the same launch.
#define IO_FN __aicore__ __attribute__((noinline)) void
// 310P DMA requires 32-byte transfers. The last transfer overlaps seven
// identical words; never touch the next request or bytes past this tensor.
AI void readSpec(GM_ADDR p,int r,int pos,int count){
    G src;src.SetGlobalBuffer((__gm__ float*)p+257*r*count);
    for(int j=0;j<count;j++){
        DataCopy(buf[pos+j*264],src[j*257],256);
        DataCopy(buf[20000+pos+j*264],src[j*257+249],8);
    }
}
AI void saveSpec(GM_ADDR p,int r,int pos){
    G dst;dst.SetGlobalBuffer((__gm__ float*)p+257*r);
    for(int j=0;j<8;j++)buf.SetValue(20000+pos+j,buf.GetValue(pos+249+j));
    DataCopy(dst,buf[pos],256);SYNC;DataCopy(dst[249],buf[20000+pos],8);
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
    if(reverse){
        for(int i=0;i<48;i+=8){
            uint64_t dst[16],src[16];
            for(int j=0;j<16;j++){
                src[j]=(uint64_t)buf.GetPhyAddr()+4*(j*48+i);
                dst[j]=(uint64_t)out.GetPhyAddr()+4*((i+j/2)*512+j%2*8);
            }
            TransDataTo5HD<float>(dst,src,{false,false,32,2,96});
        }
    }else for(int i=0;i<rows;i+=16){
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
