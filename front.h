AI void front(G z,G x,G state,G next,G second){
    L raw=buf,st=buf[4352],mag=buf[5504],tmp=buf[6800],spec=buf[8200],dest=buf[11000];
    DataCopy(raw,x,4224);DataCopy(st,state,1056);SYNC;
    for(int t=0;t<2;t++){
        L re=buf[14000],im=buf[15504];
        DataCopy(re,raw[t*264],DataCopyParams{4,33,99,0});
        DataCopy(im,raw[t*264+528],DataCopyParams{4,33,99,0});SYNC;
        Mul(mag,re,re,1056);Mul(tmp,im,im,1056);V;
        Add(mag,mag,tmp,1056);V;Sqrt(mag,mag,1056);Muls(st,st,0.99f,1056);V;
        Muls(mag,mag,0.01f,1056);V;Add(st,st,mag,1056);V;
        Sqrt(mag,st,1056);V;Adds(mag,mag,1.e-8f,1056);V;
        Div(re,re,mag,1056);Div(im,im,mag,1056);SYNC;
        uint64_t dst[16],src[16];
        for(int j=0;j<16;j++){
            src[j]=(uint64_t)((j%2)?im.GetPhyAddr():re.GetPhyAddr())+4*((j%8/2)*264+(j/8)*8);
            dst[j]=(uint64_t)dest.GetPhyAddr()+4*((j/2+j%2*8)*8);
        }
        TransDataTo5HD<float>(dst,src,{false,false,16,16,2});SYNC;
        if(t)DataCopy(second,dest,2048);else DataCopy(z,dest,2048);
        SYNC;
    }
    DataCopy(next,st,1056);SYNC;
}
