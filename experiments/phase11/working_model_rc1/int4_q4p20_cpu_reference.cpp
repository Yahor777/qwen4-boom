// CPU-only q4p20 layout/reference conformance test. No model weights required.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

static uint16_t fp16_from_f32(float x) {
    uint32_t f; std::memcpy(&f,&x,4);
    uint32_t sign=(f>>16)&0x8000u, exp=(f>>23)&255u, mant=f&0x7fffffu;
    if(exp==255) return (uint16_t)(sign|(mant?0x7e00:0x7c00));
    int e=(int)exp-127+15;
    if(e>=31) return (uint16_t)(sign|0x7c00);
    if(e<=0) {
        if(e<-10) return (uint16_t)sign;
        mant|=0x800000u; uint32_t shift=(uint32_t)(14-e);
        uint32_t half=mant>>shift;
        if((mant>>(shift-1))&1u) half++;
        return (uint16_t)(sign|half);
    }
    uint32_t half=(uint32_t)e<<10|(mant>>13);
    if(mant&0x1000u) half++;
    return (uint16_t)(sign|half);
}

static float f32_from_fp16(uint16_t h) {
    uint32_t sign=(uint32_t)(h&0x8000)<<16, exp=(h>>10)&31, mant=h&1023, f;
    if(exp==0) {
        if(!mant) f=sign;
        else {
            exp=1; while(!(mant&1024)){mant<<=1;exp--;}
            mant&=1023; f=sign|((exp+112)<<23)|(mant<<13);
        }
    } else if(exp==31) f=sign|0x7f800000|(mant<<13);
    else f=sign|((exp+112)<<23)|(mant<<13);
    float x; std::memcpy(&x,&f,4); return x;
}

struct PackedCase {
    uint32_t rows, cols, batch, blocks;
    std::vector<uint8_t> packed;
    std::vector<float> x;
    std::vector<float> expected_weight;
};

static PackedCase make_case(uint32_t rows,uint32_t cols,uint32_t batch,uint32_t seed) {
    PackedCase c{};
    c.rows=rows;c.cols=cols;c.batch=batch;c.blocks=(cols+31)/32;
    c.packed.resize((size_t)rows*c.blocks*20);
    c.x.resize((size_t)cols*batch);
    c.expected_weight.resize((size_t)rows*c.blocks*32);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> sd(0.015625f,0.75f);
    std::uniform_int_distribution<uint32_t> bd(0,255);
    std::uniform_real_distribution<float> xd(-0.5f,0.5f);
    for(auto &v:c.x)v=xd(rng);
    for(uint32_t row=0;row<rows;row++)for(uint32_t b=0;b<c.blocks;b++){
        size_t base=((size_t)row*c.blocks+b)*20;
        uint16_t bits=fp16_from_f32(sd(rng));
        float scale=f32_from_fp16(bits);
        c.packed[base]=(uint8_t)(bits&255);c.packed[base+1]=(uint8_t)(bits>>8);
        c.packed[base+2]=0;c.packed[base+3]=0;
        for(uint32_t j=0;j<16;j++){
            uint8_t q=(uint8_t)bd(rng);
            c.packed[base+4+j]=q;
            c.expected_weight[((size_t)row*c.blocks+b)*32+j]=scale*float(int(q&15)-8);
            c.expected_weight[((size_t)row*c.blocks+b)*32+j+16]=scale*float(int(q>>4)-8);
        }
    }
    return c;
}

static int run_case(uint32_t rows,uint32_t cols,uint32_t batch,uint32_t seed) {
    PackedCase c=make_case(rows,cols,batch,seed);
    double maxabs=0;
    for(uint32_t row=0;row<rows;row++)for(uint32_t lane=0;lane<batch;lane++){
        float sum=0;
        for(uint32_t b=0;b<c.blocks;b++)for(uint32_t j=0;j<16;j++){
            size_t base=((size_t)row*c.blocks+b)*20;
            uint16_t bits=(uint16_t)(c.packed[base]|(c.packed[base+1]<<8));
            float scale=f32_from_fp16(bits);
            uint8_t q=c.packed[base+4+j];
            uint32_t c0=b*32+j,c1=c0+16;
            if(c0<cols)sum+=scale*float(int(q&15)-8)*c.x[(size_t)c0*batch+lane];
            if(c1<cols)sum+=scale*float(int(q>>4)-8)*c.x[(size_t)c1*batch+lane];
        }
        double ref=0;
        for(uint32_t col=0;col<cols;col++)ref+=(double)c.expected_weight[(size_t)row*c.blocks*32+col]*c.x[(size_t)col*batch+lane];
        maxabs=std::max(maxabs,std::abs((double)sum-ref));
    }
    double tol=1e-4*cols;
    if(!(maxabs<=tol)) {
        std::cerr<<"FAIL rows="<<rows<<" cols="<<cols<<" batch="<<batch<<" maxabs="<<maxabs<<" tol="<<tol<<"\n";
        return 1;
    }
    std::cout<<"PASS rows="<<rows<<" cols="<<cols<<" batch="<<batch<<" maxabs="<<maxabs<<"\n";
    return 0;
}

int main() {
    int rc=0;
    rc|=run_case(1,1,1,11);
    rc|=run_case(3,17,2,12);
    rc|=run_case(5,32,8,13);
    rc|=run_case(7,511,4,14);
    rc|=run_case(4,2048,8,15);
    return rc;
}
