#include "llama-mmap.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <utility>

static size_t align_down(size_t x,size_t a){return x/a*a;}
static size_t align_up(size_t x,size_t a){return (x+a-1)/a*a;}

int main(int argc,char**argv){
    if(argc!=2) return 2;
    const size_t row=880;
    const size_t gate_rows=512;
    const size_t gu_base=7510154432;
    const size_t dn_base=7391263936;
    const size_t gate_bytes=gate_rows*row;
    const size_t down_bytes=2048*220;
    const int trials=32;
    const int k=320;
    std::vector<char> buf(1024*1024);
    llama_file f(argv[1],"rb",true);
    size_t logical=0;
    size_t hyp4096=0;
    size_t hyp512=0;
    size_t runs_total=0;
    auto account_hyp=[&](size_t off,size_t len){
        hyp4096 += align_up(off%4096+len,4096);
        hyp512 += align_up(off%512+len,512);
    };
    auto read_range=[&](size_t off,size_t len){
        f.seek(off,SEEK_SET);
        f.read_raw(buf.data(),len);
        logical += len;
        account_hyp(off,len);
    };
    for(int trial=0;trial<trials;trial++){
        unsigned int seed=20261212u+(unsigned)trial;
        std::vector<int> rows;
        // deterministic simple LGC selection without replacement
        std::vector<int> all(512);
        for(int i=0;i<512;i++) all[i]=i;
        for(int i=511;i>0;i--){
            seed=seed*1664525u+1013904223u;
            int j=(int)(seed%(unsigned)(i+1));
            std::swap(all[i],all[j]);
        }
        rows.assign(all.begin(),all.begin()+k);
        std::sort(rows.begin(),rows.end());
        read_range(gu_base,gate_bytes);
        size_t pos=0;
        while(pos<rows.size()){
            size_t end=pos+1;
            while(end<rows.size()&&rows[end]==rows[end-1]+1) end++;
            size_t first=rows[pos], last=rows[end-1];
            read_range(gu_base+(gate_rows+first)*row,(last-first+1)*row);
            runs_total++;
            pos=end;
        }
        read_range(dn_base,down_bytes);
    }
    auto st=f.io_stats();
    std::printf("{\"alignment\":%zu,\"direct\":%d,\"trials\":%d,\"k\":%d,\"logical_read_bytes\":%llu,\"system_read_request_bytes\":%llu,\"system_read_returned_bytes\":%llu,\"read_syscalls\":%llu,\"alignment_padding_bytes\":%llu,\"fallback_events\":%llu,\"runs_total\":%zu,\"hypothetical4096_request_bytes\":%zu,\"hypothetical512_request_bytes\":%zu}\n",
        f.read_alignment(),(int)f.has_direct_io(),trials,k,
        (unsigned long long)st.logical_read_bytes,(unsigned long long)st.system_read_request_bytes,
        (unsigned long long)st.system_read_returned_bytes,(unsigned long long)st.read_syscalls,
        (unsigned long long)st.alignment_padding_bytes,(unsigned long long)f.io_stats().fallback_events,
        runs_total,hyp4096,hyp512);
}
