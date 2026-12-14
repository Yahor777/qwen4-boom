#include "llama-mmap.h"
#include <algorithm>
#include <cstdio>
#include <vector>

static size_t align_down(size_t x,size_t a){return x/a*a;}
static size_t align_up(size_t x,size_t a){return (x+a-1)/a*a;}
using interval=std::pair<size_t,size_t>;
static std::vector<interval> merge_intervals(std::vector<interval> v){
    std::sort(v.begin(),v.end());
    std::vector<interval> out;
    for(auto x:v){
        if(out.empty()||x.first>out.back().second) out.push_back(x);
        else out.back().second=std::max(out.back().second,x.second);
    }
    return out;
}
static size_t bytes(const std::vector<interval>& v){size_t s=0;for(auto x:v)s+=x.second-x.first;return s;}

int main(int argc,char**argv){
    if(argc!=2) return 2;
    const size_t row=880, gate_rows=512;
    const size_t gu_base=7510154432, dn_base=7391263936;
    const size_t gate_bytes=gate_rows*row, down_bytes=2048*220;
    const int trials=32,k=320;
    std::vector<char> buf(1024*1024);
    llama_file f(argv[1],"rb",true);
    size_t useful_logical=0, merged512=0, merged4096=0, contiguous_runs=0;
    for(int trial=0;trial<trials;trial++){
        unsigned int seed=20261212u+(unsigned)trial;
        std::vector<int> all(512);
        for(int i=0;i<512;i++) all[i]=i;
        for(int i=511;i>0;i--){seed=seed*1664525u+1013904223u;int j=(int)(seed%(unsigned)(i+1));std::swap(all[i],all[j]);}
        std::vector<int> rows(all.begin(),all.begin()+k);
        std::sort(rows.begin(),rows.end());
        std::vector<interval> useful;
        useful.push_back({gu_base,gu_base+gate_bytes});
        size_t pos=0;
        while(pos<rows.size()){
            size_t end=pos+1;
            while(end<rows.size()&&rows[end]==rows[end-1]+1) end++;
            size_t first=rows[pos],last=rows[end-1];
            useful.push_back({gu_base+(gate_rows+first)*row,gu_base+(gate_rows+last+1)*row});
            contiguous_runs++;
            pos=end;
        }
        for(auto x:useful) useful_logical+=x.second-x.first;
        // down is required in full in the current q3_K layout
        useful.push_back({dn_base,dn_base+down_bytes});
        useful_logical+=down_bytes;
        std::vector<interval> a512,a4096;
        for(auto x:useful){
            a512.push_back({align_down(x.first,512),align_up(x.second,512)});
            a4096.push_back({align_down(x.first,4096),align_up(x.second,4096)});
        }
        a512=merge_intervals(a512);
        a4096=merge_intervals(a4096);
        merged512+=bytes(a512);
        merged4096+=bytes(a4096);
        for(auto x:a512){
            size_t len=x.second-x.first;
            if(len>buf.size()) return 3;
            f.seek(x.first,SEEK_SET);
            f.read_raw(buf.data(),len);
        }
    }
    auto st=f.io_stats();
    std::printf("{\"alignment\":%zu,\"direct\":%d,\"trials\":%d,\"k\":%d,\"useful_logical_bytes\":%zu,\"system_read_request_bytes\":%llu,\"system_read_returned_bytes\":%llu,\"read_syscalls\":%llu,\"fallback_events\":%llu,\"contiguous_runs\":%zu,\"merged512_expected_bytes\":%zu,\"merged4096_expected_bytes\":%zu}\n",
        f.read_alignment(),(int)f.has_direct_io(),trials,k,useful_logical,
        (unsigned long long)st.system_read_request_bytes,(unsigned long long)st.system_read_returned_bytes,
        (unsigned long long)st.read_syscalls,(unsigned long long)st.fallback_events,contiguous_runs,merged512,merged4096);
}
