#include "boom_read_pacer.h"
#include <iostream>
#include <vector>
#include <cassert>
#include <algorithm>
int main() {
    using namespace std::chrono;
    BoomReadPacer p(1200000000);
    assert(p.chunk(3*1024*1024,4096)==1024*1024);
    assert(p.chunk(4096,4096)==4096);
    try { p.chunk(4097,4096); return 2; } catch(const std::invalid_argument&) {}
    try { p.before_read(2*1024*1024); return 3; } catch(const std::invalid_argument&) {}
    try { BoomReadPacer bad(1400000001); return 4; } catch(const std::invalid_argument&) {}
    BoomReadPacer disabled(0); assert(disabled.chunk(3*1024*1024,4096)==3*1024*1024);
    // Four threads share a single pacing state. Timepoints are issue reservations,
    // not physical disk requests. Test interval invariant with Windows timers.
    const int n=256; std::vector<steady_clock::time_point> ts(n);
    std::vector<std::thread> threads;
    for(int j=0;j<4;j++) threads.emplace_back([&,j]{
        for(int i=j;i<n;i+=4) ts[i]=p.before_read(1024*1024);
    });
    for(auto &t:threads)t.join();
    std::sort(ts.begin(),ts.end());
    const int64_t minimum=(1048576ULL*1000000000ULL+1200000000ULL-1)/1200000000ULL;
    int64_t min_gap=INT64_MAX;
    for(int i=1;i<n;i++) min_gap=std::min(min_gap,duration_cast<nanoseconds>(ts[i]-ts[i-1]).count());
    assert(min_gap>=minimum);
    auto elapsed=duration<double>(ts.back()-ts.front()).count();
    // A long idle cannot accumulate a burst allowance.
    std::this_thread::sleep_for(milliseconds(10));
    auto a=p.before_read(1048576), b=p.before_read(1048576);
    assert(duration_cast<nanoseconds>(b-a).count()>=minimum);
    std::cout<<"PASS 256 reservations, min_gap_ns="<<min_gap<<", required_ns="<<minimum<<", scheduled_MBps="<<(n-1)*1048576/elapsed/1e6<<"\n";
}
