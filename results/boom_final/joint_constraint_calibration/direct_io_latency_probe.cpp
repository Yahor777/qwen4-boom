#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <time.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <random>
#include <string>

static double now_s() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static bool bench_read(const char * path, size_t size, int iters, bool random_offsets, double & avg_ms, double & min_ms, double & max_ms, double & gb_s) {
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) { perror("open read"); return false; }
    struct stat st{};
    if (fstat(fd, &st) != 0) { perror("stat"); close(fd); return false; }
    void * buf = nullptr;
    if (posix_memalign(&buf, 4096, size) != 0) { close(fd); return false; }
    memset(buf, 0, size);
    size_t maxoff = st.st_size > (off_t)size ? (size_t)st.st_size - size : 0;
    maxoff &= ~(size_t)4095;
    std::mt19937_64 rng(1234567 + size + (random_offsets ? 1 : 0));
    std::vector<double> times;
    times.reserve(iters);
    size_t pos = 0;
    for (int i = 0; i < iters; i++) {
        off_t off;
        if (random_offsets && maxoff >= 4096) {
            off = (off_t)((rng() % (maxoff / 4096 + 1)) * 4096);
        } else {
            off = (off_t)pos;
            pos = (pos + size + 4096) % (maxoff + 1);
            pos &= ~(size_t)4095;
        }
        double t0 = now_s();
        ssize_t n = pread(fd, buf, size, off);
        double t1 = now_s();
        if (n != (ssize_t)size) { fprintf(stderr,"short read %zd/%zu errno %d\n",n,size,errno); free(buf); close(fd); return false; }
        times.push_back((t1-t0)*1e3);
    }
    double sum=0; min_ms=times[0]; max_ms=times[0];
    for(double x:times){sum+=x;min_ms=std::min(min_ms,x);max_ms=std::max(max_ms,x);}
    avg_ms=sum/times.size(); gb_s=(double)size/(avg_ms/1000.0)/1e9;
    free(buf); close(fd); return true;
}

static bool bench_write(const char * path, size_t size, int iters, double & avg_ms, double & min_ms, double & max_ms, double & gb_s) {
    int fd = open(path, O_CREAT|O_TRUNC|O_WRONLY|O_DIRECT, 0600);
    if (fd < 0) { perror("open write"); return false; }
    void * buf = nullptr;
    if (posix_memalign(&buf, 4096, size) != 0) { close(fd); return false; }
    memset(buf, 0x5a, size);
    std::vector<double> times;
    off_t off=0;
    for(int i=0;i<iters;i++){
        double t0=now_s();
        ssize_t n=pwrite(fd,buf,size,off);
        double t1=now_s();
        if(n!=(ssize_t)size){fprintf(stderr,"short write %zd/%zu errno %d\n",n,size,errno);free(buf);close(fd);return false;}
        times.push_back((t1-t0)*1e3);off+=size;
    }
    fsync(fd);
    double sum=0;min_ms=times[0];max_ms=times[0];
    for(double x:times){sum+=x;min_ms=std::min(min_ms,x);max_ms=std::max(max_ms,x);}
    avg_ms=sum/times.size();gb_s=(double)size/(avg_ms/1000.0)/1e9;
    free(buf);close(fd);unlink(path);return true;
}

int main(int argc,char**argv){
    if(argc<3){fprintf(stderr,"usage: %s readfile outfile.json [writefile]\n",argv[0]);return 2;}
    printf("{\n  \"schema\":\"qwen4boom.direct-io-latency-probe.v1\",\n  \"hardware\":\"linux cloud VM, not RX570 target\",\n  \"read_file\":\"%s\",\n  \"reads\":[\n",argv[1]);
    bool first=true;
    for(size_t size: {(size_t)4096,(size_t)65536,(size_t)1048576,(size_t)1351680}){
        int iters=size>=1048576?30:100;
        for(int mode=0;mode<2;mode++){
            double avg,mn,mx,gbs;
            if(!bench_read(argv[1],size,iters,mode==1,avg,mn,mx,gbs))return 1;
            printf("%s    {\"size_bytes\":%zu,\"pattern\":\"%s\",\"iters\":%d,\"avg_ms\":%.6f,\"min_ms\":%.6f,\"max_ms\":%.6f,\"decimal_gb_per_s\":%.3f}",first?"":",\n",size,mode?"random_offset":"rotating_offset",iters,avg,mn,mx,gbs);
            first=false;
        }
    }
    printf("\n  ]");
    if(argc>3){
        printf(",\n  \"writes\":[\n");
        first=true;
        for(size_t size:{(size_t)4096,(size_t)65536,(size_t)1048576}){
            int iters=size>=1048576?30:100;
            double avg,mn,mx,gbs;
            if(!bench_write(argv[3],size,iters,avg,mn,mx,gbs))return 1;
            printf("%s    {\"size_bytes\":%zu,\"iters\":%d,\"avg_ms\":%.6f,\"min_ms\":%.6f,\"max_ms\":%.6f,\"decimal_gb_per_s\":%.3f}",first?"":",\n",size,iters,avg,mn,mx,gbs);
            first=false;
        }
        printf("\n  ]");
    }
    printf("\n}\n");
    return 0;
}
