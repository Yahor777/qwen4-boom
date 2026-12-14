#include "llama-mmap.h"
#include <cstdio>
int main(int argc,char**argv){
    llama_file f(argv[1],"rb",true);
    std::printf("alignment=%zu direct=%d size=%zu\n",f.read_alignment(),(int)f.has_direct_io(),(size_t)f.size());
}
