#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <tuple>
#include <vector>

struct fill { int32_t expert; int32_t slot; };
struct moe_cache_lru {
    static constexpr int n_class = 8;
    static constexpr float crf_half_life = 128.0f;
    int32_t n_expert = 0, n_slots = 0, empty = 0;
    std::vector<std::vector<int32_t>> slot_map;
    std::vector<int32_t> key_of, prev, next;
    int32_t head[n_class], tail[n_class];
    std::vector<int8_t> list_of;
    int32_t n_filled = 0;
    std::vector<float> crf;
    std::vector<int64_t> last_use, clock;
    void init(int32_t n_layer, int32_t ne, int32_t ns) {
        n_expert=ne;n_slots=ns;empty=ns;slot_map.assign(n_layer,std::vector<int32_t>(ne,ns));key_of.assign(ns,-1);prev.resize(ns);next.resize(ns);
        for(int32_t s=0;s<ns;s++){prev[s]=s-1;next[s]=s+1<ns?s+1:-1;}
        for(int c=0;c<n_class;c++){head[c]=-1;tail[c]=-1;}
        head[0]=0;tail[0]=ns-1;list_of.assign(ns,0);crf.assign((size_t)n_layer*ne,0.0f);last_use.assign((size_t)n_layer*ne,-1);clock.assign(n_layer,0);
    }
    void move(int32_t s,int c){
        const int from=list_of[s];
        if(from==c&&s==tail[from])return;
        if(prev[s]>=0)next[prev[s]]=next[s];else head[from]=next[s];
        if(next[s]>=0)prev[next[s]]=prev[s];else tail[from]=prev[s];
        prev[s]=tail[c];next[s]=-1;
        if(tail[c]>=0)next[tail[c]]=s;else head[c]=s;
        tail[c]=s;list_of[s]=c;
    }
    int32_t make_key(int32_t il,int32_t e)const{return il*n_expert+e;}
    int32_t key_layer(int32_t key)const{return key/n_expert;}
    int32_t key_expert(int32_t key)const{return key%n_expert;}
    int class_of(int32_t key)const{return std::min(n_class-1,(int)std::log2(crf[key]));}
    float decayed_crf(int32_t il,int32_t key)const{return crf[key]*std::exp2(-(clock[il]-last_use[key])/crf_half_life);}
    void use(int32_t il,int32_t key){crf[key]=decayed_crf(il,key)+1.0f;last_use[key]=clock[il];}
    bool is_selected(int32_t il,int32_t key,const std::vector<char>& seen)const{
        return key>=0&&key_layer(key)==il&&seen[key_expert(key)];
    }
    int32_t candidate(int c,int32_t il,const std::vector<char>& seen)const{
        for(int32_t s=head[c];s>=0;s=next[s])if(!is_selected(il,key_of[s],seen))return s;
        return -1;
    }
    int32_t victim(int32_t il,const std::vector<char>& seen)const{
        int32_t res=-1;double res_score=-1.0;
        for(int c=0;c<n_class;c++){
            const int32_t s=candidate(c,il,seen);if(s<0)continue;
            const int32_t key=key_of[s];if(key<0)return s;
            const int64_t age=clock[key_layer(key)]-last_use[key];
            const double score=std::ldexp((double)age,-c);
            if(score>res_score){res=s;res_score=score;}
        }
        if(res<0){fprintf(stderr,"no victim\n");exit(2);}
        return res;
    }
    bool plan(int32_t il,const std::vector<int32_t>& ids,int64_t n_tokens,int32_t n_used,size_t&hits,size_t&miss_count){
        hits=miss_count=0;std::vector<char> seenmark(n_expert,0);std::vector<int32_t> uniq;
        for(int32_t e:ids)if(e>=0&&e<n_expert&&!seenmark[e]){seenmark[e]=1;uniq.push_back(e);}
        if((int32_t)uniq.size()>n_slots)return false;
        auto& slots=slot_map[il];std::vector<int32_t> misses;
        for(int32_t e:uniq){
            const int32_t key=make_key(il,e);use(il,key);
            if(slots[e]<n_slots){move(slots[e],class_of(key));hits++;}else misses.push_back(e);
        }
        std::sort(misses.begin(),misses.end());
        for(int32_t e:misses){
            const int32_t s=victim(il,seenmark);
            if(key_of[s]>=0)slot_map[key_layer(key_of[s])][key_expert(key_of[s])]=empty;else n_filled++;
            const int32_t key=make_key(il,e);key_of[s]=key;slots[e]=s;move(s,class_of(key));miss_count++;
        }
        clock[il]+=n_tokens;return true;
    }
};

template<class T> static void rd(std::ifstream& f,T& v){f.read((char*)&v,sizeof(v));if(!f){fprintf(stderr,"short trace\n");exit(2);}}
struct group_info { uint32_t id,n_expert; std::vector<uint32_t> layers; uint64_t bytes; };
struct rec { int32_t il,n_used; std::vector<int32_t> ids; };
int main(int argc,char**argv){
    if(argc<3){fprintf(stderr,"usage: %s trace slots0,slots1,slots2 [trace2...]\n",argv[0]);return 2;}
    std::vector<int> slots;
    { char * s=strdup(argv[2]); for(char * t=strtok(s,",");t;t=strtok(nullptr,",")) slots.push_back(atoi(t)); free(s); }
    printf("file,group,layers,slots,decode_uses,hits,misses,hit_rate,miss_bytes,miss_bytes_per_token\n");
    for(int ai=1;ai<argc;ai+=2?0:1) break;
    for(int ai=1;ai<argc;ai++){
        if(ai==2) continue;
        std::ifstream f(argv[ai],std::ios::binary);char magic[4];f.read(magic,4);if(memcmp(magic,"MCT1",4)){fprintf(stderr,"bad magic\n");return 2;}
        uint32_t nl,nu,ng;rd(f,nl);rd(f,nu);rd(f,ng);
        std::vector<group_info> groups(ng);
        std::map<int,int> group_of;
        for(uint32_t g=0;g<ng;g++){
            uint32_t nl3;rd(f,groups[g].id);rd(f,groups[g].n_expert);rd(f,nl3);
            for(uint32_t i=0;i<nl3;i++){uint32_t il;rd(f,il);groups[g].layers.push_back(il);group_of[(int)il]=(int)g;}
            double dd;rd(f,dd);rd(f,dd);uint64_t uu;rd(f,uu);rd(f,uu);rd(f,uu);uint32_t nt;rd(f,nt);
            groups[g].bytes=0;for(uint32_t i=0;i<nt;i++){rd(f,uu);groups[g].bytes+=uu;}
        }
        std::vector<rec> recs;
        while(f.peek()!=EOF){
            int32_t il,nu2,nids;f.read((char*)&il,4);if(!f)break;rd(f,nu2);rd(f,nids);std::vector<int32_t> ids(nids);f.read((char*)ids.data(),4*nids);recs.push_back({il,nu2,ids});
        }
        size_t first_decode=0;
        for(size_t i=0;i<recs.size();i++) if((int)recs[i].ids.size()!=recs[i].n_used) first_decode=i+1;
        std::vector<moe_cache_lru> lrus(ng);
        for(uint32_t g=0;g<ng;g++) lrus[g].init(nl,groups[g].n_expert,slots.size()>g?slots[g]:0);
        std::vector<size_t> hits(ng),misses(ng),uses(ng);
        size_t decode_records=0;
        for(size_t i=first_decode;i<recs.size();i++){
            auto it=group_of.find(recs[i].il);if(it==group_of.end())continue;
            int g=it->second;size_t h,m;
            if(!lrus[g].plan(recs[i].il,recs[i].ids,recs[i].ids.size()/recs[i].n_used,recs[i].n_used,h,m)){fprintf(stderr,"plan fail\n");return 2;}
            hits[g]+=h;misses[g]+=m;uses[g]+=h+m;decode_records++;
        }
        const double tokens=decode_records/(double)nl;
        for(uint32_t g=0;g<ng;g++){
            printf("%s,%u,%zu,%d,%zu,%zu,%zu,%.6f,%llu,%.2f\n",argv[ai],g,groups[g].layers.size(),slots.size()>g?slots[g]:0,uses[g],hits[g],misses[g],uses[g]?double(hits[g])/uses[g]:0.0,(unsigned long long)(misses[g]*groups[g].bytes),tokens>0?misses[g]*double(groups[g].bytes)/tokens:0.0);
        }
    }
}
