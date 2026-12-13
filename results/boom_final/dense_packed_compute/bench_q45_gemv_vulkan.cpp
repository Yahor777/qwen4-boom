#include <vulkan/vulkan.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

#define CK(x) do { VkResult e=(x); if(e!=VK_SUCCESS){fprintf(stderr,"vk error %d at %s:%d\n",(int)e,__FILE__,__LINE__);exit(2);} } while(0)

constexpr int GROUP=32;
constexpr int PACK_BYTES=16;
constexpr int GROUP_BYTES=18;

static uint16_t f32_to_f16(float x) {
    uint32_t b;memcpy(&b,&x,4);
    uint32_t sign=(b>>16)&0x8000;int e=(int)((b>>23)&255)-127+15;uint32_t f=b&0x7fffff;
    if(e<=0)return sign; if(e>=31)return sign|0x7c00;
    return sign|(e<<10)|(f>>13);
}
static float f16_to_f32(uint16_t h) {
    uint32_t sign=(h&0x8000u)<<16, e=(h>>10)&31, f=h&1023, bits;
    if(e==0){ if(!f)bits=sign; else {e=1;while(!(f&1024)){f<<=1;e--;}f&=1023;bits=sign|((e+112)<<23)|(f<<13);} }
    else if(e==31)bits=sign|0x7f800000|(f<<13);
    else bits=sign|((e+112)<<23)|(f<<13);
    float x;memcpy(&x,&bits,4);return x;
}

struct Buf {
    VkBuffer b=nullptr;
    VkDeviceMemory m=nullptr;
    size_t size=0;
};

struct App {
    VkInstance inst{};
    VkPhysicalDevice phys{};
    VkDevice dev{};
    VkQueue queue{};
    uint32_t qfam=0;
    VkCommandPool pool{};
    VkPipelineLayout pl{};
    VkPipeline pipe{};
    VkDescriptorSetLayout dsl{};
    VkDescriptorPool dp{};
    VkDescriptorSet ds{};
};

static uint32_t memtype(App&a,uint32_t bits,VkMemoryPropertyFlags req){
    VkPhysicalDeviceMemoryProperties mp;vkGetPhysicalDeviceMemoryProperties(a.phys,&mp);
    for(uint32_t i=0;i<mp.memoryTypeCount;i++) if((bits&(1u<<i)) && (mp.memoryTypes[i].propertyFlags&req)==req)return i;
    fprintf(stderr,"no memory type\n");exit(2);
}
static Buf makebuf(App&a,size_t size,VkBufferUsageFlags use,VkMemoryPropertyFlags props){
    Buf r;r.size=size;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};bi.size=size;bi.usage=use;bi.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
    CK(vkCreateBuffer(a.dev,&bi,nullptr,&r.b));
    VkMemoryRequirements mr;vkGetBufferMemoryRequirements(a.dev,r.b,&mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};ai.allocationSize=mr.size;ai.memoryTypeIndex=memtype(a,mr.memoryTypeBits,props);
    CK(vkAllocateMemory(a.dev,&ai,nullptr,&r.m));CK(vkBindBufferMemory(a.dev,r.b,r.m,0));
    return r;
}
static void freebuf(App&a,Buf&b){if(b.b)vkDestroyBuffer(a.dev,b.b,nullptr);if(b.m)vkFreeMemory(a.dev,b.m,nullptr);b={};}
static void writehost(App&a,Buf&b,const void*src,size_t size){
    void*p;CK(vkMapMemory(a.dev,b.m,0,size,0,&p));memcpy(p,src,size);vkUnmapMemory(a.dev,b.m);
}
static void readhost(App&a,Buf&b,void*dst,size_t size){
    void*p;CK(vkMapMemory(a.dev,b.m,0,size,0,&p));memcpy(dst,p,size);vkUnmapMemory(a.dev,b.m);
}
static VkCommandBuffer begin_cmd(App&a){
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ai.commandPool=a.pool;ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ai.commandBufferCount=1;
    VkCommandBuffer c;CK(vkAllocateCommandBuffers(a.dev,&ai,&c));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    CK(vkBeginCommandBuffer(c,&bi));return c;
}
static void submit_wait(App&a,VkCommandBuffer c){
    CK(vkEndCommandBuffer(c));
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};VkFence f;CK(vkCreateFence(a.dev,&fi,nullptr,&f));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.commandBufferCount=1;si.pCommandBuffers=&c;
    CK(vkQueueSubmit(a.queue,1,&si,f));CK(vkWaitForFences(a.dev,1,&f,VK_TRUE,UINT64_MAX));
    vkDestroyFence(a.dev,f,nullptr);vkFreeCommandBuffers(a.dev,a.pool,1,&c);
}
static void copy_to_device(App&a,const void*src,size_t size,Buf&dst){
    Buf st=makebuf(a,size,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    writehost(a,st,src,size);
    VkCommandBuffer c=begin_cmd(a);
    VkBufferCopy cp{};cp.size=size;vkCmdCopyBuffer(c,st.b,dst.b,1,&cp);
    submit_wait(a,c);freebuf(a,st);
}

int main(int argc,char**argv){
    if(argc<7){fprintf(stderr,"usage: %s nin nout batch reps iters shader.spv [f32|h2] [workgroup_size]\n",argv[0]);return 2;}
    const bool h2mode=argc>7&&!strcmp(argv[7],"h2");
    const int shader_workgroup=argc>8?atoi(argv[8]):64;
    const bool rowfast=argc>9&&!strcmp(argv[9],"rowfast");
    const bool tilefast=argc>9&&!strcmp(argv[9],"tilefast");
    const int splitrows=argc>9&&!strncmp(argv[9],"split",5)?atoi(argv[9]+5):0;
    const bool vecfast=argc>9&&!strcmp(argv[9],"vecfast");
    const bool lutvec=argc>9&&!strcmp(argv[9],"lutvec");
    const bool splitfast32=argc>9&&!strcmp(argv[9],"splitfast32");
    int nin=atoi(argv[1]),nout=atoi(argv[2]),batch=atoi(argv[3]),reps=atoi(argv[4]),iters=atoi(argv[5]);
    if(batch<1||batch>4||nin%32)return 2;
    if(tilefast&&nout%256)return 3;
    if(vecfast&&nout%8)return 3;
    if(lutvec&&(nout%8||batch!=1))return 3;
    App a;
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};app.apiVersion=VK_API_VERSION_1_1;
    VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ii.pApplicationInfo=&app;
    CK(vkCreateInstance(&ii,nullptr,&a.inst));
    uint32_t ndev=0;CK(vkEnumeratePhysicalDevices(a.inst,&ndev,nullptr));
    if(!ndev){fprintf(stderr,"no vulkan devices\n");return 3;}
    std::vector<VkPhysicalDevice> devs(ndev);CK(vkEnumeratePhysicalDevices(a.inst,&ndev,devs.data()));
    a.phys=devs[0];
    VkPhysicalDeviceProperties props;vkGetPhysicalDeviceProperties(a.phys,&props);
    uint32_t nq=0;vkGetPhysicalDeviceQueueFamilyProperties(a.phys,&nq,nullptr);
    std::vector<VkQueueFamilyProperties> qp(nq);vkGetPhysicalDeviceQueueFamilyProperties(a.phys,&nq,qp.data());
    for(uint32_t i=0;i<nq;i++)if(qp[i].queueFlags&VK_QUEUE_COMPUTE_BIT){a.qfam=i;break;}
    float prio=1.0f;VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};qi.queueFamilyIndex=a.qfam;qi.queueCount=1;qi.pQueuePriorities=&prio;
    VkPhysicalDeviceShaderFloat16Int8Features f16feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};f2.pNext=&f16feat;vkGetPhysicalDeviceFeatures2(a.phys,&f2);
    if(h2mode&&!f16feat.shaderFloat16){fprintf(stderr,"shaderFloat16 unsupported\n");return 3;}
    const char* exts[]={VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME};
    VkPhysicalDeviceShaderFloat16Int8Features f16enable{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};f16enable.shaderFloat16=h2mode?VK_TRUE:VK_FALSE;
    VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qi;di.enabledExtensionCount=h2mode?1u:0u;di.ppEnabledExtensionNames=h2mode?exts:nullptr;di.pNext=h2mode?&f16enable:nullptr;
    CK(vkCreateDevice(a.phys,&di,nullptr,&a.dev));vkGetDeviceQueue(a.dev,a.qfam,0,&a.queue);
    VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};pi.queueFamilyIndex=a.qfam;pi.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    CK(vkCreateCommandPool(a.dev,&pi,nullptr,&a.pool));

    VkDescriptorSetLayoutBinding binds[4]{};
    for(int i=0;i<4;i++){binds[i].binding=i;binds[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;binds[i].descriptorCount=1;binds[i].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;}
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};dli.bindingCount=4;dli.pBindings=binds;
    CK(vkCreateDescriptorSetLayout(a.dev,&dli,nullptr,&a.dsl));
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT,0,16};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pli.setLayoutCount=1;pli.pSetLayouts=&a.dsl;pli.pushConstantRangeCount=1;pli.pPushConstantRanges=&pcr;
    CK(vkCreatePipelineLayout(a.dev,&pli,nullptr,&a.pl));
    std::ifstream fs(argv[6],std::ios::binary);std::vector<char> spv((std::istreambuf_iterator<char>(fs)),{});
    if(spv.empty())return 2;
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};smi.codeSize=spv.size();smi.pCode=(const uint32_t*)spv.data();
    VkShaderModule sm;CK(vkCreateShaderModule(a.dev,&smi,nullptr,&sm));
    VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};st.stage=VK_SHADER_STAGE_COMPUTE_BIT;st.module=sm;st.pName="main";
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.stage=st;ci.layout=a.pl;
    CK(vkCreateComputePipelines(a.dev,VK_NULL_HANDLE,1,&ci,nullptr,&a.pipe));
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,4};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};dpi.maxSets=1;dpi.poolSizeCount=1;dpi.pPoolSizes=&ps;
    CK(vkCreateDescriptorPool(a.dev,&dpi,nullptr,&a.dp));
    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};dai.descriptorPool=a.dp;dai.descriptorSetCount=1;dai.pSetLayouts=&a.dsl;
    CK(vkAllocateDescriptorSets(a.dev,&dai,&a.ds));

    const int groups=nin/GROUP;const size_t rb=(size_t)groups*GROUP_BYTES,qmat=rb*nout,qtotal=qmat*reps,xn=(size_t)nin*batch;
    std::vector<unsigned char> w(qtotal);std::vector<float> xh(xn),wref((size_t)nin*nout);
    std::mt19937 rng(1234);std::uniform_real_distribution<float> dist(-1,1);
    for(float&v:xh)v=dist(rng);for(float&v:wref)v=dist(rng)*0.2f;
    for(int m=0;m<reps;m++)for(int r=0;r<nout;r++){
        unsigned char*rowp=w.data()+(size_t)m*qmat+(size_t)r*rb;unsigned char*nibs=rowp,*scales=rowp+(size_t)groups*PACK_BYTES;
        for(int g=0;g<groups;g++){
            float mx=0;for(int i=0;i<GROUP;i++)mx=std::max(mx,std::fabs(wref[(size_t)r*nin+g*GROUP+i]));
            float sc=mx/7.0f;if(sc==0)sc=1e-6f;uint16_t hs=f32_to_f16(sc);memcpy(scales+g*2,&hs,2);
            for(int i=0;i<GROUP/2;i++){
                int idx=g*GROUP+2*i;
                int q0=std::max(0,std::min(15,(int)lrintf(wref[(size_t)r*nin+idx]/sc)+8));
                int q1=std::max(0,std::min(15,(int)lrintf(wref[(size_t)r*nin+idx+1]/sc)+8));
                nibs[g*PACK_BYTES+i]=(unsigned char)(q0|(q1<<4));
            }
        }
    }
    std::vector<unsigned char> wrefpack=w;
    if(rowfast){
        std::vector<unsigned char> wrm=wrefpack;
        const size_t rf_group_bytes=(size_t)18*nout;
        for(int m=0;m<reps;m++)for(int r=0;r<nout;r++)for(int g=0;g<groups;g++){
            const unsigned char*srcrow=wrm.data()+(size_t)m*qmat+(size_t)r*rb;
            unsigned char*dstg=w.data()+(size_t)m*qmat+(size_t)g*rf_group_bytes;
            for(int c=0;c<4;c++)for(int k=0;k<4;k++) dstg[c*(size_t)nout*4+(size_t)r*4+k]=srcrow[g*PACK_BYTES+c*4+k];
            dstg[16*(size_t)nout+(size_t)r*2]=srcrow[groups*PACK_BYTES+g*2];
            dstg[16*(size_t)nout+(size_t)r*2+1]=srcrow[groups*PACK_BYTES+g*2+1];
        }
    }
    if(tilefast){
        std::vector<unsigned char> wrm=wrefpack;
        const int TILE=256;
        const size_t tf_group_bytes=(size_t)18*TILE;
        const size_t tile_bytes=(size_t)groups*tf_group_bytes;
        for(int m=0;m<reps;m++)for(int r=0;r<nout;r++){
            const int tile=r/TILE,trow=r%TILE;
            const unsigned char*srcrow=wrm.data()+(size_t)m*qmat+(size_t)r*rb;
            unsigned char*dsttile=w.data()+(size_t)m*qmat+(size_t)tile*tile_bytes;
            for(int g=0;g<groups;g++){
                unsigned char*dstg=dsttile+(size_t)g*tf_group_bytes;
                for(int c=0;c<4;c++)for(int k=0;k<4;k++) dstg[c*(size_t)TILE*4+(size_t)trow*4+k]=srcrow[g*PACK_BYTES+c*4+k];
                dstg[16*(size_t)TILE+(size_t)trow*2]=srcrow[groups*PACK_BYTES+g*2];
                dstg[16*(size_t)TILE+(size_t)trow*2+1]=srcrow[groups*PACK_BYTES+g*2+1];
            }
        }
    }
    if(splitfast32){
        std::vector<unsigned char> wrm=wrefpack;
        const int SPLIT=32;
        const int nib_words=groups*4;
        for(int m=0;m<reps;m++)for(int r=0;r<nout;r++){
            const unsigned char*srcrow=wrm.data()+(size_t)m*qmat+(size_t)r*rb;
            unsigned char*dstrow=w.data()+(size_t)m*qmat+(size_t)r*rb;
            for(int step=0;step<groups/SPLIT;step++)for(int wi=0;wi<4;wi++)for(int lane=0;lane<SPLIT;lane++){
                const int g=lane+SPLIT*step;
                const unsigned char*src=srcrow+g*PACK_BYTES+wi*4;
                unsigned char*dst=dstrow+4*(step*4*SPLIT+wi*SPLIT+lane);
                memcpy(dst,src,4);
            }
            memcpy(dstrow+groups*PACK_BYTES,srcrow+groups*PACK_BYTES,groups*2);
        }
    }
    if(vecfast||lutvec){
        std::vector<unsigned char> wrm=wrefpack;
        const size_t vf_group_bytes=(size_t)18*nout;
        for(int m=0;m<reps;m++)for(int r=0;r<nout;r++)for(int g=0;g<groups;g++){
            const unsigned char*srcrow=wrm.data()+(size_t)m*qmat+(size_t)r*rb;
            unsigned char*dstg=w.data()+(size_t)m*qmat+(size_t)g*vf_group_bytes;
            memcpy(dstg+(size_t)r*16,srcrow+g*PACK_BYTES,16);
            dstg[16*(size_t)nout+(size_t)r*2]=srcrow[groups*PACK_BYTES+g*2];
            dstg[16*(size_t)nout+(size_t)r*2+1]=srcrow[groups*PACK_BYTES+g*2+1];
        }
    }
    Buf dw=makebuf(a,qtotal,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    const size_t xbytes=h2mode?xn/2*sizeof(uint32_t):xn*sizeof(float);
    Buf dx=makebuf(a,xbytes,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buf dy=makebuf(a,(size_t)reps*nout*batch*sizeof(float),VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buf dl{};
    std::vector<float> lut;
    if(lutvec){
        const int pairs=nin/2;
        lut.resize((size_t)pairs*256);
        for(int p=0;p<pairs;p++)for(int bytev=0;bytev<256;bytev++){
            const int q0=bytev&15,q1=bytev>>4;
            lut[(size_t)p*256+bytev]=(q0-8)*xh[(size_t)2*p]+(q1-8)*xh[(size_t)2*p+1];
        }
        dl=makebuf(a,lut.size()*sizeof(float),VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        writehost(a,dl,lut.data(),lut.size()*sizeof(float));
    } else {
        dl=makebuf(a,4,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    copy_to_device(a,w.data(),qtotal,dw);
    if(h2mode){
        std::vector<uint32_t> xp(xn/2);
        for(size_t i=0;i<xn;i+=2){uint16_t lo=f32_to_f16(xh[i]),hi=f32_to_f16(xh[i+1]);xp[i/2]=(uint32_t)lo|((uint32_t)hi<<16);}
        copy_to_device(a,xp.data(),xp.size()*sizeof(uint32_t),dx);
    } else {
        copy_to_device(a,xh.data(),xn*sizeof(float),dx);
    }
    VkDescriptorBufferInfo db0{dw.b,0,VK_WHOLE_SIZE},db1{dx.b,0,VK_WHOLE_SIZE},db2{dy.b,0,VK_WHOLE_SIZE},db3{dl.b,0,VK_WHOLE_SIZE};
    VkWriteDescriptorSet wr[4]{};
    for(int i=0;i<4;i++){wr[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;wr[i].dstSet=a.ds;wr[i].dstBinding=i;wr[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;wr[i].descriptorCount=1;}
    wr[0].pBufferInfo=&db0;wr[1].pBufferInfo=&db1;wr[2].pBufferInfo=&db2;wr[3].pBufferInfo=&db3;vkUpdateDescriptorSets(a.dev,4,wr,0,nullptr);

    struct PC{int nin,nout,batch,reps;} pc{nin,nout,batch,reps};
    auto record=[&](VkCommandBuffer c){
        vkCmdBindPipeline(c,VK_PIPELINE_BIND_POINT_COMPUTE,a.pipe);
        vkCmdBindDescriptorSets(c,VK_PIPELINE_BIND_POINT_COMPUTE,a.pl,0,1,&a.ds,0,nullptr);
        vkCmdPushConstants(c,a.pl,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(pc),&pc);
        for(int it=0;it<iters;it++){
            if (splitfast32) {
                const int rows_per_block=std::max(1,shader_workgroup/32);
                vkCmdDispatch(c,(nout+rows_per_block-1)/rows_per_block,reps,1);
            } else if (vecfast || lutvec) {
                vkCmdDispatch(c,(nout+shader_workgroup-1)/shader_workgroup,reps,1);
            } else if (splitrows > 0) {
                const int rows_per_block=std::max(1,shader_workgroup/splitrows);
                vkCmdDispatch(c,(nout+rows_per_block-1)/rows_per_block,reps,1);
            } else if (rowfast || tilefast) {
                vkCmdDispatch(c,(nout+shader_workgroup-1)/shader_workgroup,reps,1);
            } else {
                const int groups_local=nin/32;
                const int rows_per_block=std::max(1,64/groups_local);
                vkCmdDispatch(c,(nout+rows_per_block-1)/rows_per_block,reps,1);
            }
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;mb.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(c,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&mb,0,nullptr,0,nullptr);
        }
    };
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ai.commandPool=a.pool;ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ai.commandBufferCount=1;
    VkCommandBuffer c;CK(vkAllocateCommandBuffers(a.dev,&ai,&c));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};CK(vkBeginCommandBuffer(c,&bi));record(c);CK(vkEndCommandBuffer(c));
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};VkFence fence;CK(vkCreateFence(a.dev,&fi,nullptr,&fence));
    // warmup
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.commandBufferCount=1;si.pCommandBuffers=&c;
    CK(vkQueueSubmit(a.queue,1,&si,fence));CK(vkWaitForFences(a.dev,1,&fence,VK_TRUE,UINT64_MAX));CK(vkResetFences(a.dev,1,&fence));
    double best=1e100,total=0;int rounds=3;
    for(int r=0;r<rounds;r++){
        auto t0=std::chrono::steady_clock::now();
        CK(vkQueueSubmit(a.queue,1,&si,fence));CK(vkWaitForFences(a.dev,1,&fence,VK_TRUE,UINT64_MAX));
        auto t1=std::chrono::steady_clock::now();CK(vkResetFences(a.dev,1,&fence));
        double sec=std::chrono::duration<double>(t1-t0).count();best=std::min(best,sec);total+=sec;
    }
    std::vector<float> yh((size_t)reps*nout*batch);
    Buf outst=makebuf(a,yh.size()*sizeof(float),VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkCommandBuffer cback=begin_cmd(a);
    VkBufferCopy outcp{};outcp.size=yh.size()*sizeof(float);vkCmdCopyBuffer(cback,dy.b,outst.b,1,&outcp);
    submit_wait(a,cback);
    readhost(a,outst,yh.data(),yh.size()*sizeof(float));
    freebuf(a,outst);
    // CPU dequant reference row zero batch zero
    double ref=0;
    {
        unsigned char*rowp=wrefpack.data();unsigned char*nibs=rowp,*scales=rowp+(size_t)groups*PACK_BYTES;
        for(int g=0;g<groups;g++){
            uint16_t hs;memcpy(&hs,scales+g*2,2);float sc=f16_to_f32(hs);
            for(int i=0;i<GROUP/2;i++){unsigned char bytev=nibs[g*PACK_BYTES+i];int idx=g*GROUP+2*i;ref+=((int)(bytev&15)-8)*sc*xh[idx]+((int)(bytev>>4)-8)*sc*xh[idx+1];}
        }
    }
    double maxabs=std::fabs(ref-yh[0]),maxrel=maxabs/(std::fabs(ref)+1e-6);
    auto rowref=[&](int rr,int bb){
        double out=0;unsigned char*rowp=wrefpack.data()+(size_t)rr*rb;unsigned char*nibs=rowp,*scales=rowp+(size_t)groups*PACK_BYTES;
        for(int g=0;g<groups;g++){uint16_t hs;memcpy(&hs,scales+g*2,2);float sc=f16_to_f32(hs);for(int i=0;i<GROUP/2;i++){unsigned char bytev=nibs[g*PACK_BYTES+i];int idx=g*GROUP+2*i;out+=((int)(bytev&15)-8)*sc*xh[(size_t)bb*nin+idx]+((int)(bytev>>4)-8)*sc*xh[(size_t)bb*nin+idx+1];}}
        return out;
    };
    double spot_max_rel=maxrel,spot_max_abs=maxabs;int spot_count=0;
    for(int rr: {0,nout/2,nout-1}) for(int bb: {0,batch-1}) {
        double rrref=rowref(rr,bb);double got=yh[((size_t)rr)*batch+bb];double ae=std::fabs(rrref-got);double rel=ae/(std::fabs(rrref)+1e-6);spot_max_rel=std::max(spot_max_rel,rel);spot_max_abs=std::max(spot_max_abs,ae);spot_count++;
    }
    double sec=best;double bytes=(double)qtotal*iters;double flops=2.0*nin*nout*(double)batch*reps*iters;
    printf("{\"kernel\":\"%s\",\"device\":\"%s\",\"input\":%d,\"output\":%d,\"batch\":%d,\"reps\":%d,\"iters\":%d,\"rounds\":%d,\"seconds_best\":%.9f,\"seconds_mean\":%.9f,\"us_per_matrix\":%.3f,\"effective_packed_gbps\":%.3f,\"gflops\":%.3f,\"row0_abs_err\":%.6g,\"row0_rel_err\":%.6g,\"spot_rows\":%d,\"spot_max_rel_err\":%.6g,\"spot_max_abs_err\":%.6g,\"weight_bytes_per_matrix\":%zu,\"total_scan_bytes\":%.0f}\n",
        h2mode?"q45_group32_vulkan_h2":(splitfast32?"q45_group32_vulkan_splitfast32_fp32":(lutvec?"q45_group32_vulkan_lutvec_fp32":(vecfast?"q45_group32_vulkan_vecfast_fp32":(tilefast?"q45_group32_vulkan_tilefast_fp32":(rowfast?"q45_group32_vulkan_rowfast_fp32":(splitrows?"q45_group32_vulkan_split_fp32":"q45_group32_vulkan_fp32")))))),props.deviceName,nin,nout,batch,reps,iters,rounds,sec,total/rounds,sec*1e6/(reps*iters),bytes/sec/1e9,flops/sec/1e9,maxabs,maxrel,spot_count,spot_max_rel,spot_max_abs,qmat,bytes);
    vkDestroyFence(a.dev,fence,nullptr);freebuf(a,dw);freebuf(a,dx);freebuf(a,dy);freebuf(a,dl);
    vkDestroyShaderModule(a.dev,sm,nullptr);vkDestroyPipeline(a.dev,a.pipe,nullptr);vkDestroyPipelineLayout(a.dev,a.pl,nullptr);vkDestroyDescriptorPool(a.dev,a.dp,nullptr);vkDestroyDescriptorSetLayout(a.dev,a.dsl,nullptr);vkDestroyCommandPool(a.dev,a.pool,nullptr);vkDestroyDevice(a.dev,nullptr);vkDestroyInstance(a.inst,nullptr);
    return std::isfinite(maxabs)?0:1;
}
