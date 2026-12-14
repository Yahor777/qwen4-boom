// Minimal Vulkan Phase 9 microbenchmark. No model download required.
// Target-hardware result is valid only when run on the measured GPU.

#include <vulkan/vulkan.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <random>
#include <numeric>

#define VK_CHECK(x) do { VkResult r=(x); if(r!=VK_SUCCESS) throw std::runtime_error(std::string(#x)+" failed with VkResult "+std::to_string((int)r)); } while(0)

static std::vector<char> read_file(const std::string& p) {
    std::ifstream f(p,std::ios::binary|std::ios::ate);
    if(!f) throw std::runtime_error("cannot open "+p);
    std::vector<char> out((size_t)f.tellg()); f.seekg(0); f.read(out.data(),(std::streamsize)out.size()); return out;
}
static uint32_t memtype(VkPhysicalDevice phys,uint32_t bits,VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties p{}; vkGetPhysicalDeviceMemoryProperties(phys,&p);
    for(uint32_t i=0;i<p.memoryTypeCount;i++) if((bits&(1u<<i)) && (p.memoryTypes[i].propertyFlags&want)==want) return i;
    throw std::runtime_error("no memory type");
}
struct Buf{VkBuffer b=VK_NULL_HANDLE;VkDeviceMemory m=VK_NULL_HANDLE;VkDeviceSize size=0;};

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
static double median(std::vector<double> v) {
    if(v.empty()) return std::numeric_limits<double>::quiet_NaN();
    std::sort(v.begin(),v.end()); return v[v.size()/2];
}
static double p95(std::vector<double> v) {
    if(v.empty()) return std::numeric_limits<double>::quiet_NaN();
    std::sort(v.begin(),v.end()); return v[std::min(v.size()-1,(size_t)(v.size()*0.95))];
}
static std::string csvq(const std::string& x) {
    std::string o="\""; for(char c:x){if(c=='\"')o+="\"\"";else o+=c;} return o+"\"";
}

int main(int argc,char**argv){
  try{
    if(argc<5){std::cerr<<"usage: q4p20/q4_0 shader rows cols batch iterations [width] [expert_count] [ordered] | q4p20r/q4_0r shader rows cols batch iterations rows_per_expert [expert_count] [ordered] | qsa/qsa_fp32 shader nkv ntok iterations\n";return 64;}
    std::string mode=argv[1],spvpath=argv[2];
    uint32_t rows=0,cols=0,batch=1,nkv=0,ntok=1,iters=10,width_label=0;
    if(mode=="int4"||mode=="q4p20"||mode=="q4_0"||mode=="q4p20r"||mode=="q4_0r"){
      if(argc<7)return 64;
      rows=(uint32_t)std::stoul(argv[3]); cols=(uint32_t)std::stoul(argv[4]); batch=(uint32_t)std::stoul(argv[5]); iters=(uint32_t)std::stoul(argv[6]); width_label=argc>7?(uint32_t)std::stoul(argv[7]):rows;
    } else if(mode=="qsa"||mode=="qsa_fp32"){
      if(argc<6)return 64;
      nkv=(uint32_t)std::stoul(argv[3]); ntok=(uint32_t)std::stoul(argv[4]); iters=(uint32_t)std::stoul(argv[5]);
    } else return 64;
    const bool is_int4=(mode=="int4"||mode=="q4p20"||mode=="q4_0"||mode=="q4p20r"||mode=="q4_0r");
    const bool is_routed=(mode=="q4p20r"||mode=="q4_0r");
    const bool packed20=(mode!="q4_0"&&mode!="q4_0r");
    const bool is_qsa=!is_int4;
    const bool needs_f16=(mode=="qsa");

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.pApplicationName="phase9-microbench"; app.apiVersion=VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo=&app;
    VkInstance inst; VK_CHECK(vkCreateInstance(&ici,nullptr,&inst));
    uint32_t ndev=0; VK_CHECK(vkEnumeratePhysicalDevices(inst,&ndev,nullptr));
    if(!ndev){std::cerr<<"NO_VULKAN_DEVICE\n";return 2;}
    std::vector<VkPhysicalDevice> devs(ndev); VK_CHECK(vkEnumeratePhysicalDevices(inst,&ndev,devs.data()));
    VkPhysicalDevice phys=devs[0]; VkPhysicalDeviceProperties props{}; vkGetPhysicalDeviceProperties(phys,&props);
    for(auto d:devs){VkPhysicalDeviceProperties p{};vkGetPhysicalDeviceProperties(d,&p);if(p.deviceType==VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU){phys=d;props=p;break;}}

    uint32_t nq=0; vkGetPhysicalDeviceQueueFamilyProperties(phys,&nq,nullptr);
    std::vector<VkQueueFamilyProperties> qp(nq); vkGetPhysicalDeviceQueueFamilyProperties(phys,&nq,qp.data());
    uint32_t qfam=UINT32_MAX; for(uint32_t i=0;i<nq;i++) if(qp[i].queueFlags&VK_QUEUE_COMPUTE_BIT){qfam=i;break;}
    if(qfam==UINT32_MAX) throw std::runtime_error("no compute queue");
    float prio=1;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qci.queueFamilyIndex=qfam;qci.queueCount=1;qci.pQueuePriorities=&prio;
    VkPhysicalDeviceShaderFloat16Int8Features f16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES}; f16.shaderFloat16=VK_TRUE;
    VkPhysicalDevice16BitStorageFeatures s16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES}; s16.storageBuffer16BitAccess=VK_TRUE; s16.pNext=&f16;
    std::vector<const char*> enabled_exts;
    if(needs_f16){
      VkPhysicalDeviceShaderFloat16Int8Features have_f16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
      VkPhysicalDevice16BitStorageFeatures have_s16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES}; have_s16.pNext=&have_f16;
      VkPhysicalDeviceFeatures2 have2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; have2.pNext=&have_s16;
      vkGetPhysicalDeviceFeatures2(phys,&have2);
      if(!have_f16.shaderFloat16 || !have_s16.storageBuffer16BitAccess) throw std::runtime_error("required fp16/16-bit-storage feature unsupported; use qsa_fp32 fallback");
      uint32_t next=0;VK_CHECK(vkEnumerateDeviceExtensionProperties(phys,nullptr,&next,nullptr));
      std::vector<VkExtensionProperties> eps(next);VK_CHECK(vkEnumerateDeviceExtensionProperties(phys,nullptr,&next,eps.data()));
      auto has_ext=[&](const char* name){for(const auto& e:eps)if(std::strcmp(e.extensionName,name)==0)return true;return false;};
      if(has_ext(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME)) enabled_exts.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
      else if(props.apiVersion<VK_API_VERSION_1_2) throw std::runtime_error("VK_KHR_shader_float16_int8 unsupported");
      if(props.apiVersion<VK_API_VERSION_1_1){
        if(!has_ext(VK_KHR_16BIT_STORAGE_EXTENSION_NAME)) throw std::runtime_error("VK_KHR_16bit_storage unsupported");
        enabled_exts.push_back(VK_KHR_16BIT_STORAGE_EXTENSION_NAME);
      }
    }
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.queueCreateInfoCount=1;dci.pQueueCreateInfos=&qci;
    if(needs_f16){dci.enabledExtensionCount=(uint32_t)enabled_exts.size();dci.ppEnabledExtensionNames=enabled_exts.data();dci.pNext=&s16;}
    if(spvpath.find("wave64")!=std::string::npos){
      VkPhysicalDeviceSubgroupProperties subgroup{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
      VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
      props2.pNext=&subgroup;
      vkGetPhysicalDeviceProperties2(phys,&props2);
      if(subgroup.subgroupSize!=64) throw std::runtime_error("wave64 shader requires subgroup size 64; use int4_q4p20_tiled fallback");
    }
    VkDevice dev; VK_CHECK(vkCreateDevice(phys,&dci,nullptr,&dev));
    VkQueue queue; vkGetDeviceQueue(dev,qfam,0,&queue);

    const uint32_t rows_per_expert=is_routed?width_label:rows;
    const uint32_t unique_experts=is_routed&&rows_per_expert?std::max(1u,rows/rows_per_expert):1u;
    const uint32_t expert_count=is_routed?(argc>8?(uint32_t)std::stoul(argv[8]):256u):1u;
    const bool ordered_routing=is_routed&&argc>9&&std::stoul(argv[9])!=0;
    const uint32_t weight_rows=is_routed?rows_per_expert*expert_count:rows;
    if(is_routed&&(width_label==0||rows%width_label!=0||unique_experts>expert_count)){
      std::cerr<<"invalid routed rows/rows_per_expert/expert_count\n";return 64;
    }

    uint32_t blocks=(cols+31)/32;
    uint64_t sizes[4]{};
    if(is_int4){
      sizes[0]=packed20?(uint64_t)weight_rows*blocks*20:(((uint64_t)weight_rows*blocks*18)+3ull)&~3ull;
      sizes[1]=is_routed?(uint64_t)std::max(1u,unique_experts)*4:4;
      sizes[2]=(uint64_t)cols*batch*4; sizes[3]=(uint64_t)rows*batch*4;
    } else {
      rows=nkv; cols=ntok; blocks=0;
      sizes[0]=(uint64_t)ntok*4*128*4; sizes[1]=(uint64_t)nkv*128*2; sizes[2]=(uint64_t)ntok*4*4; sizes[3]=(uint64_t)nkv*ntok*4;
    }
    auto create=[&](VkDeviceSize sz,VkBufferUsageFlags use,VkMemoryPropertyFlags mp){Buf out;VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};bci.size=sz;bci.usage=use;VK_CHECK(vkCreateBuffer(dev,&bci,nullptr,&out.b));VkMemoryRequirements req{};vkGetBufferMemoryRequirements(dev,out.b,&req);VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};ai.allocationSize=req.size;ai.memoryTypeIndex=memtype(phys,req.memoryTypeBits,mp);VK_CHECK(vkAllocateMemory(dev,&ai,nullptr,&out.m));VK_CHECK(vkBindBufferMemory(dev,out.b,out.m,0));out.size=sz;return out;};
    Buf bufs[4],stage[4];
    std::vector<std::vector<uint8_t>> host(4);
    for(int i=0;i<4;i++) host[i].resize((size_t)sizes[i]);

    if(is_routed){
      std::vector<uint32_t> perm(expert_count);
      std::iota(perm.begin(),perm.end(),0u);
      if(!ordered_routing){
        std::mt19937 rng_route(9377u+unique_experts*131u+(packed20?17u:0u));
        std::shuffle(perm.begin(),perm.end(),rng_route);
      }
      uint32_t* ids=(uint32_t*)host[1].data();
      for(uint32_t slot=0;slot<unique_experts;slot++) ids[slot]=ordered_routing?slot:perm[slot];
    }

    if(is_int4){
      const uint32_t block_bytes=packed20?20u:18u;
      const uint32_t scale_pad=packed20?2u:0u;
      std::mt19937 rng(1234567u);
      std::uniform_real_distribution<float> scale_dist(0.015625f,0.75f);
      std::uniform_int_distribution<uint32_t> byte_dist(0,255);
      for(uint64_t rb=0;rb<(uint64_t)weight_rows*blocks;rb++){
        uint64_t base=rb*block_bytes;
        uint16_t scale_bits=fp16_from_f32(scale_dist(rng));
        host[0][base]=(uint8_t)(scale_bits&255u);
        host[0][base+1]=(uint8_t)(scale_bits>>8);
        if(packed20){host[0][base+2]=0;host[0][base+3]=0;}
        for(uint64_t j=0;j<16;j++)host[0][base+2+scale_pad+j]=(uint8_t)byte_dist(rng);
      }
      float* x=(float*)host[2].data(); for(uint64_t j=0;j<sizes[2]/4;j++)x[j]=float(int((j*73u)%251)-125)*0.001f;
    } else {
      uint16_t* k=(uint16_t*)host[1].data();
      for(uint64_t j=0;j<sizes[1]/2;j++)k[j]=fp16_from_f32(float(int(j%17)-8)*0.125f);
      float* q=(float*)host[0].data(); for(uint64_t j=0;j<sizes[0]/4;j++)q[j]=float(int(j%13)-6)*0.03125f;
      float* w=(float*)host[2].data(); for(uint64_t j=0;j<sizes[2]/4;j++)w[j]=float(int(j%7)-3)*0.125f;
    }

    for(int i=0;i<4;i++){
      bufs[i]=create(sizes[i],VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      stage[i]=create(sizes[i],VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
      void* mp=nullptr; VK_CHECK(vkMapMemory(dev,stage[i].m,0,sizes[i],0,&mp));
      std::memcpy(mp,host[i].data(),(size_t)sizes[i]);
      vkUnmapMemory(dev,stage[i].m);
    }

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};cpci.queueFamilyIndex=qfam;cpci.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool pool;VK_CHECK(vkCreateCommandPool(dev,&cpci,nullptr,&pool));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};cbai.commandPool=pool;cbai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;cbai.commandBufferCount=1;
    VkCommandBuffer cmd;VK_CHECK(vkAllocateCommandBuffers(dev,&cbai,&cmd));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};VK_CHECK(vkBeginCommandBuffer(cmd,&bi));
    for(int i=0;i<4;i++){VkBufferCopy c{0,0,sizes[i]};vkCmdCopyBuffer(cmd,stage[i].b,bufs[i].b,1,&c);}
    VkMemoryBarrier upload_ready{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    upload_ready.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
    upload_ready.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&upload_ready,0,nullptr,0,nullptr);
    VK_CHECK(vkEndCommandBuffer(cmd));
    VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};sub.commandBufferCount=1;sub.pCommandBuffers=&cmd;VK_CHECK(vkQueueSubmit(queue,1,&sub,VK_NULL_HANDLE));VK_CHECK(vkQueueWaitIdle(queue));

    std::vector<char> spv=read_file(spvpath);
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};smci.codeSize=spv.size();smci.pCode=(uint32_t*)spv.data();
    VkShaderModule shader;VK_CHECK(vkCreateShaderModule(dev,&smci,nullptr,&shader));
    VkDescriptorSetLayoutBinding bind[4]{};for(int i=0;i<4;i++){bind[i].binding=i;bind[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;bind[i].descriptorCount=1;bind[i].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;}
    VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};dlci.bindingCount=4;dlci.pBindings=bind;VkDescriptorSetLayout dsl;VK_CHECK(vkCreateDescriptorSetLayout(dev,&dlci,nullptr,&dsl));
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT,0,32};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};plci.setLayoutCount=1;plci.pSetLayouts=&dsl;plci.pushConstantRangeCount=1;plci.pPushConstantRanges=&pcr;VkPipelineLayout playout;VK_CHECK(vkCreatePipelineLayout(dev,&plci,nullptr,&playout));
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};cpi.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;cpi.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;cpi.stage.module=shader;cpi.stage.pName="main";cpi.layout=playout;VkPipeline pipe;VK_CHECK(vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&cpi,nullptr,&pipe));
    VkDescriptorPoolSize psz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,4};VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};dpci.maxSets=1;dpci.poolSizeCount=1;dpci.pPoolSizes=&psz;VkDescriptorPool dp;VK_CHECK(vkCreateDescriptorPool(dev,&dpci,nullptr,&dp));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};dsai.descriptorPool=dp;dsai.descriptorSetCount=1;dsai.pSetLayouts=&dsl;VkDescriptorSet ds;VK_CHECK(vkAllocateDescriptorSets(dev,&dsai,&ds));
    VkWriteDescriptorSet wr[4]{};VkDescriptorBufferInfo dbi[4];for(int i=0;i<4;i++){dbi[i]={bufs[i].b,0,sizes[i]};wr[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;wr[i].dstSet=ds;wr[i].dstBinding=i;wr[i].descriptorCount=1;wr[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;wr[i].pBufferInfo=&dbi[i];}
    vkUpdateDescriptorSets(dev,4,wr,0,nullptr);

    uint32_t push[8]={};
    uint32_t groups_x=1,groups_y=1;
    if(is_int4){
      push[0]=rows;push[1]=cols;push[2]=batch;push[3]=blocks;
      push[4]=rows_per_expert;push[5]=expert_count;push[6]=ordered_routing?1u:0u;push[7]=0;
      uint32_t rows_per_group=4;
      if(spvpath.find("int4_routed_matvec")!=std::string::npos || spvpath.find("int4_routed_indexed_matvec")!=std::string::npos){
        rows_per_group=128;
      } else if(spvpath.find("wave64")==std::string::npos){
        uint32_t lane_count=1;while(lane_count<blocks && lane_count<64)lane_count <<= 1;
        rows_per_group=256/lane_count;
      }
      groups_x=(rows+rows_per_group-1)/rows_per_group;
    }
    else{push[0]=nkv;push[1]=ntok;push[2]=4;push[3]=128;groups_x=(nkv+(mode=="qsa_fp32"?31:63))/(mode=="qsa_fp32"?32:64);groups_y=(ntok+7)/8;}

    VkQueryPool query=VK_NULL_HANDLE; bool ts_supported=qp[qfam].timestampValidBits>0 && props.limits.timestampPeriod>0;
    if(ts_supported){VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};qpci.queryType=VK_QUERY_TYPE_TIMESTAMP;qpci.queryCount=2;VK_CHECK(vkCreateQueryPool(dev,&qpci,nullptr,&query));}
    std::vector<double> wall,gpu;
    for(uint32_t r=0;r<iters;r++){
      VK_CHECK(vkResetCommandBuffer(cmd,0));VK_CHECK(vkBeginCommandBuffer(cmd,&bi));
      vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,playout,0,1,&ds,0,nullptr);vkCmdPushConstants(cmd,playout,VK_SHADER_STAGE_COMPUTE_BIT,0,32,push);
      if(ts_supported){vkCmdResetQueryPool(cmd,query,0,2);vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,query,0);}
      vkCmdDispatch(cmd,groups_x,groups_y,1);
      if(ts_supported) vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,query,1);
      VK_CHECK(vkEndCommandBuffer(cmd));
      auto t0=std::chrono::steady_clock::now();VK_CHECK(vkQueueSubmit(queue,1,&sub,VK_NULL_HANDLE));VK_CHECK(vkQueueWaitIdle(queue));auto t1=std::chrono::steady_clock::now();
      wall.push_back(std::chrono::duration<double,std::nano>(t1-t0).count());
      if(ts_supported){
        uint64_t ts[2]{};VK_CHECK(vkGetQueryPoolResults(dev,query,0,2,sizeof(ts),ts,sizeof(uint64_t),VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT));
        gpu.push_back((double)(ts[1]-ts[0])*(double)props.limits.timestampPeriod);
      }
    }

    VK_CHECK(vkResetCommandBuffer(cmd,0));VK_CHECK(vkBeginCommandBuffer(cmd,&bi));
    VkBufferMemoryBarrier shader_done{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    shader_done.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;shader_done.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
    shader_done.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;shader_done.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    shader_done.buffer=bufs[3].b;shader_done.offset=0;shader_done.size=sizes[3];
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,nullptr,1,&shader_done,0,nullptr);
    VkBufferCopy outcopy{0,0,sizes[3]};vkCmdCopyBuffer(cmd,bufs[3].b,stage[3].b,1,&outcopy);
    VkBufferMemoryBarrier copy_done{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    copy_done.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;copy_done.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
    copy_done.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;copy_done.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    copy_done.buffer=stage[3].b;copy_done.offset=0;copy_done.size=sizes[3];
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,0,nullptr,1,&copy_done,0,nullptr);
    VK_CHECK(vkEndCommandBuffer(cmd));VK_CHECK(vkQueueSubmit(queue,1,&sub,VK_NULL_HANDLE));VK_CHECK(vkQueueWaitIdle(queue));

    void* outmap=nullptr;VK_CHECK(vkMapMemory(dev,stage[3].m,0,sizes[3],0,&outmap));
    float* outf=(float*)outmap;
    std::vector<float> ref((size_t)(sizes[3]/4),0.0f);
    if(is_int4){
      const uint8_t* qd=host[0].data(); const float* x=(const float*)host[2].data();
      const uint32_t* route_ids=(const uint32_t*)host[1].data();
      for(uint32_t row=0;row<rows;row++)for(uint32_t lane=0;lane<batch;lane++){
        uint32_t src_row=row;
        if(is_routed){
          uint32_t expert_slot=row/rows_per_expert;
          uint32_t row_in_expert=row-expert_slot*rows_per_expert;
          src_row=route_ids[expert_slot]*rows_per_expert+row_in_expert;
        }
        double sum=0;
        for(uint32_t b=0;b<blocks;b++)for(uint32_t j=0;j<16;j++){
          uint64_t base=(uint64_t)src_row*blocks*(packed20?20u:18u)+b*(packed20?20u:18u);
          uint16_t scale_bits=(uint16_t)(qd[base]|(qd[base+1]<<8));
          float scale=f32_from_fp16(scale_bits);
          uint8_t qb=qd[base+(packed20?4u:2u)+j];
          uint32_t c0=b*32+j,c1=c0+16;
          float w0=scale*float(int(qb&15)-8),w1=scale*float(int(qb>>4)-8);
          if(c0<cols)sum+=w0*x[(uint64_t)c0*batch+lane];
          if(c1<cols)sum+=w1*x[(uint64_t)c1*batch+lane];
        }
        ref[(uint64_t)row*batch+lane]=(float)sum;
      }
    } else {
      const uint16_t* kh=(const uint16_t*)host[1].data();const float* q=(const float*)host[0].data();const float* wt=(const float*)host[2].data();
      for(uint32_t ik=0;ik<nkv;ik++)for(uint32_t t=0;t<ntok;t++){
        float score=0;
        for(uint32_t h=0;h<4;h++){
          float qk=0;
          for(uint32_t c4=0;c4<32;c4++)for(uint32_t z=0;z<4;z++){
            uint32_t ke=ik*128+c4*4+z;
            uint32_t qe=(t*4+h)*128+c4*4+z;
            float kvf=f32_from_fp16(kh[ke]);
            float qvf=(mode=="qsa")?f32_from_fp16(fp16_from_f32(q[qe])):q[qe];
            qk+=kvf*qvf;
          }
          score+=std::max(qk,0.0f)*wt[t*4+h];
        }
        ref[(uint64_t)ik*ntok+t]=score;
      }
    }
    double maxabs=0,maxrel=0;bool finite=true;
    double abs_tol=is_int4?1e-2:2e-2, rel_tol=is_int4?1e-4:2e-2;
    bool within_tolerance=true;
    for(size_t i=0;i<ref.size();i++){
      if(!std::isfinite(outf[i]))finite=false;
      double ae=std::abs((double)outf[i]-ref[i]);
      maxabs=std::max(maxabs,ae);
      maxrel=std::max(maxrel,ae/(1e-9+std::abs((double)ref[i])));
      if(ae>abs_tol+rel_tol*std::abs((double)ref[i]))within_tolerance=false;
    }
    vkUnmapMemory(dev,stage[3].m);
    std::string validation=(finite&&within_tolerance)?"PASS":"FAIL";

    std::vector<double> warmwall;
    if(wall.size()>1)warmwall.assign(wall.begin()+1,wall.end());
    else warmwall=wall;
    std::vector<double> warmgpu;
    if(gpu.size()>1)warmgpu.assign(gpu.begin()+1,gpu.end());
    else warmgpu=gpu;
    uint64_t logical=(is_int4?(uint64_t)rows*blocks*(packed20?20u:18u):sizes[1]);
    uint64_t resident=(is_int4?(uint64_t)weight_rows*blocks*(packed20?20u:18u):sizes[1]);
    VkPhysicalDeviceMemoryProperties mp{};vkGetPhysicalDeviceMemoryProperties(phys,&mp);
    std::ostringstream heaps;for(uint32_t i=0;i<mp.memoryHeapCount;i++){if(i)heaps<<";";heaps<<i<<":"<<(mp.memoryHeaps[i].size/(1024*1024))<<"MiB:0x"<<std::hex<<mp.memoryHeaps[i].flags<<std::dec;}
    uint32_t a=is_int4?width_label:nkv,b=is_int4?cols:ntok,c=is_int4?batch:0;
    std::cout<<mode<<","<<a<<","<<rows<<","<<b<<","<<c<<","<<iters
      <<","<<(uint64_t)wall[0]<<","<<(uint64_t)median(warmwall)<<","<<(uint64_t)p95(warmwall)
      <<","<<(gpu.empty()?0:(uint64_t)gpu[0])<<","<<(gpu.empty()?0:(uint64_t)median(warmgpu))<<","<<(gpu.empty()?0:(uint64_t)p95(warmgpu))
      <<","<<logical<<","<<resident<<","<<maxabs<<","<<maxrel<<","<<validation<<","<<(ts_supported?"TIMESTAMP_OK":"TIMESTAMP_UNSUPPORTED")
      <<","<<csvq(props.deviceName)<<","<<props.driverVersion<<","<<props.apiVersion<<","<<csvq(heaps.str())<<"\n";
    return validation=="PASS"?0:4;
  }catch(const std::exception&e){std::cerr<<"VULKAN_BENCH_BLOCKED: "<<e.what()<<"\n";return 3;}
}
