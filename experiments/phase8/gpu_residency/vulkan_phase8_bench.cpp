// Minimal Vulkan Phase 8 microbenchmark. No model download required.
// Target-hardware result is valid only when run on the measured GPU.

#include <vulkan/vulkan.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#define VK_CHECK(x) do { VkResult r=(x); if(r!=VK_SUCCESS) throw std::runtime_error(std::string(#x)+" failed"); } while(0)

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

int main(int argc,char**argv){
  try{
    if(argc<5){std::cerr<<"usage: int4 shader rows cols batch iterations | qsa shader nkv ntok iterations\n";return 64;}
    std::string mode=argv[1],spvpath=argv[2];
    uint32_t rows=0,cols=0,batch=1,nkv=0,ntok=1,iters=10;
    uint32_t width_label=0;
    if(mode=="int4"){
      if(argc<7)return 64; rows=(uint32_t)std::stoul(argv[3]); cols=(uint32_t)std::stoul(argv[4]); batch=(uint32_t)std::stoul(argv[5]); iters=(uint32_t)std::stoul(argv[6]); width_label=argc>7?(uint32_t)std::stoul(argv[7]):rows;
    } else if(mode=="qsa"){
      if(argc<6)return 64; nkv=(uint32_t)std::stoul(argv[3]); ntok=(uint32_t)std::stoul(argv[4]); iters=(uint32_t)std::stoul(argv[5]);
    } else return 64;

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.pApplicationName="phase8-microbench"; app.apiVersion=VK_API_VERSION_1_1;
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
    const bool needs_f16=(mode=="qsa");
    VkPhysicalDeviceShaderFloat16Int8Features f16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES}; f16.shaderFloat16=VK_TRUE;
    VkPhysicalDevice16BitStorageFeatures s16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES}; s16.storageBuffer16BitAccess=VK_TRUE; s16.pNext=&f16;
    std::vector<const char*> enabled_exts;
    if(needs_f16){
      VkPhysicalDeviceShaderFloat16Int8Features have_f16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
      VkPhysicalDevice16BitStorageFeatures have_s16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES}; have_s16.pNext=&have_f16;
      VkPhysicalDeviceFeatures2 have2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; have2.pNext=&have_s16;
      vkGetPhysicalDeviceFeatures2(phys,&have2);
      if(!have_f16.shaderFloat16 || !have_s16.storageBuffer16BitAccess) throw std::runtime_error("required fp16/16-bit-storage feature unsupported");
      uint32_t next=0;VK_CHECK(vkEnumerateDeviceExtensionProperties(phys,nullptr,&next,nullptr));
      std::vector<VkExtensionProperties> eps(next);VK_CHECK(vkEnumerateDeviceExtensionProperties(phys,nullptr,&next,eps.data()));
      auto has_ext=[&](const char* name){for(const auto& e:eps)if(std::strcmp(e.extensionName,name)==0)return true;return false;};
      if(props.apiVersion<VK_API_VERSION_1_2){
        if(!has_ext(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME)) throw std::runtime_error("VK_KHR_shader_float16_int8 unsupported");
        enabled_exts.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
      }
      if(props.apiVersion<VK_API_VERSION_1_1){
        if(!has_ext(VK_KHR_16BIT_STORAGE_EXTENSION_NAME)) throw std::runtime_error("VK_KHR_16bit_storage unsupported");
        enabled_exts.push_back(VK_KHR_16BIT_STORAGE_EXTENSION_NAME);
      }
    }
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.queueCreateInfoCount=1;dci.pQueueCreateInfos=&qci;
    if(needs_f16){dci.enabledExtensionCount=(uint32_t)enabled_exts.size();dci.ppEnabledExtensionNames=enabled_exts.data();dci.pNext=&s16;}
    VkDevice dev; VK_CHECK(vkCreateDevice(phys,&dci,nullptr,&dev));
    VkQueue queue; vkGetDeviceQueue(dev,qfam,0,&queue);

    uint32_t blocks=(cols+31)/32;
    uint64_t sizes[4]{};
    if(mode=="int4"){
      sizes[0]=(uint64_t)rows*blocks*16; sizes[1]=(uint64_t)rows*blocks*4; sizes[2]=(uint64_t)cols*batch*4; sizes[3]=(uint64_t)rows*batch*4;
    } else {
      rows=nkv; cols=ntok; blocks=0;
      sizes[0]=(uint64_t)ntok*64*128*4; sizes[1]=(uint64_t)nkv*128*2; sizes[2]=(uint64_t)ntok*64*4; sizes[3]=(uint64_t)nkv*ntok*4;
    }
    auto create=[&](VkDeviceSize sz,VkBufferUsageFlags use,VkMemoryPropertyFlags mp){Buf out;VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};bci.size=sz;bci.usage=use;VK_CHECK(vkCreateBuffer(dev,&bci,nullptr,&out.b));VkMemoryRequirements req{};vkGetBufferMemoryRequirements(dev,out.b,&req);VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};ai.allocationSize=req.size;ai.memoryTypeIndex=memtype(phys,req.memoryTypeBits,mp);VK_CHECK(vkAllocateMemory(dev,&ai,nullptr,&out.m));VK_CHECK(vkBindBufferMemory(dev,out.b,out.m,0));out.size=sz;return out;};
    Buf bufs[4],stage[4];
    for(int i=0;i<4;i++){
      bufs[i]=create(sizes[i],VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      stage[i]=create(sizes[i],VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
      void* mp=nullptr; VK_CHECK(vkMapMemory(dev,stage[i].m,0,sizes[i],0,&mp));
      uint32_t* w=(uint32_t*)mp; for(uint64_t j=0;j<sizes[i]/4;j++) w[j]=(uint32_t)(j*1664525u+1013904223u+i*17u);
      if(mode=="int4" && i==1) for(uint64_t j=0;j<sizes[i]/4;j++) w[j]=0x3c00;
      if(mode=="qsa" && i==1){uint16_t* h=(uint16_t*)mp;for(uint64_t j=0;j<sizes[i]/2;j++)h[j]=0x3c00;}
      if((mode=="qsa" && (i==0 || i==2)) || (mode=="int4" && i==2)){float* f=(float*)mp;for(uint64_t j=0;j<sizes[i]/4;j++)f[j]=float(int(j%251)-125)*0.001f;}
      vkUnmapMemory(dev,stage[i].m);
    }

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};cpci.queueFamilyIndex=qfam;cpci.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool pool;VK_CHECK(vkCreateCommandPool(dev,&cpci,nullptr,&pool));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};cbai.commandPool=pool;cbai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;cbai.commandBufferCount=1;
    VkCommandBuffer cmd;VK_CHECK(vkAllocateCommandBuffers(dev,&cbai,&cmd));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};VK_CHECK(vkBeginCommandBuffer(cmd,&bi));
    for(int i=0;i<4;i++){VkBufferCopy c{0,0,sizes[i]};vkCmdCopyBuffer(cmd,stage[i].b,bufs[i].b,1,&c);}
    VK_CHECK(vkEndCommandBuffer(cmd));
    VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};sub.commandBufferCount=1;sub.pCommandBuffers=&cmd;VK_CHECK(vkQueueSubmit(queue,1,&sub,VK_NULL_HANDLE));VK_CHECK(vkQueueWaitIdle(queue));

    std::vector<char> spv=read_file(spvpath);
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};smci.codeSize=spv.size();smci.pCode=(uint32_t*)spv.data();
    VkShaderModule shader;VK_CHECK(vkCreateShaderModule(dev,&smci,nullptr,&shader));
    VkDescriptorSetLayoutBinding bind[4]{};for(int i=0;i<4;i++){bind[i].binding=i;bind[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;bind[i].descriptorCount=1;bind[i].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;}
    VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};dlci.bindingCount=4;dlci.pBindings=bind;VkDescriptorSetLayout dsl;VK_CHECK(vkCreateDescriptorSetLayout(dev,&dlci,nullptr,&dsl));
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT,0,16};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};plci.setLayoutCount=1;plci.pSetLayouts=&dsl;plci.pushConstantRangeCount=1;plci.pPushConstantRanges=&pcr;VkPipelineLayout playout;VK_CHECK(vkCreatePipelineLayout(dev,&plci,nullptr,&playout));
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};cpi.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;cpi.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;cpi.stage.module=shader;cpi.stage.pName="main";cpi.layout=playout;VkPipeline pipe;VK_CHECK(vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&cpi,nullptr,&pipe));
    VkDescriptorPoolSize psz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,4};VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};dpci.maxSets=1;dpci.poolSizeCount=1;dpci.pPoolSizes=&psz;VkDescriptorPool dp;VK_CHECK(vkCreateDescriptorPool(dev,&dpci,nullptr,&dp));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};dsai.descriptorPool=dp;dsai.descriptorSetCount=1;dsai.pSetLayouts=&dsl;VkDescriptorSet ds;VK_CHECK(vkAllocateDescriptorSets(dev,&dsai,&ds));
    VkWriteDescriptorSet wr[4]{};VkDescriptorBufferInfo dbi[4];for(int i=0;i<4;i++){dbi[i]={bufs[i].b,0,sizes[i]};wr[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;wr[i].dstSet=ds;wr[i].dstBinding=i;wr[i].descriptorCount=1;wr[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;wr[i].pBufferInfo=&dbi[i];}
    vkUpdateDescriptorSets(dev,4,wr,0,nullptr);

    uint32_t push[4]={};
    uint32_t groups_x=1,groups_y=1;
    if(mode=="int4"){push[0]=rows;push[1]=cols;push[2]=batch;push[3]=blocks;groups_x=(rows+127)/128;}
    else{push[0]=nkv;push[1]=ntok;push[2]=64;push[3]=128;groups_x=(nkv+63)/64;groups_y=(ntok+7)/8;}
    std::vector<double> times;
    for(uint32_t r=0;r<iters;r++){
      VK_CHECK(vkResetCommandBuffer(cmd,0));VK_CHECK(vkBeginCommandBuffer(cmd,&bi));
      vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,playout,0,1,&ds,0,nullptr);vkCmdPushConstants(cmd,playout,VK_SHADER_STAGE_COMPUTE_BIT,0,16,push);vkCmdDispatch(cmd,groups_x,groups_y,1);
      VK_CHECK(vkEndCommandBuffer(cmd));
      auto t0=std::chrono::steady_clock::now();VK_CHECK(vkQueueSubmit(queue,1,&sub,VK_NULL_HANDLE));VK_CHECK(vkQueueWaitIdle(queue));auto t1=std::chrono::steady_clock::now();
      times.push_back(std::chrono::duration<double,std::nano>(t1-t0).count());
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
    float* outf=(float*)outmap;bool any_nonzero=false;for(uint64_t i=0;i<sizes[3]/4;i++){if(!std::isfinite(outf[i]))throw std::runtime_error("non-finite shader output");any_nonzero=any_nonzero||outf[i]!=0.0f;}
    vkUnmapMemory(dev,stage[3].m);
    if(!any_nonzero)throw std::runtime_error("all-zero shader output");

    std::sort(times.begin(),times.end());
    double med=times[times.size()/2],p95=times[std::min(times.size()-1,(size_t)(times.size()*0.95))];
    uint64_t logical=(mode=="int4"?sizes[0]+sizes[1]:sizes[1]);
    uint32_t a=mode=="int4"?width_label:nkv,b=mode=="int4"?cols:ntok,c=mode=="int4"?batch:0;
    std::cout<<mode<<","<<a<<","<<rows<<","<<b<<","<<c<<","<<iters<<","<<(uint64_t)med<<","<<(uint64_t)p95<<","<<logical<<","<<props.deviceName<<"\n";
    return 0;
  }catch(const std::exception&e){std::cerr<<"VULKAN_BENCH_BLOCKED: "<<e.what()<<"\n";return 3;}
}
