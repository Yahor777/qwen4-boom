// Minimal Vulkan streaming-memory microbenchmark. No model download required.
// Build with CMake; run on the target machine. Requires a Vulkan driver and glslangValidator at build time.

#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#define VK_CHECK(expr) do { VkResult r_ = (expr); if (r_ != VK_SUCCESS) { std::cerr << #expr << " failed: " << r_ << " at line " << __LINE__ << "\n"; return 1; } } while (0)

static std::vector<char> read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const std::streamsize n = f.tellg();
    std::vector<char> data((size_t) n);
    f.seekg(0);
    f.read(data.data(), n);
    return data;
}

static uint32_t memory_type(VkPhysicalDevice phys, uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid = 0) {
    VkPhysicalDeviceMemoryProperties props{};
    vkGetPhysicalDeviceMemoryProperties(phys, &props);
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        const bool ok = (bits & (1u << i)) && (props.memoryTypes[i].propertyFlags & want) == want && (props.memoryTypes[i].propertyFlags & avoid) == 0;
        if (ok) return i;
    }
    throw std::runtime_error("no suitable memory type");
}

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
};

static int run(int argc, char ** argv) {
    size_t mib = argc > 1 ? (size_t) std::stoull(argv[1]) : 256;
    int repeats = argc > 2 ? std::stoi(argv[2]) : 10;
    std::string spv_path = argc > 3 ? argv[3] : "stream_read.spv";
    if (mib < 16) mib = 16;
    const size_t iterations = 16;
    const size_t bytes_per_invocation = iterations * 16;
    size_t bytes = mib * 1024ull * 1024ull;
    bytes -= bytes % bytes_per_invocation;
    const uint32_t invocation_count = (uint32_t) (bytes / bytes_per_invocation);

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "qwen4boom-vulkan-stream";
    app.apiVersion = VK_API_VERSION_1_0;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));

    uint32_t ndev = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &ndev, nullptr));
    if (ndev == 0) {
        std::cerr << "NO_VULKAN_DEVICE\n";
        return 2;
    }
    std::vector<VkPhysicalDevice> devices(ndev);
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &ndev, devices.data()));
    std::cout << "devices:\n";
    for (uint32_t i = 0; i < ndev; ++i) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(devices[i], &p);
        std::cout << "  [" << i << "] " << p.deviceName << " vendor=0x" << std::hex << p.vendorID << " device=0x" << p.deviceID << std::dec << " type=" << p.deviceType << "\n";
    }
    uint32_t chosen = 0;
    for (uint32_t i = 0; i < ndev; ++i) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(devices[i], &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { chosen = i; break; }
    }
    VkPhysicalDevice phys = devices[chosen];
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(phys, &props);
    std::cout << "selected_device=" << props.deviceName << "\n";

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qprops(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qprops.data());
    uint32_t qfamily = UINT32_MAX;
    for (uint32_t i = 0; i < nq; ++i) {
        if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfamily = i; break; }
    }
    if (qfamily == UINT32_MAX) throw std::runtime_error("no compute queue");

    float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfamily;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice device = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &device));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, qfamily, 0, &queue);

    auto make_buffer = [&](VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid, Buffer & out) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = size;
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device, &bci, nullptr, &out.buffer) != VK_SUCCESS) throw std::runtime_error("vkCreateBuffer failed");
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, out.buffer, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = memory_type(phys, req.memoryTypeBits, want, avoid);
        if (vkAllocateMemory(device, &mai, nullptr, &out.memory) != VK_SUCCESS) throw std::runtime_error("vkAllocateMemory failed");
        if (vkBindBufferMemory(device, out.buffer, out.memory, 0) != VK_SUCCESS) throw std::runtime_error("vkBindBufferMemory failed");
        out.size = size;
    };

    Buffer staging{}, input{}, output{};
    make_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, staging);
    make_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, input);
    const VkDeviceSize out_bytes = invocation_count * sizeof(uint32_t);
    make_buffer(out_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, output);

    void * mapped = nullptr;
    VK_CHECK(vkMapMemory(device, staging.memory, 0, bytes, 0, &mapped));
    uint32_t * words = static_cast<uint32_t *>(mapped);
    for (size_t i = 0; i < bytes / 4; ++i) words[i] = (uint32_t) (i * 1664525u + 1013904223u);
    vkUnmapMemory(device, staging.memory);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = qfamily;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cmdpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(device, &cpci, nullptr, &cmdpool));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cmdpool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(device, &cbai, &cmd));

    VK_CHECK(vkResetCommandBuffer(cmd, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    VkBufferCopy copy{0, 0, bytes};
    vkCmdCopyBuffer(cmd, staging.buffer, input.buffer, 1, &copy);
    VkBufferMemoryBarrier input_barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    input_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    input_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    input_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    input_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    input_barrier.buffer = input.buffer;
    input_barrier.offset = 0;
    input_barrier.size = bytes;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &input_barrier, 0, nullptr);
    VK_CHECK(vkEndCommandBuffer(cmd));
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    VK_CHECK(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(queue));

    std::vector<char> spv = read_file(spv_path);
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv.size();
    smci.pCode = reinterpret_cast<const uint32_t *>(spv.data());
    VkShaderModule shader = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(device, &smci, nullptr, &shader));

    VkDescriptorSetLayoutBinding bindings[2]{};
    for (int i = 0; i < 2; ++i) {
        bindings[i].binding = (uint32_t) i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 2;
    dslci.pBindings = bindings;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(device, &dslci, nullptr, &dsl));

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(device, &plci, nullptr, &layout));

    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = shader;
    cpi.stage.pName = "main";
    cpi.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipeline));

    VkDescriptorPoolSize poolsize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &poolsize;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(device, &dpci, nullptr, &dpool));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(device, &dsai, &dset));
    VkDescriptorBufferInfo dbin{input.buffer, 0, bytes};
    VkDescriptorBufferInfo dbout{output.buffer, 0, out_bytes};
    VkWriteDescriptorSet writes[2]{};
    for (int i = 0; i < 2; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = dset;
        writes[i].dstBinding = (uint32_t) i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    writes[0].pBufferInfo = &dbin;
    writes[1].pBufferInfo = &dbout;
    vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);

    uint32_t push[2] = {invocation_count, (uint32_t) iterations};
    double best_s = 1e100;
    double total_s = 0.0;
    for (int rep = 0; rep < repeats; ++rep) {
        VK_CHECK(vkResetCommandBuffer(cmd, 0));
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &dset, 0, nullptr);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, push);
        vkCmdDispatch(cmd, (invocation_count + 63) / 64, 1, 1);
        VK_CHECK(vkEndCommandBuffer(cmd));
        const auto t0 = std::chrono::steady_clock::now();
        VK_CHECK(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
        const auto t1 = std::chrono::steady_clock::now();
        const double dt = std::chrono::duration<double>(t1 - t0).count();
        best_s = std::min(best_s, dt);
        total_s += dt;
        std::cout << "rep=" << rep << " seconds=" << dt << " read_GBps=" << (double) bytes / dt / 1e9 << "\n";
    }
    std::cout << "RESULT device=\"" << props.deviceName << "\" bytes=" << bytes << " best_read_GBps=" << (double) bytes / best_s / 1e9 << " mean_read_GBps=" << (double) bytes / (total_s / repeats) / 1e9 << "\n";

    vkDeviceWaitIdle(device);
    vkDestroyShaderModule(device, shader, nullptr);
    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyPipelineLayout(device, layout, nullptr);
    vkDestroyDescriptorPool(device, dpool, nullptr);
    vkDestroyDescriptorSetLayout(device, dsl, nullptr);
    vkDestroyCommandPool(device, cmdpool, nullptr);
    for (Buffer * b : {&staging, &input, &output}) {
        vkDestroyBuffer(device, b->buffer, nullptr);
        vkFreeMemory(device, b->memory, nullptr);
    }
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    return 0;
}

int main(int argc, char ** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception & e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
