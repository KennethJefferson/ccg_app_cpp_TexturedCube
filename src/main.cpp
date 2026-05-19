#include <vulkan/vulkan.hpp>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

constexpr uint32_t WIDTH = 800;
constexpr uint32_t HEIGHT = 600;
constexpr int MAX_FRAMES_IN_FLIGHT = 2;

const std::vector<const char*> validationLayers = {"VK_LAYER_KHRONOS_validation"};
const std::vector<const char*> deviceExtensions = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};

#ifdef NDEBUG
constexpr bool enableValidationLayers = false;
#else
constexpr bool enableValidationLayers = true;
#endif

struct Vertex {
    glm::vec3 pos;
    glm::vec2 uv;

    static vk::VertexInputBindingDescription bindingDescription() {
        return {0, sizeof(Vertex), vk::VertexInputRate::eVertex};
    }

    static std::array<vk::VertexInputAttributeDescription, 2> attributeDescriptions() {
        return {{
            {0, 0, vk::Format::eR32G32B32Sfloat, offsetof(Vertex, pos)},
            {1, 0, vk::Format::eR32G32Sfloat, offsetof(Vertex, uv)},
        }};
    }
};

struct alignas(16) MvpUbo {
    glm::mat4 model;
    glm::mat4 view;
    glm::mat4 proj;
};

const std::array<Vertex, 8> vertices = {{
    {{-1.0f, -1.0f, -1.0f}, {0.0f, 0.0f}},
    {{ 1.0f, -1.0f, -1.0f}, {1.0f, 0.0f}},
    {{ 1.0f,  1.0f, -1.0f}, {1.0f, 1.0f}},
    {{-1.0f,  1.0f, -1.0f}, {0.0f, 1.0f}},
    {{-1.0f, -1.0f,  1.0f}, {0.0f, 0.0f}},
    {{ 1.0f, -1.0f,  1.0f}, {1.0f, 0.0f}},
    {{ 1.0f,  1.0f,  1.0f}, {1.0f, 1.0f}},
    {{-1.0f,  1.0f,  1.0f}, {0.0f, 1.0f}},
}};

const std::array<uint16_t, 36> indices = {{
    0, 1, 2, 2, 3, 0,
    4, 6, 5, 6, 4, 7,
    0, 4, 5, 5, 1, 0,
    3, 2, 6, 6, 7, 3,
    1, 5, 6, 6, 2, 1,
    0, 3, 7, 7, 4, 0,
}};

struct QueueFamilyIndices {
    std::optional<uint32_t> graphicsFamily;
    std::optional<uint32_t> presentFamily;

    bool complete() const {
        return graphicsFamily.has_value() && presentFamily.has_value();
    }
};

struct SwapChainSupport {
    vk::SurfaceCapabilitiesKHR capabilities;
    std::vector<vk::SurfaceFormatKHR> formats;
    std::vector<vk::PresentModeKHR> presentModes;
};

class App {
public:
    void run() {
        initWindow();
        initVulkan();
        loop();
        cleanup();
    }

private:
    GLFWwindow* window = nullptr;
    vk::Instance instance;
    vk::SurfaceKHR surface;
    vk::PhysicalDevice physicalDevice;
    vk::Device device;
    vk::Queue graphicsQueue;
    vk::Queue presentQueue;
    vk::SwapchainKHR swapchain;
    std::vector<vk::Image> swapchainImages;
    std::vector<vk::ImageView> swapchainImageViews;
    std::vector<vk::Framebuffer> framebuffers;
    vk::Format swapchainImageFormat{};
    vk::Extent2D swapchainExtent{};
    vk::RenderPass renderPass;
    vk::DescriptorSetLayout descriptorSetLayout;
    vk::PipelineLayout pipelineLayout;
    vk::Pipeline graphicsPipeline;
    vk::CommandPool commandPool;
    std::vector<vk::CommandBuffer> commandBuffers;

    vk::Image depthImage;
    vk::DeviceMemory depthImageMemory;
    vk::ImageView depthImageView;
    vk::Format depthFormat{};

    vk::Buffer vertexBuffer;
    vk::DeviceMemory vertexBufferMemory;
    vk::Buffer indexBuffer;
    vk::DeviceMemory indexBufferMemory;

    std::vector<vk::Buffer> uniformBuffers;
    std::vector<vk::DeviceMemory> uniformBuffersMemory;
    vk::DescriptorPool descriptorPool;
    std::vector<vk::DescriptorSet> descriptorSets;

    vk::Image textureImage;
    vk::DeviceMemory textureImageMemory;
    vk::ImageView textureImageView;
    vk::Sampler textureSampler;
    uint32_t mipLevels = 1;

    std::vector<vk::Semaphore> imageAvailableSemaphores;
    std::vector<vk::Semaphore> renderFinishedSemaphores;
    std::vector<vk::Fence> inFlightFences;
    uint32_t currentFrame = 0;

    bool framebufferResized = false;
    bool dragging = false;
    double lastMouseX = 0.0;
    double lastMouseY = 0.0;
    float yaw = 0.0f;
    float pitch = 0.0f;

    static void framebufferResizeCallback(GLFWwindow* window, int, int) {
        auto* app = static_cast<App*>(glfwGetWindowUserPointer(window));
        app->framebufferResized = true;
    }

    static void mouseButtonCallback(GLFWwindow* window, int button, int action, int) {
        auto* app = static_cast<App*>(glfwGetWindowUserPointer(window));
        if (button != GLFW_MOUSE_BUTTON_LEFT) {
            return;
        }

        if (action == GLFW_PRESS) {
            app->dragging = true;
            glfwGetCursorPos(window, &app->lastMouseX, &app->lastMouseY);
        } else if (action == GLFW_RELEASE) {
            app->dragging = false;
        }
    }

    static void cursorCallback(GLFWwindow* window, double x, double y) {
        auto* app = static_cast<App*>(glfwGetWindowUserPointer(window));
        if (!app->dragging) {
            return;
        }

        const double dx = x - app->lastMouseX;
        const double dy = y - app->lastMouseY;
        app->lastMouseX = x;
        app->lastMouseY = y;

        app->yaw += static_cast<float>(dx) * 0.01f;
        app->pitch += static_cast<float>(dy) * 0.01f;
        app->pitch = glm::clamp(app->pitch, -1.5f, 1.5f);
    }

    void initWindow() {
        if (!glfwInit()) {
            throw std::runtime_error("GLFW initialization failed");
        }

        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);

        window = glfwCreateWindow(WIDTH, HEIGHT, "Vulkan Textured Cube", nullptr, nullptr);
        if (!window) {
            throw std::runtime_error("GLFW window creation failed");
        }

        glfwSetWindowUserPointer(window, this);
        glfwSetFramebufferSizeCallback(window, framebufferResizeCallback);
        glfwSetMouseButtonCallback(window, mouseButtonCallback);
        glfwSetCursorPosCallback(window, cursorCallback);
    }

    void initVulkan() {
        createInstance();
        createSurface();
        pickPhysicalDevice();
        createLogicalDevice();
        createSwapchain();
        createImageViews();
        createRenderPass();
        createDescriptorSetLayout();
        createGraphicsPipeline();
        createCommandPool();
        createDepthResources();
        createFramebuffers();
        createTextureImage();
        createTextureImageView();
        createTextureSampler();
        createVertexBuffer();
        createIndexBuffer();
        createUniformBuffers();
        createDescriptorPool();
        createDescriptorSets();
        createCommandBuffers();
        createSyncObjects();
    }

    void loop() {
        while (!glfwWindowShouldClose(window)) {
            glfwPollEvents();
            drawFrame();
        }

        device.waitIdle();
    }

    void createInstance() {
        if (enableValidationLayers && !checkValidationLayerSupport()) {
            throw std::runtime_error("validation layers requested but unavailable");
        }

        vk::ApplicationInfo appInfo("Vulkan Textured Cube", 1, "No Engine", 1, VK_API_VERSION_1_2);

        uint32_t glfwExtensionCount = 0;
        const char** glfwExtensions = glfwGetRequiredInstanceExtensions(&glfwExtensionCount);
        if (!glfwExtensions) {
            throw std::runtime_error("GLFW failed to report required Vulkan extensions");
        }

        std::vector<const char*> extensions(glfwExtensions, glfwExtensions + glfwExtensionCount);
        vk::InstanceCreateInfo createInfo({}, &appInfo, {}, extensions);

        if (enableValidationLayers) {
            createInfo.setPEnabledLayerNames(validationLayers);
        }

        instance = vk::createInstance(createInfo);
    }

    bool checkValidationLayerSupport() const {
        const auto layers = vk::enumerateInstanceLayerProperties();
        for (const char* layerName : validationLayers) {
            const bool found = std::any_of(layers.begin(), layers.end(), [&](const auto& layer) {
                return std::strcmp(layer.layerName, layerName) == 0;
            });
            if (!found) {
                return false;
            }
        }
        return true;
    }

    void createSurface() {
        VkSurfaceKHR rawSurface = VK_NULL_HANDLE;
        if (glfwCreateWindowSurface(instance, window, nullptr, &rawSurface) != VK_SUCCESS) {
            throw std::runtime_error("window surface creation failed");
        }
        surface = rawSurface;
    }

    void pickPhysicalDevice() {
        const auto devices = instance.enumeratePhysicalDevices();
        for (const auto& candidate : devices) {
            if (isDeviceSuitable(candidate)) {
                physicalDevice = candidate;
                return;
            }
        }
        throw std::runtime_error("no suitable physical device found");
    }

    bool isDeviceSuitable(vk::PhysicalDevice candidate) const {
        QueueFamilyIndices indices = findQueueFamilies(candidate);
        const bool extensionsSupported = checkDeviceExtensionSupport(candidate);
        bool swapchainAdequate = false;

        if (extensionsSupported) {
            const SwapChainSupport support = querySwapchainSupport(candidate);
            swapchainAdequate = !support.formats.empty() && !support.presentModes.empty();
        }

        const auto features = candidate.getFeatures();
        return indices.complete() && extensionsSupported && swapchainAdequate && features.samplerAnisotropy;
    }

    bool checkDeviceExtensionSupport(vk::PhysicalDevice candidate) const {
        std::set<std::string> required(deviceExtensions.begin(), deviceExtensions.end());
        for (const auto& extension : candidate.enumerateDeviceExtensionProperties()) {
            required.erase(extension.extensionName);
        }
        return required.empty();
    }

    QueueFamilyIndices findQueueFamilies(vk::PhysicalDevice candidate) const {
        QueueFamilyIndices indices;
        const auto families = candidate.getQueueFamilyProperties();

        for (uint32_t i = 0; i < families.size(); ++i) {
            if (families[i].queueFlags & vk::QueueFlagBits::eGraphics) {
                indices.graphicsFamily = i;
            }
            if (candidate.getSurfaceSupportKHR(i, surface)) {
                indices.presentFamily = i;
            }
            if (indices.complete()) {
                break;
            }
        }

        return indices;
    }

    SwapChainSupport querySwapchainSupport(vk::PhysicalDevice candidate) const {
        return {
            candidate.getSurfaceCapabilitiesKHR(surface),
            candidate.getSurfaceFormatsKHR(surface),
            candidate.getSurfacePresentModesKHR(surface),
        };
    }

    void createLogicalDevice() {
        const QueueFamilyIndices indices = findQueueFamilies(physicalDevice);
        std::set<uint32_t> uniqueFamilies = {*indices.graphicsFamily, *indices.presentFamily};

        float queuePriority = 1.0f;
        std::vector<vk::DeviceQueueCreateInfo> queueInfos;
        for (uint32_t queueFamily : uniqueFamilies) {
            queueInfos.emplace_back(vk::DeviceQueueCreateFlags{}, queueFamily, 1, &queuePriority);
        }

        vk::PhysicalDeviceFeatures features{};
        features.samplerAnisotropy = VK_TRUE;

        vk::DeviceCreateInfo createInfo({}, queueInfos, {}, deviceExtensions, &features);
        if (enableValidationLayers) {
            createInfo.setPEnabledLayerNames(validationLayers);
        }

        device = physicalDevice.createDevice(createInfo);
        graphicsQueue = device.getQueue(*indices.graphicsFamily, 0);
        presentQueue = device.getQueue(*indices.presentFamily, 0);
    }

    void createSwapchain() {
        const SwapChainSupport support = querySwapchainSupport(physicalDevice);
        if (support.formats.empty() || support.presentModes.empty()) {
            throw std::runtime_error("missing swapchain support");
        }

        const vk::SurfaceFormatKHR surfaceFormat = chooseSwapSurfaceFormat(support.formats);
        const vk::PresentModeKHR presentMode = choosePresentMode(support.presentModes);
        const vk::Extent2D extent = chooseSwapExtent(support.capabilities);

        uint32_t imageCount = support.capabilities.minImageCount + 1;
        if (support.capabilities.maxImageCount > 0) {
            imageCount = std::min(imageCount, support.capabilities.maxImageCount);
        }

        const QueueFamilyIndices indices = findQueueFamilies(physicalDevice);
        std::array<uint32_t, 2> queueFamilyIndices = {*indices.graphicsFamily, *indices.presentFamily};

        vk::SwapchainCreateInfoKHR createInfo(
            {}, surface, imageCount, surfaceFormat.format, surfaceFormat.colorSpace, extent, 1,
            vk::ImageUsageFlagBits::eColorAttachment
        );

        if (indices.graphicsFamily != indices.presentFamily) {
            createInfo.imageSharingMode = vk::SharingMode::eConcurrent;
            createInfo.queueFamilyIndexCount = static_cast<uint32_t>(queueFamilyIndices.size());
            createInfo.pQueueFamilyIndices = queueFamilyIndices.data();
        } else {
            createInfo.imageSharingMode = vk::SharingMode::eExclusive;
        }

        createInfo.preTransform = support.capabilities.currentTransform;
        createInfo.compositeAlpha = vk::CompositeAlphaFlagBitsKHR::eOpaque;
        createInfo.presentMode = presentMode;
        createInfo.clipped = VK_TRUE;

        swapchain = device.createSwapchainKHR(createInfo);
        swapchainImages = device.getSwapchainImagesKHR(swapchain);
        swapchainImageFormat = surfaceFormat.format;
        swapchainExtent = extent;
    }

    vk::SurfaceFormatKHR chooseSwapSurfaceFormat(const std::vector<vk::SurfaceFormatKHR>& formats) const {
        for (const auto& format : formats) {
            if (format.format == vk::Format::eB8G8R8A8Srgb &&
                format.colorSpace == vk::ColorSpaceKHR::eSrgbNonlinear) {
                return format;
            }
        }
        return formats.front();
    }

    vk::PresentModeKHR choosePresentMode(const std::vector<vk::PresentModeKHR>& modes) const {
        for (const auto& mode : modes) {
            if (mode == vk::PresentModeKHR::eMailbox) {
                return mode;
            }
        }
        return vk::PresentModeKHR::eFifo;
    }

    vk::Extent2D chooseSwapExtent(const vk::SurfaceCapabilitiesKHR& capabilities) const {
        if (capabilities.currentExtent.width != std::numeric_limits<uint32_t>::max()) {
            return capabilities.currentExtent;
        }

        int width = 0;
        int height = 0;
        glfwGetFramebufferSize(window, &width, &height);

        return {
            std::clamp(static_cast<uint32_t>(width), capabilities.minImageExtent.width, capabilities.maxImageExtent.width),
            std::clamp(static_cast<uint32_t>(height), capabilities.minImageExtent.height, capabilities.maxImageExtent.height),
        };
    }

    void createImageViews() {
        swapchainImageViews.resize(swapchainImages.size());
        for (size_t i = 0; i < swapchainImages.size(); ++i) {
            swapchainImageViews[i] = createImageView(swapchainImages[i], swapchainImageFormat, vk::ImageAspectFlagBits::eColor, 1);
        }
    }

    void createRenderPass() {
        vk::AttachmentDescription colorAttachment(
            {}, swapchainImageFormat, vk::SampleCountFlagBits::e1,
            vk::AttachmentLoadOp::eClear, vk::AttachmentStoreOp::eStore,
            vk::AttachmentLoadOp::eDontCare, vk::AttachmentStoreOp::eDontCare,
            vk::ImageLayout::eUndefined, vk::ImageLayout::ePresentSrcKHR
        );

        depthFormat = findDepthFormat();
        vk::AttachmentDescription depthAttachment(
            {}, depthFormat, vk::SampleCountFlagBits::e1,
            vk::AttachmentLoadOp::eClear, vk::AttachmentStoreOp::eDontCare,
            vk::AttachmentLoadOp::eDontCare, vk::AttachmentStoreOp::eDontCare,
            vk::ImageLayout::eUndefined, vk::ImageLayout::eDepthStencilAttachmentOptimal
        );

        vk::AttachmentReference colorRef(0, vk::ImageLayout::eColorAttachmentOptimal);
        vk::AttachmentReference depthRef(1, vk::ImageLayout::eDepthStencilAttachmentOptimal);
        vk::SubpassDescription subpass({}, vk::PipelineBindPoint::eGraphics, {}, colorRef, {}, &depthRef);

        vk::SubpassDependency dependency(
            VK_SUBPASS_EXTERNAL, 0,
            vk::PipelineStageFlagBits::eColorAttachmentOutput | vk::PipelineStageFlagBits::eEarlyFragmentTests,
            vk::PipelineStageFlagBits::eColorAttachmentOutput | vk::PipelineStageFlagBits::eEarlyFragmentTests,
            {}, vk::AccessFlagBits::eColorAttachmentWrite | vk::AccessFlagBits::eDepthStencilAttachmentWrite
        );

        std::array<vk::AttachmentDescription, 2> attachments = {colorAttachment, depthAttachment};
        renderPass = device.createRenderPass({{}, attachments, subpass, dependency});
    }

    void createDescriptorSetLayout() {
        vk::DescriptorSetLayoutBinding uboBinding(
            0, vk::DescriptorType::eUniformBuffer, 1, vk::ShaderStageFlagBits::eVertex
        );
        vk::DescriptorSetLayoutBinding samplerBinding(
            1, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment
        );

        std::array<vk::DescriptorSetLayoutBinding, 2> bindings = {uboBinding, samplerBinding};
        descriptorSetLayout = device.createDescriptorSetLayout({{}, bindings});
    }

    void createGraphicsPipeline() {
        const auto vertCode = readFile("shaders/cube.vert.spv");
        const auto fragCode = readFile("shaders/cube.frag.spv");
        vk::ShaderModule vertModule = createShaderModule(vertCode);
        vk::ShaderModule fragModule = createShaderModule(fragCode);

        vk::PipelineShaderStageCreateInfo vertStage({}, vk::ShaderStageFlagBits::eVertex, vertModule, "main");
        vk::PipelineShaderStageCreateInfo fragStage({}, vk::ShaderStageFlagBits::eFragment, fragModule, "main");
        std::array<vk::PipelineShaderStageCreateInfo, 2> stages = {vertStage, fragStage};

        auto bindingDescription = Vertex::bindingDescription();
        auto attributeDescriptions = Vertex::attributeDescriptions();
        vk::PipelineVertexInputStateCreateInfo vertexInput({}, bindingDescription, attributeDescriptions);
        vk::PipelineInputAssemblyStateCreateInfo inputAssembly({}, vk::PrimitiveTopology::eTriangleList, VK_FALSE);

        std::array<vk::DynamicState, 2> dynamicStates = {vk::DynamicState::eViewport, vk::DynamicState::eScissor};
        vk::PipelineDynamicStateCreateInfo dynamicState({}, dynamicStates);
        vk::PipelineViewportStateCreateInfo viewportState({}, 1, nullptr, 1, nullptr);

        vk::PipelineRasterizationStateCreateInfo rasterizer(
            {}, VK_FALSE, VK_FALSE, vk::PolygonMode::eFill,
            vk::CullModeFlagBits::eBack, vk::FrontFace::eClockwise, VK_FALSE,
            0.0f, 0.0f, 0.0f, 1.0f
        );

        vk::PipelineMultisampleStateCreateInfo multisampling({}, vk::SampleCountFlagBits::e1);
        vk::PipelineDepthStencilStateCreateInfo depthStencil(
            {}, VK_TRUE, VK_TRUE, vk::CompareOp::eLess, VK_FALSE, VK_FALSE
        );

        vk::PipelineColorBlendAttachmentState colorBlendAttachment(
            VK_FALSE, vk::BlendFactor::eOne, vk::BlendFactor::eZero, vk::BlendOp::eAdd,
            vk::BlendFactor::eOne, vk::BlendFactor::eZero, vk::BlendOp::eAdd,
            vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
            vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA
        );
        vk::PipelineColorBlendStateCreateInfo colorBlending({}, VK_FALSE, vk::LogicOp::eCopy, colorBlendAttachment);

        pipelineLayout = device.createPipelineLayout({{}, descriptorSetLayout});

        vk::GraphicsPipelineCreateInfo pipelineInfo(
            {}, stages, &vertexInput, &inputAssembly, nullptr, &viewportState,
            &rasterizer, &multisampling, &depthStencil, &colorBlending, &dynamicState,
            pipelineLayout, renderPass, 0
        );

        graphicsPipeline = device.createGraphicsPipeline(nullptr, pipelineInfo).value;
        device.destroyShaderModule(fragModule);
        device.destroyShaderModule(vertModule);
    }

    vk::ShaderModule createShaderModule(const std::vector<char>& code) const {
        if (code.empty()) {
            throw std::runtime_error("shader file load failure");
        }
        return device.createShaderModule({{}, code.size(), reinterpret_cast<const uint32_t*>(code.data())});
    }

    static std::vector<char> readFile(const std::string& filename) {
        std::ifstream file(filename, std::ios::ate | std::ios::binary);
        if (!file.is_open()) {
            throw std::runtime_error("failed to open shader file: " + filename);
        }

        const size_t size = static_cast<size_t>(file.tellg());
        std::vector<char> buffer(size);
        file.seekg(0);
        file.read(buffer.data(), static_cast<std::streamsize>(size));
        return buffer;
    }

    void createFramebuffers() {
        framebuffers.resize(swapchainImageViews.size());
        for (size_t i = 0; i < swapchainImageViews.size(); ++i) {
            std::array<vk::ImageView, 2> attachments = {swapchainImageViews[i], depthImageView};
            framebuffers[i] = device.createFramebuffer({{}, renderPass, attachments, swapchainExtent.width, swapchainExtent.height, 1});
        }
    }

    void createCommandPool() {
        const QueueFamilyIndices indices = findQueueFamilies(physicalDevice);
        commandPool = device.createCommandPool({vk::CommandPoolCreateFlagBits::eResetCommandBuffer, *indices.graphicsFamily});
    }

    void createTextureImage() {
        constexpr uint32_t texWidth = 256;
        constexpr uint32_t texHeight = 256;
        constexpr uint32_t checkerSize = 32;
        const vk::Format textureFormat = vk::Format::eR8G8B8A8Srgb;

        mipLevels = static_cast<uint32_t>(std::floor(std::log2(std::max(texWidth, texHeight)))) + 1;

        std::vector<uint8_t> pixels(texWidth * texHeight * 4);
        for (uint32_t y = 0; y < texHeight; ++y) {
            for (uint32_t x = 0; x < texWidth; ++x) {
                const bool white = ((x / checkerSize) + (y / checkerSize)) % 2 == 0;
                const uint8_t c = white ? 255 : 42;
                const size_t i = (y * texWidth + x) * 4;
                pixels[i + 0] = c;
                pixels[i + 1] = c;
                pixels[i + 2] = c;
                pixels[i + 3] = 255;
            }
        }

        vk::Buffer stagingBuffer;
        vk::DeviceMemory stagingMemory;
        createBuffer(
            pixels.size(),
            vk::BufferUsageFlagBits::eTransferSrc,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
            stagingBuffer,
            stagingMemory
        );

        void* data = device.mapMemory(stagingMemory, 0, pixels.size());
        std::memcpy(data, pixels.data(), pixels.size());
        device.unmapMemory(stagingMemory);

        createImage(
            texWidth, texHeight, mipLevels, textureFormat, vk::ImageTiling::eOptimal,
            vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled,
            vk::MemoryPropertyFlagBits::eDeviceLocal, textureImage, textureImageMemory
        );

        transitionImageLayout(textureImage, textureFormat, vk::ImageLayout::eUndefined, vk::ImageLayout::eTransferDstOptimal, mipLevels);
        copyBufferToImage(stagingBuffer, textureImage, texWidth, texHeight);
        generateMipmaps(textureImage, textureFormat, texWidth, texHeight, mipLevels);

        device.destroyBuffer(stagingBuffer);
        device.freeMemory(stagingMemory);
    }

    void createTextureImageView() {
        textureImageView = createImageView(textureImage, vk::Format::eR8G8B8A8Srgb, vk::ImageAspectFlagBits::eColor, mipLevels);
    }

    void createTextureSampler() {
        const auto properties = physicalDevice.getProperties();
        const auto features = physicalDevice.getFeatures();

        vk::SamplerCreateInfo info(
            {}, vk::Filter::eLinear, vk::Filter::eLinear, vk::SamplerMipmapMode::eLinear,
            vk::SamplerAddressMode::eRepeat, vk::SamplerAddressMode::eRepeat, vk::SamplerAddressMode::eRepeat,
            0.0f,
            features.samplerAnisotropy ? VK_TRUE : VK_FALSE,
            features.samplerAnisotropy ? properties.limits.maxSamplerAnisotropy : 1.0f,
            VK_FALSE, vk::CompareOp::eAlways, 0.0f, static_cast<float>(mipLevels),
            vk::BorderColor::eIntOpaqueBlack, VK_FALSE
        );

        textureSampler = device.createSampler(info);
    }

    void createVertexBuffer() {
        createDeviceLocalBuffer(vertices.data(), sizeof(vertices), vk::BufferUsageFlagBits::eVertexBuffer, vertexBuffer, vertexBufferMemory);
    }

    void createIndexBuffer() {
        createDeviceLocalBuffer(indices.data(), sizeof(indices), vk::BufferUsageFlagBits::eIndexBuffer, indexBuffer, indexBufferMemory);
    }

    void createDeviceLocalBuffer(const void* source, vk::DeviceSize size, vk::BufferUsageFlags usage, vk::Buffer& buffer, vk::DeviceMemory& memory) {
        vk::Buffer stagingBuffer;
        vk::DeviceMemory stagingMemory;

        createBuffer(
            size,
            vk::BufferUsageFlagBits::eTransferSrc,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
            stagingBuffer,
            stagingMemory
        );

        void* data = device.mapMemory(stagingMemory, 0, size);
        std::memcpy(data, source, static_cast<size_t>(size));
        device.unmapMemory(stagingMemory);

        createBuffer(size, usage | vk::BufferUsageFlagBits::eTransferDst, vk::MemoryPropertyFlagBits::eDeviceLocal, buffer, memory);
        copyBuffer(stagingBuffer, buffer, size);

        device.destroyBuffer(stagingBuffer);
        device.freeMemory(stagingMemory);
    }

    void createUniformBuffers() {
        const vk::DeviceSize bufferSize = sizeof(MvpUbo);
        uniformBuffers.resize(MAX_FRAMES_IN_FLIGHT);
        uniformBuffersMemory.resize(MAX_FRAMES_IN_FLIGHT);

        for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            createBuffer(
                bufferSize,
                vk::BufferUsageFlagBits::eUniformBuffer,
                vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
                uniformBuffers[i],
                uniformBuffersMemory[i]
            );
        }
    }

    void createDescriptorPool() {
        std::array<vk::DescriptorPoolSize, 2> poolSizes = {{
            {vk::DescriptorType::eUniformBuffer, MAX_FRAMES_IN_FLIGHT},
            {vk::DescriptorType::eCombinedImageSampler, MAX_FRAMES_IN_FLIGHT},
        }};
        descriptorPool = device.createDescriptorPool({{}, MAX_FRAMES_IN_FLIGHT, poolSizes});
    }

    void createDescriptorSets() {
        std::vector<vk::DescriptorSetLayout> layouts(MAX_FRAMES_IN_FLIGHT, descriptorSetLayout);
        descriptorSets = device.allocateDescriptorSets({descriptorPool, layouts});

        for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            vk::DescriptorBufferInfo bufferInfo(uniformBuffers[i], 0, sizeof(MvpUbo));
            vk::DescriptorImageInfo imageInfo(textureSampler, textureImageView, vk::ImageLayout::eShaderReadOnlyOptimal);

            std::array<vk::WriteDescriptorSet, 2> writes = {{
                {descriptorSets[i], 0, 0, vk::DescriptorType::eUniformBuffer, {}, bufferInfo},
                {descriptorSets[i], 1, 0, vk::DescriptorType::eCombinedImageSampler, imageInfo},
            }};

            device.updateDescriptorSets(writes, {});
        }
    }

    void createCommandBuffers() {
        commandBuffers = device.allocateCommandBuffers({commandPool, vk::CommandBufferLevel::ePrimary, MAX_FRAMES_IN_FLIGHT});
    }

    void createSyncObjects() {
        imageAvailableSemaphores.resize(MAX_FRAMES_IN_FLIGHT);
        renderFinishedSemaphores.resize(MAX_FRAMES_IN_FLIGHT);
        inFlightFences.resize(MAX_FRAMES_IN_FLIGHT);

        vk::SemaphoreCreateInfo semaphoreInfo;
        vk::FenceCreateInfo fenceInfo(vk::FenceCreateFlagBits::eSignaled);

        for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            imageAvailableSemaphores[i] = device.createSemaphore(semaphoreInfo);
            renderFinishedSemaphores[i] = device.createSemaphore(semaphoreInfo);
            inFlightFences[i] = device.createFence(fenceInfo);
        }
    }

    void drawFrame() {
        if (device.waitForFences(inFlightFences[currentFrame], VK_TRUE, UINT64_MAX) != vk::Result::eSuccess) {
            throw std::runtime_error("failed waiting for frame fence");
        }

        auto acquire = device.acquireNextImageKHR(swapchain, UINT64_MAX, imageAvailableSemaphores[currentFrame]);
        if (acquire.result == vk::Result::eErrorOutOfDateKHR) {
            recreateSwapchain();
            return;
        }
        if (acquire.result != vk::Result::eSuccess && acquire.result != vk::Result::eSuboptimalKHR) {
            throw std::runtime_error("failed to acquire swapchain image");
        }

        const uint32_t imageIndex = acquire.value;
        updateUniformBuffer(currentFrame);

        device.resetFences(inFlightFences[currentFrame]);
        commandBuffers[currentFrame].reset();
        recordCommandBuffer(commandBuffers[currentFrame], imageIndex);

        vk::PipelineStageFlags waitStage = vk::PipelineStageFlagBits::eColorAttachmentOutput;
        vk::SubmitInfo submitInfo(
            imageAvailableSemaphores[currentFrame],
            waitStage,
            commandBuffers[currentFrame],
            renderFinishedSemaphores[currentFrame]
        );
        graphicsQueue.submit(submitInfo, inFlightFences[currentFrame]);

        vk::PresentInfoKHR presentInfo(renderFinishedSemaphores[currentFrame], swapchain, imageIndex);
        const vk::Result presentResult = presentQueue.presentKHR(presentInfo);

        if (presentResult == vk::Result::eErrorOutOfDateKHR || presentResult == vk::Result::eSuboptimalKHR || framebufferResized) {
            framebufferResized = false;
            recreateSwapchain();
        } else if (presentResult != vk::Result::eSuccess) {
            throw std::runtime_error("failed to present swapchain image");
        }

        currentFrame = (currentFrame + 1) % MAX_FRAMES_IN_FLIGHT;
    }

    void recordCommandBuffer(vk::CommandBuffer commandBuffer, uint32_t imageIndex) {
        commandBuffer.begin({});

        std::array<vk::ClearValue, 2> clearValues = {
            vk::ClearColorValue(std::array<float, 4>{0.03f, 0.04f, 0.05f, 1.0f}),
            vk::ClearDepthStencilValue(1.0f, 0),
        };

        vk::RenderPassBeginInfo renderPassInfo(
            renderPass,
            framebuffers[imageIndex],
            {{0, 0}, swapchainExtent},
            clearValues
        );

        commandBuffer.beginRenderPass(renderPassInfo, vk::SubpassContents::eInline);

        vk::Viewport viewport(0.0f, 0.0f, static_cast<float>(swapchainExtent.width), static_cast<float>(swapchainExtent.height), 0.0f, 1.0f);
        vk::Rect2D scissor({0, 0}, swapchainExtent);
        commandBuffer.setViewport(0, viewport);
        commandBuffer.setScissor(0, scissor);

        vk::DeviceSize offset = 0;
        commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, graphicsPipeline);
        commandBuffer.bindVertexBuffers(0, vertexBuffer, offset);
        commandBuffer.bindIndexBuffer(indexBuffer, 0, vk::IndexType::eUint16);
        commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, pipelineLayout, 0, descriptorSets[currentFrame], {});
        commandBuffer.drawIndexed(static_cast<uint32_t>(indices.size()), 1, 0, 0, 0);

        commandBuffer.endRenderPass();
        commandBuffer.end();
    }

    void updateUniformBuffer(uint32_t frame) {
        const float aspect = static_cast<float>(swapchainExtent.width) / static_cast<float>(swapchainExtent.height);

        glm::mat4 model{1.0f};
        model = glm::rotate(model, yaw, glm::vec3(0.0f, 1.0f, 0.0f));
        model = glm::rotate(model, pitch, glm::vec3(1.0f, 0.0f, 0.0f));

        MvpUbo ubo{};
        ubo.model = model;
        ubo.view = glm::lookAt(glm::vec3(0.0f, 0.0f, 5.0f), glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f));
        ubo.proj = glm::perspective(glm::radians(45.0f), aspect, 0.1f, 10.0f);
        ubo.proj[1][1] *= -1.0f;

        void* data = device.mapMemory(uniformBuffersMemory[frame], 0, sizeof(ubo));
        std::memcpy(data, &ubo, sizeof(ubo));
        device.unmapMemory(uniformBuffersMemory[frame]);
    }

    void recreateSwapchain() {
        int width = 0;
        int height = 0;
        glfwGetFramebufferSize(window, &width, &height);
        while (width == 0 || height == 0) {
            glfwGetFramebufferSize(window, &width, &height);
            glfwWaitEvents();
        }

        device.waitIdle();
        cleanupSwapchain();

        createSwapchain();
        createImageViews();
        createDepthResources();
        createFramebuffers();
    }

    void cleanupSwapchain() {
        for (auto framebuffer : framebuffers) {
            device.destroyFramebuffer(framebuffer);
        }
        framebuffers.clear();

        device.destroyImageView(depthImageView);
        device.destroyImage(depthImage);
        device.freeMemory(depthImageMemory);

        for (auto imageView : swapchainImageViews) {
            device.destroyImageView(imageView);
        }
        swapchainImageViews.clear();

        device.destroySwapchainKHR(swapchain);
    }

    void createDepthResources() {
        depthFormat = findDepthFormat();
        createImage(
            swapchainExtent.width, swapchainExtent.height, 1, depthFormat, vk::ImageTiling::eOptimal,
            vk::ImageUsageFlagBits::eDepthStencilAttachment,
            vk::MemoryPropertyFlagBits::eDeviceLocal,
            depthImage,
            depthImageMemory
        );
        depthImageView = createImageView(depthImage, depthFormat, vk::ImageAspectFlagBits::eDepth, 1);
    }

    vk::Format findDepthFormat() const {
        return findSupportedFormat(
            {vk::Format::eD32Sfloat, vk::Format::eD24UnormS8Uint},
            vk::ImageTiling::eOptimal,
            vk::FormatFeatureFlagBits::eDepthStencilAttachment
        );
    }

    vk::Format findSupportedFormat(const std::vector<vk::Format>& candidates, vk::ImageTiling tiling, vk::FormatFeatureFlags features) const {
        for (vk::Format format : candidates) {
            const auto props = physicalDevice.getFormatProperties(format);
            if (tiling == vk::ImageTiling::eLinear && (props.linearTilingFeatures & features) == features) {
                return format;
            }
            if (tiling == vk::ImageTiling::eOptimal && (props.optimalTilingFeatures & features) == features) {
                return format;
            }
        }
        throw std::runtime_error("failed to find supported format");
    }

    void createBuffer(vk::DeviceSize size, vk::BufferUsageFlags usage, vk::MemoryPropertyFlags properties, vk::Buffer& buffer, vk::DeviceMemory& memory) {
        buffer = device.createBuffer({{}, size, usage, vk::SharingMode::eExclusive});
        const auto requirements = device.getBufferMemoryRequirements(buffer);

        vk::MemoryAllocateInfo allocInfo(requirements.size, findMemoryType(requirements.memoryTypeBits, properties));
        memory = device.allocateMemory(allocInfo);
        device.bindBufferMemory(buffer, memory, 0);
    }

    uint32_t findMemoryType(uint32_t typeFilter, vk::MemoryPropertyFlags properties) const {
        const auto memoryProperties = physicalDevice.getMemoryProperties();

        for (uint32_t i = 0; i < memoryProperties.memoryTypeCount; ++i) {
            if ((typeFilter & (1 << i)) &&
                (memoryProperties.memoryTypes[i].propertyFlags & properties) == properties) {
                return i;
            }
        }

        throw std::runtime_error("buffer/image allocation failure: suitable memory type not found");
    }

    void createImage(
        uint32_t width,
        uint32_t height,
        uint32_t levels,
        vk::Format format,
        vk::ImageTiling tiling,
        vk::ImageUsageFlags usage,
        vk::MemoryPropertyFlags properties,
        vk::Image& image,
        vk::DeviceMemory& memory
    ) {
        vk::ImageCreateInfo imageInfo(
            {}, vk::ImageType::e2D, format, {width, height, 1}, levels, 1,
            vk::SampleCountFlagBits::e1, tiling, usage, vk::SharingMode::eExclusive,
            {}, vk::ImageLayout::eUndefined
        );

        image = device.createImage(imageInfo);
        const auto requirements = device.getImageMemoryRequirements(image);
        memory = device.allocateMemory({requirements.size, findMemoryType(requirements.memoryTypeBits, properties)});
        device.bindImageMemory(image, memory, 0);
    }

    vk::ImageView createImageView(vk::Image image, vk::Format format, vk::ImageAspectFlags aspect, uint32_t levels) const {
        vk::ImageSubresourceRange range(aspect, 0, levels, 0, 1);
        return device.createImageView({{}, image, vk::ImageViewType::e2D, format, {}, range});
    }

    vk::CommandBuffer beginSingleTimeCommands() const {
        vk::CommandBuffer commandBuffer = device.allocateCommandBuffers({commandPool, vk::CommandBufferLevel::ePrimary, 1}).front();
        commandBuffer.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
        return commandBuffer;
    }

    void endSingleTimeCommands(vk::CommandBuffer commandBuffer) const {
        commandBuffer.end();
        graphicsQueue.submit(vk::SubmitInfo({}, {}, commandBuffer));
        graphicsQueue.waitIdle();
        device.freeCommandBuffers(commandPool, commandBuffer);
    }

    void copyBuffer(vk::Buffer src, vk::Buffer dst, vk::DeviceSize size) {
        vk::CommandBuffer commandBuffer = beginSingleTimeCommands();
        commandBuffer.copyBuffer(src, dst, vk::BufferCopy(0, 0, size));
        endSingleTimeCommands(commandBuffer);
    }

    void copyBufferToImage(vk::Buffer buffer, vk::Image image, uint32_t width, uint32_t height) {
        vk::CommandBuffer commandBuffer = beginSingleTimeCommands();

        vk::BufferImageCopy region(
            0, 0, 0,
            {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
            {0, 0, 0},
            {width, height, 1}
        );

        commandBuffer.copyBufferToImage(buffer, image, vk::ImageLayout::eTransferDstOptimal, region);
        endSingleTimeCommands(commandBuffer);
    }

    void transitionImageLayout(vk::Image image, vk::Format, vk::ImageLayout oldLayout, vk::ImageLayout newLayout, uint32_t levels) {
        vk::CommandBuffer commandBuffer = beginSingleTimeCommands();

        vk::ImageMemoryBarrier barrier(
            {}, {}, oldLayout, newLayout, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            image, {vk::ImageAspectFlagBits::eColor, 0, levels, 0, 1}
        );

        vk::PipelineStageFlags sourceStage;
        vk::PipelineStageFlags destinationStage;

        if (oldLayout == vk::ImageLayout::eUndefined && newLayout == vk::ImageLayout::eTransferDstOptimal) {
            barrier.srcAccessMask = {};
            barrier.dstAccessMask = vk::AccessFlagBits::eTransferWrite;
            sourceStage = vk::PipelineStageFlagBits::eTopOfPipe;
            destinationStage = vk::PipelineStageFlagBits::eTransfer;
        } else if (oldLayout == vk::ImageLayout::eTransferDstOptimal && newLayout == vk::ImageLayout::eShaderReadOnlyOptimal) {
            barrier.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
            barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead;
            sourceStage = vk::PipelineStageFlagBits::eTransfer;
            destinationStage = vk::PipelineStageFlagBits::eFragmentShader;
        } else {
            throw std::runtime_error("unsupported image layout transition");
        }

        commandBuffer.pipelineBarrier(sourceStage, destinationStage, {}, {}, {}, barrier);
        endSingleTimeCommands(commandBuffer);
    }

    void generateMipmaps(vk::Image image, vk::Format imageFormat, int32_t texWidth, int32_t texHeight, uint32_t levels) {
        const auto formatProperties = physicalDevice.getFormatProperties(imageFormat);
        if (!(formatProperties.optimalTilingFeatures & vk::FormatFeatureFlagBits::eSampledImageFilterLinear)) {
            throw std::runtime_error("unsupported linear blit for texture format");
        }

        vk::CommandBuffer commandBuffer = beginSingleTimeCommands();

        vk::ImageMemoryBarrier barrier(
            {}, {}, vk::ImageLayout::eUndefined, vk::ImageLayout::eUndefined,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            image, {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}
        );

        int32_t mipWidth = texWidth;
        int32_t mipHeight = texHeight;

        for (uint32_t i = 1; i < levels; ++i) {
            barrier.subresourceRange.baseMipLevel = i - 1;
            barrier.oldLayout = vk::ImageLayout::eTransferDstOptimal;
            barrier.newLayout = vk::ImageLayout::eTransferSrcOptimal;
            barrier.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
            barrier.dstAccessMask = vk::AccessFlagBits::eTransferRead;
            commandBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eTransfer, {}, {}, {}, barrier);

            vk::ImageBlit blit(
                {vk::ImageAspectFlagBits::eColor, i - 1, 0, 1},
                {{{0, 0, 0}, {mipWidth, mipHeight, 1}}},
                {vk::ImageAspectFlagBits::eColor, i, 0, 1},
                {{{0, 0, 0}, {mipWidth > 1 ? mipWidth / 2 : 1, mipHeight > 1 ? mipHeight / 2 : 1, 1}}}
            );

            commandBuffer.blitImage(
                image, vk::ImageLayout::eTransferSrcOptimal,
                image, vk::ImageLayout::eTransferDstOptimal,
                blit,
                vk::Filter::eLinear
            );

            barrier.oldLayout = vk::ImageLayout::eTransferSrcOptimal;
            barrier.newLayout = vk::ImageLayout::eShaderReadOnlyOptimal;
            barrier.srcAccessMask = vk::AccessFlagBits::eTransferRead;
            barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead;
            commandBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eFragmentShader, {}, {}, {}, barrier);

            mipWidth = mipWidth > 1 ? mipWidth / 2 : 1;
            mipHeight = mipHeight > 1 ? mipHeight / 2 : 1;
        }

        barrier.subresourceRange.baseMipLevel = levels - 1;
        barrier.oldLayout = vk::ImageLayout::eTransferDstOptimal;
        barrier.newLayout = vk::ImageLayout::eShaderReadOnlyOptimal;
        barrier.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
        barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead;
        commandBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eFragmentShader, {}, {}, {}, barrier);

        endSingleTimeCommands(commandBuffer);
    }

    void cleanup() {
        cleanupSwapchain();

        for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            device.destroySemaphore(renderFinishedSemaphores[i]);
            device.destroySemaphore(imageAvailableSemaphores[i]);
            device.destroyFence(inFlightFences[i]);
        }

        device.destroyDescriptorPool(descriptorPool);
        device.destroyDescriptorSetLayout(descriptorSetLayout);
        device.destroySampler(textureSampler);
        device.destroyImageView(textureImageView);
        device.destroyImage(textureImage);
        device.freeMemory(textureImageMemory);

        for (size_t i = 0; i < uniformBuffers.size(); ++i) {
            device.destroyBuffer(uniformBuffers[i]);
            device.freeMemory(uniformBuffersMemory[i]);
        }

        device.destroyBuffer(indexBuffer);
        device.freeMemory(indexBufferMemory);
        device.destroyBuffer(vertexBuffer);
        device.freeMemory(vertexBufferMemory);

        device.destroyPipeline(graphicsPipeline);
        device.destroyPipelineLayout(pipelineLayout);
        device.destroyRenderPass(renderPass);
        device.destroyCommandPool(commandPool);
        device.destroy();
        instance.destroySurfaceKHR(surface);
        instance.destroy();

        glfwDestroyWindow(window);
        glfwTerminate();
    }
};

int main() {
    try {
        App app;
        app.run();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}