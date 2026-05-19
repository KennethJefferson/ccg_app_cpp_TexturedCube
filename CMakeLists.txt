cmake_minimum_required(VERSION 3.20)
project(VulkanTexturedCube LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Vulkan REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)

add_executable(VulkanTexturedCube src/main.cpp)

target_link_libraries(VulkanTexturedCube
    PRIVATE
        Vulkan::Vulkan
        glfw
        glm::glm
)

target_compile_definitions(VulkanTexturedCube PRIVATE GLM_FORCE_RADIANS GLM_FORCE_DEPTH_ZERO_TO_ONE)

find_program(GLSLC glslc HINTS "$ENV{VULKAN_SDK}/Bin")

if(NOT GLSLC)
    message(FATAL_ERROR "glslc not found. Install the Vulkan SDK and ensure glslc is on PATH.")
endif()

set(SHADER_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
set(SHADER_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${SHADER_BINARY_DIR}")

set(SHADERS
    "${SHADER_SOURCE_DIR}/cube.vert"
    "${SHADER_SOURCE_DIR}/cube.frag"
)

foreach(SHADER ${SHADERS})
    get_filename_component(SHADER_NAME "${SHADER}" NAME)
    set(SPIRV "${SHADER_BINARY_DIR}/${SHADER_NAME}.spv")
    add_custom_command(
        OUTPUT "${SPIRV}"
        COMMAND "${GLSLC}" "${SHADER}" -o "${SPIRV}"
        DEPENDS "${SHADER}"
        COMMENT "Compiling ${SHADER_NAME}"
        VERBATIM
    )
    list(APPEND SPIRV_SHADERS "${SPIRV}")
endforeach()

add_custom_target(CompileShaders DEPENDS ${SPIRV_SHADERS})
add_dependencies(VulkanTexturedCube CompileShaders)

add_custom_command(TARGET VulkanTexturedCube POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${SHADER_BINARY_DIR}"
        "$<TARGET_FILE_DIR:VulkanTexturedCube>/shaders"
)