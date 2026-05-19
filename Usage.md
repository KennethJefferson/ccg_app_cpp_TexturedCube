# Usage

## How to use this Claude Code Application

### Prerequisites

- Vulkan SDK 1.3+ (1.4.350 verified)
- CMake 3.20+
- C++20 compiler (MSVC 14.4+, GCC 11+, Clang 15+)
- GLFW 3.4+ and GLM 1.0+ (via vcpkg or system install)

### Build (Windows + vcpkg)

```
cmake -B build -S . -DCMAKE_TOOLCHAIN_FILE=C:/vcpkg/scripts/buildsystems/vcpkg.cmake -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

### Build (Linux / macOS)

```
cmake -B build -S .
cmake --build build --config Release
```

### Run

```
./build/Release/<exe-name>      # Windows
./build/<exe-name>               # Linux/macOS
```

Refer to CMakeLists.txt for the executable name.

### Troubleshooting

- `find_package(glfw3 ...)` failure -> install via vcpkg: `vcpkg install glfw3:x64-windows glm:x64-windows`
- Runtime crash 0xC0000005 (Windows) -> set `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` for diagnostic output before launch
- `setPpEnabled*` compile errors -> Vulkan-HPP renamed to single-P `setPEnabled*` in 1.3.275+; update call sites