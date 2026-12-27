cmake_minimum_required(VERSION 3.16)
project(mini_basalt_sim VERSION 0.1.0 LANGUAGES CXX)

# 强制 C++17 标准（禁用非标准扩展）
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (Debug/Release/RelWithDebInfo)" FORCE)
endif()

option(MINI_BASALT_ENABLE_SANITIZERS "Enable ASan/UBSan in Debug builds" ON)
option(MINI_BASALT_BUILD_TESTS "Build C++ unit tests for CTest" ON)

add_library(mini_basalt_options INTERFACE)
target_compile_features(mini_basalt_options INTERFACE cxx_std_17)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(mini_basalt_options INTERFACE
        -Wall
        -Wextra
        -Wpedantic
        -Wconversion
        -Wsign-conversion
        $<$<CONFIG:Release>:-O3 -DNDEBUG>
        $<$<CONFIG:Debug>:-O0 -g>
    )
    if(MINI_BASALT_ENABLE_SANITIZERS)
        target_compile_options(mini_basalt_options INTERFACE
            $<$<CONFIG:Debug>:-fsanitize=address,undefined -fno-omit-frame-pointer>
        )
        target_link_options(mini_basalt_options INTERFACE
            $<$<CONFIG:Debug>:-fsanitize=address,undefined>
        )
    endif()
endif()

# 启用 CTest 框架
include(CTest)

# 阶段 5（题 17 / 题 21）C++17 回放引擎目标（文件落盘后自动纳入构建）
set(REPLAY_SOURCES "")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/replay.cc")
    list(APPEND REPLAY_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/replay.cc")
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cost_policy.cc")
    list(APPEND REPLAY_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/cost_policy.cc")
endif()

if(REPLAY_SOURCES)
    add_executable(replay ${REPLAY_SOURCES})
    target_include_directories(replay PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(replay PRIVATE mini_basalt_options)
endif()

if(MINI_BASALT_BUILD_TESTS AND BUILD_TESTING)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_replay.cc")
        add_executable(test_replay "${CMAKE_CURRENT_SOURCE_DIR}/test_replay.cc")
        target_include_directories(test_replay PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
        target_link_libraries(test_replay PRIVATE mini_basalt_options)
        add_test(NAME mini_basalt_sim_replay COMMAND test_replay)
    endif()
endif()
