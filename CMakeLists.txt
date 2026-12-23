cmake_minimum_required(VERSION 3.20)
project(ygo_duel_ai LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# TODO: 后续拉取 third_party/ygopro-core 与 lua / sqlite3 依赖后启用静态编译
# add_subdirectory(third_party/ygopro-core)

add_executable(headless_harness
    src/bridge/main.cpp
    src/bridge/duel_runner.cpp
    src/bridge/state_exporter.cpp
)

target_include_directories(headless_harness PRIVATE
    src
    # third_party/ygopro-core
)

if (MSVC)
    target_compile_options(headless_harness PRIVATE /utf-8 /W4)
else()
    target_compile_options(headless_harness PRIVATE -Wall -Wextra -Wpedantic)
endif()
