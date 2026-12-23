cmake_minimum_required(VERSION 3.20)
project(ygo_duel_ai LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Third-party: Lua 5.3.6 (static, compiled as C++ to match ygopro-core linkage)
file(GLOB LUA_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/lua/*.c")
list(FILTER LUA_SOURCES EXCLUDE REGEX "/(lua|luac)\\.c$")
set_source_files_properties(${LUA_SOURCES} PROPERTIES LANGUAGE CXX)
add_library(lua_static STATIC ${LUA_SOURCES})
target_include_directories(lua_static PUBLIC third_party/lua)
if (MSVC)
    target_compile_options(lua_static PRIVATE /w)
else()
    target_compile_options(lua_static PRIVATE -w)
endif()

# Third-party: SQLite3 Amalgamation (static)
add_library(sqlite3_static STATIC third_party/sqlite3/sqlite3.c)
target_include_directories(sqlite3_static PUBLIC third_party/sqlite3)
if (MSVC)
    target_compile_options(sqlite3_static PRIVATE /w)
else()
    target_compile_options(sqlite3_static PRIVATE -w)
endif()

# Third-party: ygopro-core / ocgcore (static)
file(GLOB OCGCORE_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ygopro-core/*.cpp")
add_library(ocgcore STATIC ${OCGCORE_SOURCES})
target_include_directories(ocgcore PUBLIC third_party/ygopro-core)
target_link_libraries(ocgcore PUBLIC lua_static)
target_compile_features(ocgcore PUBLIC cxx_std_14)
if (MSVC)
    target_compile_options(ocgcore PRIVATE /w)
else()
    target_compile_options(ocgcore PRIVATE -w)
endif()

# Shared core library (L1-L5)
add_library(ygo_ai_core STATIC
    src/bridge/duel_runner.cpp
    src/bridge/state_exporter.cpp
    src/bridge/random_agent.cpp
    src/ir/card_ir.cpp
    src/belief/belief_engine.cpp
    src/encoder/semantic_encoder.cpp
    src/encoder/tensor_encoder.cpp
    src/decision/ir_heuristic_agent.cpp
    src/decision/external_stdio_agent.cpp
    src/decision/rollout_search_agent.cpp
)

target_include_directories(ygo_ai_core PUBLIC
    src
    third_party/ygopro-core
    third_party
)

target_link_libraries(ygo_ai_core PUBLIC
    ocgcore
    sqlite3_static
)

if (MSVC)
    target_compile_options(ygo_ai_core PRIVATE /utf-8 /W4)
else()
    target_compile_options(ygo_ai_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Headless harness executable
add_executable(headless_harness
    src/bridge/main.cpp
)
target_link_libraries(headless_harness PRIVATE ygo_ai_core)
if (MSVC)
    target_compile_options(headless_harness PRIVATE /utf-8 /W4)
else()
    target_compile_options(headless_harness PRIVATE -Wall -Wextra -Wpedantic)
endif()

# CTest regression suite
enable_testing()
add_executable(test_core_invariants
    tests/test_core_invariants.cpp
)
target_link_libraries(test_core_invariants PRIVATE ygo_ai_core)
if (MSVC)
    target_compile_options(test_core_invariants PRIVATE /utf-8 /W4)
else()
    target_compile_options(test_core_invariants PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_test(NAME core_invariants COMMAND test_core_invariants WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
