cmake_minimum_required(VERSION 3.20)
project(ygo_duel_ai LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(YGO_ENABLE_ONNXRUNTIME "Enable native C++20 ONNX Runtime agent" ON)

set(ORT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/external/onnxruntime")
set(YGO_HAS_ONNXRUNTIME OFF)
if (YGO_ENABLE_ONNXRUNTIME AND EXISTS "${ORT_ROOT}/include/onnxruntime_cxx_api.h")
    if (MSVC AND EXISTS "${ORT_ROOT}/lib/onnxruntime.lib")
        set(ORT_LINK_TARGET "${ORT_ROOT}/lib/onnxruntime.lib")
        set(YGO_HAS_ONNXRUNTIME ON)
    elseif (WIN32 AND EXISTS "${ORT_ROOT}/lib/onnxruntime.dll")
        set(ORT_LINK_TARGET "${ORT_ROOT}/lib/onnxruntime.dll")
        set(YGO_HAS_ONNXRUNTIME ON)
    elseif (UNIX AND NOT APPLE)
        if (EXISTS "${ORT_ROOT}/lib/libonnxruntime.so")
            set(ORT_LINK_TARGET "${ORT_ROOT}/lib/libonnxruntime.so")
            set(YGO_HAS_ONNXRUNTIME ON)
        else()
            file(GLOB _ort_so_candidates "${ORT_ROOT}/lib/libonnxruntime.so.*")
            list(SORT _ort_so_candidates)
            list(LENGTH _ort_so_candidates _ort_so_count)
            if (_ort_so_count GREATER 0)
                list(GET _ort_so_candidates 0 ORT_LINK_TARGET)
                set(YGO_HAS_ONNXRUNTIME ON)
            endif()
        endif()
    endif()
endif()
if (YGO_HAS_ONNXRUNTIME)
    message(STATUS "ONNX Runtime enabled: ${ORT_ROOT} (link: ${ORT_LINK_TARGET})")
else()
    message(STATUS "ONNX Runtime not found at ${ORT_ROOT}; building with graceful fallback")
endif()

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
    src/decision/onnx_pv_agent.cpp
    src/decision/shm_pv_agent.cpp
    src/decision/neural_search_agent.cpp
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

if (YGO_HAS_ONNXRUNTIME)
    target_compile_definitions(ygo_ai_core PUBLIC YGO_HAS_ONNXRUNTIME=1)
    target_include_directories(ygo_ai_core PUBLIC "${ORT_ROOT}/include")
    if (NOT WIN32)
        target_link_libraries(ygo_ai_core PUBLIC "${ORT_LINK_TARGET}")
    endif()
endif()

if (MSVC)
    target_compile_options(ygo_ai_core PRIVATE /utf-8 /W4)
else()
    target_compile_options(ygo_ai_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Headless harness executable
add_executable(headless_harness
    src/bridge/main.cpp
    src/bridge/tcp_host.cpp
)
target_link_libraries(headless_harness PRIVATE ygo_ai_core)
if (WIN32)
    target_link_libraries(headless_harness PRIVATE ws2_32)
endif()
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

if (YGO_HAS_ONNXRUNTIME AND UNIX AND NOT APPLE)
    foreach(tgt headless_harness test_core_invariants)
        set_target_properties(${tgt} PROPERTIES
            BUILD_RPATH "${ORT_ROOT}/lib;\$ORIGIN"
            INSTALL_RPATH "${ORT_ROOT}/lib;\$ORIGIN"
        )
    endforeach()
endif()

if (YGO_HAS_ONNXRUNTIME AND EXISTS "${ORT_ROOT}/lib/onnxruntime.dll")
    foreach(tgt headless_harness test_core_invariants)
        add_custom_command(TARGET ${tgt} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${ORT_ROOT}/lib/onnxruntime.dll"
                "$<TARGET_FILE_DIR:${tgt}>/onnxruntime.dll"
            COMMENT "Copying onnxruntime.dll for ${tgt}"
        )
        if (EXISTS "${ORT_ROOT}/lib/onnxruntime_providers_shared.dll")
            add_custom_command(TARGET ${tgt} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${ORT_ROOT}/lib/onnxruntime_providers_shared.dll"
                    "$<TARGET_FILE_DIR:${tgt}>/onnxruntime_providers_shared.dll"
            )
        endif()
    endforeach()
endif()
