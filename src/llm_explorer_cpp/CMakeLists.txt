cmake_minimum_required(VERSION 3.20)
project(llm_explorer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Statically link the MSVC runtime so the produced .exe is completely self-contained.
if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

add_library(llm_explorer_core STATIC
    src/estimator.cpp
    src/grouper.cpp
    src/lookup.cpp
    src/parser.cpp
)
target_include_directories(llm_explorer_core PUBLIC src)
target_compile_definitions(llm_explorer_core PUBLIC UNICODE _UNICODE NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
    target_compile_options(llm_explorer_core PRIVATE /W4 /utf-8 /permissive-)
endif()
target_link_libraries(llm_explorer_core PUBLIC shell32)

add_executable(llm-explorer WIN32
    src/main.cpp
)
target_link_libraries(llm-explorer PRIVATE
    llm_explorer_core
    comctl32
    comdlg32
    ole32
    dwmapi
    gdi32
    user32
    uxtheme
)
if(MSVC)
    target_compile_options(llm-explorer PRIVATE /W4 /utf-8 /permissive-)
    target_link_options(llm-explorer PRIVATE
        "/MANIFESTDEPENDENCY:type='win32' name='Microsoft.Windows.Common-Controls' version='6.0.0.0' processorArchitecture='*' publicKeyToken='6595b64144ccf1df' language='*'"
    )
endif()

enable_testing()
add_executable(llm_explorer_tests
    tests/test_main.cpp
)
target_link_libraries(llm_explorer_tests PRIVATE llm_explorer_core)
if(MSVC)
    target_compile_options(llm_explorer_tests PRIVATE /W4 /utf-8 /permissive-)
endif()
add_test(NAME core_tests COMMAND llm_explorer_tests)
