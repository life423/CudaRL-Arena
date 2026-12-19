cmake_minimum_required(VERSION 3.24)
project(PondRepeatedTurnCheck LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/W4 /WX /permissive-)
else()
    add_compile_options(-Wall -Wextra -Wpedantic -Werror)
endif()

add_executable(pond_repeated_turn_check main.cpp scorer.cpp)

include(CTest)
if(BUILD_TESTING)
    add_executable(pond_repeated_turn_tests tests.cpp scorer.cpp)
    add_test(NAME pond_repeated_turn_tests COMMAND pond_repeated_turn_tests)
endif()
