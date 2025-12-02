cmake_minimum_required(VERSION 3.14)

# Set CMP0135 policy to control timestamp handling for FetchContent archive extraction
# when CMake version 3.24 or later is available
if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
    cmake_policy(SET CMP0135 NEW)
    set(DOWNLOAD_EXTRACT_TIMESTAMP_OPTION DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
else()
    set(DOWNLOAD_EXTRACT_TIMESTAMP_OPTION "")
endif()

project(EigenMatrixIO VERSION ${PROJECT_VERSION} LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Set the build type if not specified
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Debug")
endif()

# Define source and include directories
set(INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include")

# Fetch Eigen
include(FetchContent)
FetchContent_Declare(
    Eigen
    URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.zip
    ${DOWNLOAD_EXTRACT_TIMESTAMP_OPTION}
)
FetchContent_MakeAvailable(Eigen)

# Build example application
set(APP_NAME example)

# Set source files for the project
set(EIGENIO_EXAMPLE_SOURCE_FILES
    main.cpp
)

add_executable(${APP_NAME} ${EIGENIO_EXAMPLE_SOURCE_FILES})
target_include_directories(${APP_NAME} PRIVATE
    ${INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${Eigen_SOURCE_DIR}
    ${Eigen_BINARY_DIR}
)
target_link_libraries(${APP_NAME} Eigen3::Eigen)
