rem Build script for the example application
rem Usage: Run this script in the command prompt to build the example.
rem        After building, 'build\example.exe' will be created.
@echo off

if not exist "build" (
    mkdir "build"
    cmake -S ./example -B "build" -G "Ninja" -DCMAKE_BUILD_TYPE=Debug
)

cmake --build "build"