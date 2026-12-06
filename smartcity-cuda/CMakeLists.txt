cmake_minimum_required(VERSION 3.18)
project(smartcity_cuda LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ON  = only the CPU parts (calibration tool + logic tests). Use this on macOS
#       or any machine without an NVIDIA GPU.
# OFF = full build with CUDA + TensorRT (Kaggle / Linux with NVIDIA GPU).
option(SC_TOOLS_ONLY "Build only CPU tools and tests (no CUDA/TensorRT)" OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio highgui)
message(STATUS "OpenCV ${OpenCV_VERSION}")

# ------------------------------------------------------------------ CPU core
add_library(sc_core STATIC
  src/core/config.cpp
  src/core/draw.cpp
  src/tracking/iou_tracker.cpp
  src/violations/red_light.cpp)
target_include_directories(sc_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${OpenCV_INCLUDE_DIRS})
target_link_libraries(sc_core PUBLIC ${OpenCV_LIBS})
target_compile_options(sc_core PRIVATE -Wall -Wextra)

# ------------------------------------------------------------------ video I/O
# GStreamer decodes / encodes the video (default). OpenCV's VideoCapture /
# VideoWriter stay available as a fallback: --backend opencv.
option(SC_WITH_GSTREAMER "Use GStreamer for video input/output" ON)

add_library(sc_video STATIC src/video/frame_io.cpp src/video/opencv_io.cpp)
target_include_directories(sc_video PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${OpenCV_INCLUDE_DIRS})
target_link_libraries(sc_video PUBLIC ${OpenCV_LIBS})
target_compile_options(sc_video PRIVATE -Wall -Wextra)
if(SC_WITH_GSTREAMER)
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(GST REQUIRED IMPORTED_TARGET gstreamer-1.0 gstreamer-app-1.0 gstreamer-video-1.0)
  message(STATUS "GStreamer ${GST_gstreamer-1.0_VERSION}")
  target_sources(sc_video PRIVATE src/video/gst_io.cpp)
  target_link_libraries(sc_video PRIVATE PkgConfig::GST)
  target_compile_definitions(sc_video PRIVATE SC_HAVE_GSTREAMER)
else()
  message(STATUS "SC_WITH_GSTREAMER=OFF: video I/O through OpenCV only")
endif()

add_executable(video_io_bench tools/video_io_bench.cpp)
target_link_libraries(video_io_bench PRIVATE sc_video)

add_executable(calibrate tools/calibrate.cpp)
target_link_libraries(calibrate PRIVATE sc_core)

add_executable(step1_playground examples/step1_playground.cpp)
target_link_libraries(step1_playground PRIVATE sc_core)

enable_testing()
add_executable(test_logic tests/test_logic.cpp)
target_link_libraries(test_logic PRIVATE sc_core)
add_test(NAME logic COMMAND test_logic)

if(SC_TOOLS_ONLY)
  message(STATUS "SC_TOOLS_ONLY=ON: skipping CUDA / TensorRT targets")
  return()
endif()

# ------------------------------------------------------------------ CUDA
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75)  # Tesla T4 (Kaggle). Override with -DCMAKE_CUDA_ARCHITECTURES=86 etc.
endif()
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
find_package(CUDAToolkit REQUIRED)

# ------------------------------------------------------------------ TensorRT
set(TENSORRT_ROOT "" CACHE PATH "TensorRT install root (optional, if not in system paths)")
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
  HINTS ${TENSORRT_ROOT}/include /usr/include/x86_64-linux-gnu /usr/include)
find_library(NVINFER_LIB nvinfer HINTS ${TENSORRT_ROOT}/lib /usr/lib/x86_64-linux-gnu)
find_library(NVONNXPARSER_LIB nvonnxparser HINTS ${TENSORRT_ROOT}/lib /usr/lib/x86_64-linux-gnu)
if(NOT TENSORRT_INCLUDE_DIR OR NOT NVINFER_LIB OR NOT NVONNXPARSER_LIB)
  message(FATAL_ERROR "TensorRT not found. Run scripts/setup_kaggle.sh or set -DTENSORRT_ROOT=...")
endif()
message(STATUS "TensorRT include: ${TENSORRT_INCLUDE_DIR}")

add_library(sc_gpu STATIC
  src/cuda/preprocess.cu
  src/cuda/postprocess.cu
  src/cuda/light_state.cu
  src/cuda/nv12.cu
  src/infer/trt_engine.cpp)
target_include_directories(sc_gpu PUBLIC ${TENSORRT_INCLUDE_DIR})
target_link_libraries(sc_gpu PUBLIC sc_core CUDA::cudart ${NVINFER_LIB} ${NVONNXPARSER_LIB})
target_compile_options(sc_gpu PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -lineinfo>)  # -lineinfo: source lines in Nsight Compute

add_executable(traffic_violation src/app/main.cpp)
target_link_libraries(traffic_violation PRIVATE sc_gpu sc_video)

# ------------------------------------------------------------------ NVDEC zero-copy (milestone 3)
# Needs the GStreamer CUDA library (libgstreamer-plugins-bad1.0-dev, GStreamer >= 1.22).
if(SC_WITH_GSTREAMER)
  pkg_check_modules(GSTCUDA IMPORTED_TARGET gstreamer-cuda-1.0)
endif()
if(GSTCUDA_FOUND)
  message(STATUS "GStreamer CUDA ${GSTCUDA_VERSION}: building NVDEC zero-copy input")
  add_library(sc_gpu_video STATIC src/video/gst_cuda_source.cpp)
  # Link only libgstcuda: its pkg-config line also adds -lGL -lGLESv2, which we do
  # not use and which fail to link on some systems (libGL: _glapi_tls_Current).
  find_library(GSTCUDA_LIB gstcuda-1.0 HINTS ${GSTCUDA_LIBRARY_DIRS})
  target_include_directories(sc_gpu_video PRIVATE ${GSTCUDA_INCLUDE_DIRS})
  target_link_libraries(sc_gpu_video PUBLIC sc_gpu sc_video
                        PRIVATE ${GSTCUDA_LIB} PkgConfig::GST)
  # (libcuda is loaded by GStreamer's CUDA library at run time: no CUDA::cuda_driver link)
  add_executable(step8_nvdec_zero_copy examples/step8_nvdec_zero_copy.cpp)
  target_link_libraries(step8_nvdec_zero_copy PRIVATE sc_gpu_video)
  # libgstcuda -> libgstgl -> libGL: GL symbols are resolved at run time, not by us.
  target_link_options(step8_nvdec_zero_copy PRIVATE -Wl,--allow-shlib-undefined)
  # The main app gets --backend gst-cuda.
  target_link_libraries(traffic_violation PRIVATE sc_gpu_video)
  target_compile_definitions(traffic_violation PRIVATE SC_HAVE_GST_CUDA)
  target_link_options(traffic_violation PRIVATE -Wl,--allow-shlib-undefined)
else()
  message(STATUS "gstreamer-cuda-1.0 not found: skipping NVDEC zero-copy "
                 "(apt install libgstreamer-plugins-bad1.0-dev)")
endif()

add_executable(bench_preprocess bench/bench_preprocess.cpp)
target_link_libraries(bench_preprocess PRIVATE sc_gpu)

# ------------------------------------------------------------------ learning steps 2-6
# (Step 1, step1_playground, is CPU-only and is built above.)
add_executable(step2_preprocess examples/step2_preprocess.cu)
add_executable(step3_streams    examples/step3_streams.cu)
add_executable(step4_light      examples/step4_light.cu)
add_executable(step5_tensorrt   examples/step5_tensorrt.cpp)
add_executable(step6_postprocess examples/step6_postprocess.cpp)
foreach(t step2_preprocess step3_streams step4_light step5_tensorrt step6_postprocess)
  target_link_libraries(${t} PRIVATE sc_gpu)
endforeach()
