# 设置cmake最低版本
cmake_minimum_required(VERSION 3.15)
# project命令用于指定cmake工程的名称
project(text)

# 查找OpenCV依赖包
find_package(OpenCV 4.5.0 REQUIRED)

# 设置ONNX Runtime路径（可以根据需要修改）
set(ONNXRUNTIME_HOME "/usr/local")
set(ONNXRUNTIME_INCLUDE_DIR ${ONNXRUNTIME_HOME}/include)
set(ONNXRUNTIME_LIB ${ONNXRUNTIME_HOME}/lib/libonnxruntime.so)
# 包含头文件目录
include_directories(
    ./
    ${OpenCV_INCLUDE_DIRS}
    ${ONNXRUNTIME_INCLUDE_DIR}
)
# 将.cpp/.c/.cc文件生成可执行文件
aux_source_directory(src SRC)
add_executable(text main.cpp ${SRC} )

# 为target连接库
target_link_libraries(text 
    ${OpenCV_LIBS}
    ${ONNXRUNTIME_LIB}
    ${openvino_LIBRARIES}
)

# 设置运行时库路径（可选，确保程序能找到ONNX Runtime库）
set_target_properties(text PROPERTIES
    BUILD_RPATH "${ONNXRUNTIME_HOME}/lib"
)