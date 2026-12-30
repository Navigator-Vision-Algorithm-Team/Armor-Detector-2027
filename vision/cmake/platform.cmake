# =====================================================================================
#  platform.cmake —— 本项目唯一的架构（x86_64 / aarch64）差异来源
#
#  约定：
#    * 除本文件外，任何 CMakeLists 与源码都不允许出现 CMAKE_SYSTEM_PROCESSOR 判断，
#      也不允许硬编码 lib/amd64、lib/arm64、3rd_part/openvino* 等与架构绑定的路径。
#      新增平台差异时，只改本文件，业务代码保持零改动。
#    * 交叉编译只需要指定工具链：
#        cmake -B build -DCMAKE_TOOLCHAIN_FILE=cmake/aarch64-linux-gnu.cmake
#      工具链文件把 CMAKE_SYSTEM_PROCESSOR 置为 aarch64，本文件随之整体切换。
#
#  对外提供：
#    SP_PROCESSOR           x86_64 / aarch64     归一化后的目标架构名（日志用）
#    SP_ARCH                amd64 / arm64        仓库内二进制目录名（相机 SDK 用）
#    SP_HIKROBOT_LIB_DIR    海康 MVS SDK 动态库目录
#    SP_MINDVISION_LIB_DIR  迈德威视 SDK 动态库目录
#    SP_OPENVINO_RUNTIME    项目内置 OpenVINO runtime 目录
#    SP_OPENVINO_BUNDLED    TRUE 表示链接并打包项目内置 OpenVINO（3rd_part/）
#    SP_OPENVINO_LIB_DIR    内置 OpenVINO 动态库目录（仅 BUNDLED 时有效）
# =====================================================================================

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _sp_proc)

if(_sp_proc MATCHES "^(x86_64|amd64|x64)$")
  set(SP_PROCESSOR "x86_64")
  set(SP_ARCH "amd64")
elseif(_sp_proc MATCHES "^(aarch64|arm64|armv8.*)$")
  set(SP_PROCESSOR "aarch64")
  set(SP_ARCH "arm64")
else()
  message(FATAL_ERROR
    "不支持的处理器架构：${CMAKE_SYSTEM_PROCESSOR}\n"
    "当前仅支持 x86_64 与 aarch64；交叉编译请使用 "
    "-DCMAKE_TOOLCHAIN_FILE=cmake/aarch64-linux-gnu.cmake")
endif()

message(STATUS "[platform] 目标架构 ${SP_PROCESSOR}（仓库内二进制目录 ${SP_ARCH}）")

# ---------- 相机 SDK：仓库同时提供 amd64 / arm64 两套动态库 ----------
set(SP_HIKROBOT_LIB_DIR "${CMAKE_SOURCE_DIR}/io/hikrobot/lib/${SP_ARCH}")
set(SP_MINDVISION_LIB_DIR "${CMAKE_SOURCE_DIR}/io/mindvision/lib/${SP_ARCH}")

foreach(_sdk_lib
    "${SP_HIKROBOT_LIB_DIR}/libMvCameraControl.so"
    "${SP_MINDVISION_LIB_DIR}/libMVSDK.so")
  if(NOT EXISTS "${_sdk_lib}")
    message(FATAL_ERROR "[platform] 缺少 ${SP_PROCESSOR} 版的相机 SDK 动态库：${_sdk_lib}")
  endif()
endforeach()

# 海康 SDK 的 USB3 传输层与图像处理库必须与 libMvCameraControl.so 同目录：
# SDK 内部按“自身所在目录”去加载它们，缺失时 MV_CC_EnumDevices 会直接返回
# MV_E_RESOURCE(0x80000006)，表现为“一台相机都枚举不到”。
# 这里在配置阶段就拦住，避免又打出一个跑不起来的包。
foreach(_hik_runtime
    libMvUsb3vTL.so libMediaProcess.so libMVRender.so libFormatConversion.so)
  if(NOT EXISTS "${SP_HIKROBOT_LIB_DIR}/${_hik_runtime}")
    message(FATAL_ERROR
      "[platform] 缺少海康 SDK 运行时库：${SP_HIKROBOT_LIB_DIR}/${_hik_runtime}\n"
      "海康 SDK 只从 libMvCameraControl.so 所在目录加载传输层/图像处理库，"
      "缺库会导致枚举返回 MV_E_RESOURCE(0x80000006)。\n"
      "请从对应架构的 MVS 安装包（lib/64，arm64 为 lib/aarch64）补齐后重试。")
  endif()
endforeach()
