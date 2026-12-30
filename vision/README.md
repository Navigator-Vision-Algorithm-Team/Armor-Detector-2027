# RM Vision 2027 点阵装甲集成

源自 [RM_Vision_2027 的 42bbdb5](https://github.com/Navigator-Vision-Algorithm-Team/RM_Vision_2027/tree/42bbdb5e1f9f7203f207780f746e327568884986)，保留 [原 MIT 许可](LICENSE)。本目录为独立移植，构建不会向上游写入。历史说明存放在 docs/UPSTREAM_README.md，旧版 OpenVINO 和双灯条的部署说明已不适用。

## 从仓库根目录编译

Ubuntu 24.04 的依赖为 cmake、g++、libopencv-dev、libeigen3-dev、libfmt-dev、libspdlog-dev、libyaml-cpp-dev 和 nlohmann-json3-dev。默认只构建离线识别、几何解算及跟踪，无需相机 SDK 或 ROS 2。

```bash
cmake -S vision -B build/vision -DCMAKE_BUILD_TYPE=Release
cmake --build build/vision -j2
ctest --test-dir build/vision --output-on-failure
build/vision/armor_replay vision/configs/replay_720p.yaml input.mp4 > track.jsonl
```

回放按帧号和视频 FPS 构造时间轴，将图像统一到 1280 × 720。输出 observed 为当帧检测，model 为单车滤波器的三维估计及其重投影，forecast_100ms 为使用滤波器副本外推 100 ms 的板位。日志单独写入 stderr。无硬件指令输出。机器人按四块板建模，基地和前哨站只使用简化的数量与等角间距假设。

**尺度标定**　示例配置的 LED 中心跨度 102 × 90 mm 由 17 × 15 个间距、假设 6 mm 间距得到。它和底盘半径 0.20 m 都是调试初值。实车应测量灯边中心距并替换 armor_2027 下的字段，换入对应分辨率的标定内参、畸变和外参。示例数据不支持绝对距离精度声明。

## Linux 相机项目

额外安装 libusb-1.0-0-dev、git 和 Python 3。执行下列命令将从上游固定提交读取两套相机 SDK 到本目录。已安装相应 SDK 时也可以自行放在 io/hikrobot/lib 与 io/mindvision/lib 对应架构子目录。

```bash
python3 vision/fetch_camera_sdk.py
cmake -S vision -B build/robot -DSP_BUILD_ROBOT=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/robot -j2
cmake --install build/robot
```

保留 soldier、mt_standard、virtual_run、标定工具及多相机线程。ROS 2 相关包齐备才会编译 sentry_multithread 和调试入口。原来未启用的打符、UAV 和 MPC 保持停用，未复制旧 OpenVINO 运行库及对应模型。相机 SDK、串口、坐标系和下位机配置在上机前仍须按实车复核。

## 新检测接口

- [Detector](tasks/auto_aim/detector.cpp) 调用仓库根目录的 C++ CPU 轻量核心，直接接收带行步长的 BGR 图像。四角按左上、右上、右下、左下排列。局部 ROI 的角点、框和中心均还原到整帧坐标。
- 原有内部枚举与导航协议保留，屏上 7 号映射 sentry。1、3、4、7、基地、前哨站使用同一套点阵板几何参数。主相机和全向相机共享 PnP 双解校验。
- 跟踪按归一化图像中心排序，剔除无效位姿。航向角搜索改为粗搜与局部细搜。调试接口保留原频道名，输入图显示实际 ROI。
