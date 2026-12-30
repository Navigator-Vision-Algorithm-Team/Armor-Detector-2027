# RMU 2027 装甲板检测、分类与四角定位

2026 年 12 月 30 日 · 规则 V1.1.0 · 输入 1280 × 720 · 红蓝双方

**在 Core Ultra 7 上建议先试 `edge`，本次尚未在该处理器上实测。** 它只在 CPU 上运行，两个小网络的权重已编入 C++ 库。对这批视频，它比纯传统视觉更常同时检出多块同号板，且 95 分位延迟更低。若严格要求无学习权重，选择 `classical`。在配备 RTX 5090 的测试机上，`gpu` 的帧级结果最好。另训的 `yolo` 作为独立对照保留。

## 整车视觉工程

[Linux 集成与编译](vision/README.md) · [C++ 点阵检测入口](vision/tasks/auto_aim/detector.cpp) · [离线回放](vision/src/armor_replay.cpp) · [四板预测实验数据](results/chassis.json)

`vision/` 以 [RM_Vision_2027 固定版本](https://github.com/Navigator-Vision-Algorithm-Team/RM_Vision_2027/tree/42bbdb5e1f9f7203f207780f746e327568884986) 为基础，将步兵主相机、哨兵多相机和全向感知接到同一套 C++ CPU 轻量检测核心。保留上游的相机、标定、通信及 ROS 2 接口，默认构建不访问设备的离线回放程序。原仓库不需要任何改动。

![实测板、未观测板位置估计与 100 ms 预测](results/chassis.jpg)

图中绿色为检测且通过关联的板，蓝色虚线为模型估计，橙色十字表示 100 ms 后的预测中心。A–D 只用于同一跟踪段内的相对编号。右侧固定车心，左侧和下方坐标保留平移影响。此图使用第 7 节的离线单目建模器，实车 C++ 管线另有独立的 EKF 回放入口。

## 效果与下载

[Windows CPU 部署包](RMU2027_Edge_Win64.zip) · [边缘部署指南](EDGE_QUICKSTART.md) · [实拍测评](#4-实拍测评) · [官方演示素材](https://bbs.robomaster.com/wiki/20204847/2320889?source=7)

同一帧的检测对照。下图取自约 3 m 的平视序列。纯传统视觉检出一块蓝方 3 号板，PlateNet 融合版同时检出两块。黄点标记左上角，白点标记其余三角。

![同帧两块蓝方 3 号装甲板的检出差异](results/academic_31.jpg)

约 5 m 的小目标示例。两种方法均使用 1280 × 720 帧作为输入，放大图仅用于观察角点。

![CPU 轻量版和 PlateNet 在约 5 米距离识别红方 4 号装甲板](results/preview_02.jpg)

截图来自使用 RoboMaster 官方演示素材生成的队内研发与备赛对照视频。仓库提供生成脚本和测评记录，原始素材与成片请在本地使用。下载官方素材后将其解压为项目根目录下的 `新装甲板视频素材-无声音`，按第 6 节的命令生成以下文件。

| 输出文件 | 画面内容 |
|---|---|
| `RMU2027_Demo.mp4` | 1280 × 720，CPU 轻量版与 PlateNet 融合版 |
| `RMU2027_Academic.mp4` | 1920 × 1080，左侧原始 720p 图像，右侧纯传统视觉与 PlateNet 融合版 |
| `RMU2027_Academic_Music.mp4` | 学术版画面及原创纯器乐配乐 |

上表三段视频各 95 秒，60 fps，5,700 帧。每个原视频取 2.5 秒，前 25 秒为 5 m，接下来的 20 秒为 2 m，最后 50 秒为 3 m。每段演示包括 22 个训练来源和 16 个留出来源。窗口中心仅为展示做平滑，识别结果逐帧独立计算。图中出现“未检出”代表这一帧没有通过筛选的结果。片段时间见 [学术版逐帧记录](results/academic.json) 和 [第一版记录](results/demo.json)。

配乐为程序合成的原创器乐，96 BPM、4/4 拍、38 小节。电钢琴、木琴和拨弦配合贝斯及轻打击乐。AAC 双声道 48 kHz，实测约 −17.4 LUFS。封装时直接复制原画面，配乐前后视频流 SHA-256 一致。

## 1. 规则如何影响实现

| 官方依据 | 本项目采用的定义 |
|---|---|
| [高校系列赛机器人制作规范](https://bbs.robomaster.com/wiki/20204847/1969149?source=7) §2.1.4、S33、附录 3，印刷页 94–99 | 受击面采用点阵屏。对红蓝两方分别识别 1、3、4、7、基地和前哨站六类图案。 |
| 同一手册图 3-16，印刷页 64，及 S124 | 图纸区分外壳、倒角和有效检测区。有效检测区标有 111 × 96 mm 外包尺寸及 101、86 mm 直边尺寸。装甲板有安装倾角，图像中允许透视和斜切。 |
| [超级对抗赛规则](https://bbs.robomaster.com/wiki/20204847/1969149?source=7) 表 3-1、§5.2，印刷页 71–72 | 1 号重装，3、4 号步兵，7 号哨兵。自适应装甲规定圆形加固区域的中心与面积，相关信息经裁判链路传输。 |
| [高校联盟赛规则](https://bbs.robomaster.com/wiki/20204847/1969150?source=7) 3V3 表 3-1 | 3V3 地面阵容为 1、3、7 号。通用识别库保留 4 号，以覆盖超对及完整素材。 |

查阅的是 2026-12-30 V1.1.0。三份手册中未查到内部编号或发光边框必须跟随加固区域同步缩放的规定。不能依据画面中数字大小推算加固状态。对未来变化的兼容实验见第 5 节。

**角点约定**　用四条发光边的亮度中心线延长并求交，避开倒角。依次为左上、右上、右下、左下，原点在图像左上角，x 向右、y 向下，单位为浮点像素。这个定义可以在视频上复核。发光线与外壳、有效检测区之间的实物偏移尚未标定，不能将 111 × 96 mm 直接当作灯中心线实际间距。极斜视时可能有一条边被外壳挡住，应结合 `edge_support` 判断该角点可信度。

[超对规则原页](https://bbs.robomaster.com/wiki/20204847/1969149?source=7) · [联盟赛规则原页](https://bbs.robomaster.com/wiki/20204847/1969150?source=7) · [官方素材说明](https://bbs.robomaster.com/wiki/20204847/2320889?source=7)。官方说明限定演示素材用于战队研发与备赛参考，请将演示视频用于队内研发和备赛。

## 2. 快速运行

本机测试环境为 Windows x64、AMD Ryzen 9 9900X、GeForce RTX 5090、Python 3.12.10、NumPy 2.2.6、OpenCV 4.12、PyTorch 2.9.1+cu128、Ultralytics 8.3.228。CPU 路径无 CUDA 依赖。实测使用离线视频，未连接实车相机。以下命令从项目根目录运行。

### 在边缘电脑上

解压部署包，使用 64 位 Python 3.10 或更新版本。已附 Windows x64 AVX2/FMA 动态库。

```powershell
python -m pip install -r requirements.txt
python run.py 0 --mode edge --fps 120 --show
python run.py 0 --mode classical --show
```

`--fps` 向摄像头请求帧率，实际值取决于硬件和驱动。按 Q 或 Esc 退出。如果相机由厂商 SDK 驱动，请将 BGR8 图像直接交给下方 Python 或 C 接口。若要测检测器本身的上限，先读取一段实际相机视频到内存。

```powershell
python benchmark.py "camera_720p.mp4" --mode edge --count 3000 --out ultra7.json
```

### 在 NVIDIA 工作站上

在新环境中先按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/) 选择适合驱动的 CUDA 版本。以下 PowerShell 示例使用本次测试的 CUDA 12.8 版本，包含 YOLO 和训练脚本依赖。仅运行 PlateNet 可把 `requirements-dev.txt` 换成 `requirements-gpu.txt`。

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements-dev.txt
$src = (Get-ChildItem -LiteralPath "新装甲板视频素材-无声音" -Recurse -Filter *.mp4 | Sort-Object FullName | Select-Object -First 1).FullName
& $py run.py "$src" --mode edge --limit 600 --output results/edge.mp4 --jsonl results/edge.jsonl
& $py run.py "$src" --mode gpu --show
& $py run.py "$src" --mode yolo --show
& $py run.py "$src" --mode classical --show
```

还可将输入替换为一张图片，并用 `--output results/frame.png` 保存。命令行将视频或图片统一缩放为 1280 × 720，坐标对应缩放后的图像。相机和素材建议使用 16∶9。离线逐帧导出包含解码、缩放、绘制、编码等成本。

### 代码接入

```python
import cv2
from armor import make_detector

detector = make_detector("edge")
frame = cv2.imread("camera_720p.png")
for obj in detector(frame):
    print(obj.team, obj.label, obj.corners, obj.confidence)
    print(obj.center, obj.edge_support, obj.source)
```

每路相机各创建一个实例，循环内复用。输入为 H×W×3 的 `uint8` BGR 数组。输出列表允许同帧多板，未检出时为空。无跨帧补点逻辑。可选 JSONL 每行包含帧号及检测数组。

| 字段 | 含义 |
|---|---|
| `team`、`label` | `red` / `blue`，以及字符串 `1`、`3`、`4`、`7`、`base`、`outpost` |
| `corners`、`center` | 4×2 有序角点，Python 属性 center 为四角平均值 |
| `confidence` | 各方法自己的筛选分数，未做概率校准，不建议跨模型直接比较 |
| `edge_support` | 上、右、下、左四边的相对信号支持度，接近 0 表示缺少直接观测 |
| `source` | `edge`、`classical`、`full`、`fusion`、`yolo`、`scale`，标明结果来源 |

C++ 可直接链接 `core`。接口见 [core.h](armor/core.h)。`armor_detect` 接受 BGR 指针、宽高、每行字节数、输出缓冲区及容量、阈值。返回有效条数，负值表示输入错误。阵营 +1 为红，−1 为蓝。概率向量顺序为背景、1、3、4、7、基地、前哨站。示例使用 OpenCV 提供图像，核心库本身不链接 OpenCV。

```cpp
#include "armor/core.h"
#include <opencv2/core.hpp>

int process(const cv::Mat& bgr, Armor (&plates)[128]) {
    CV_Assert(bgr.type() == CV_8UC3);
    return armor_detect(bgr.data, bgr.cols, bgr.rows, int(bgr.step), plates, 128, 0.88f);
}
```

重编译使用 `python build.py` 和 `python build.py --bootstrap`，分别生成 `core` 及 `seed` 动态库。Windows 用 MinGW-w64，Linux 用 g++，Python 会选择 .dll 或 .so。另附 CMake，已在纯英文路径用 MinGW 编译验证。若 Windows 上的 CMake 4.2 在中文目录配置失败，可直接使用 build.py。尚未在 Linux 或 Ultra 7 上编译实测。

## 3. 四条识别流程

| 参数 | 检测、分类及角点细化 | 默认阈值 |
|---|---|---:|
| `classical` | 纯传统视觉。红蓝通道差和绿色抑制生成候选，按连通区域、四边拟合、交点、20×20 归一化及点阵模板相关性分类。缺少结果时增加形态学和凸包候选。使用不含学习权重的 seed 库。 | 0.48 |
| `edge` | CPU 混合算法。每两像素扫描一次，按稀疏行段合并区域。24×24 双通道小卷积网络预测角点和初始类别，再在原像素上迭代拟合灯边两次，结合 20×20 点阵分类器。 | 0.88 |
| `gpu` | 自研 PlateNet 全卷积网络。全帧多尺度特征融合，以 4 像素步长同时输出中心热图、阵营、六类图案、八个角点偏移量。FP16 和 CUDA Graph 推理期间 CPU 并行计算轻量版，两路通过中心距离、阵营、类别及边支持度融合。 | 0.88 |
| `yolo` | 单独训练的 YOLOv8n-Pose。6 类、4 个二维关键点，底部补 16 行到 1280 × 736。GPU 取高分候选，按中心距离抑制重复，读取红蓝色差并在 CPU 上细化边线。 | 0.44 |

`edge` 把权重编进 [core.dll](armor/core.dll)，约 388 KiB。纯传统视觉使用 [seed.dll](armor/seed.dll)，约 123 KiB。高算力版另需 [plate.pt](armor/plate.pt)，约 608 KiB。YOLO 权重 [yolov8n_rm.pt](armor/yolov8n_rm.pt) 约 6.0 MiB，保存为本项目可加载的 state_dict，需使用 [yolo.py](armor/yolo.py) 中相同的模型定义。Ultralytics 的开源和商业许可见[官方条款](https://www.ultralytics.com/license)。

两段演示所写的边缘方法不同。第一版 CPU 一栏使用 `edge`，学术版明确使用 `classical`。两段高算力栏都使用 `gpu`。YOLO 只参加独立测评。

## 4. 实拍测评

### 数据和口径

38 段原视频为 3840 × 2160 HEVC，约 60 或 120 fps，共 94,877 帧。以完整视频为单位划分 22 段训练来源及 16 段留出来源。训练阶段每隔 36 帧采样，共 1,522 张训练来源、1,133 张留出来源。弱标签来自目录中的阵营和编号，结合几何拟合、图案一致性筛选。运行时检测器不读取路径或视频标签。未把留出帧送进训练，但开发中查看过留出结果并调过阈值，因此以下属于本素材上的开发验证，仍缺独立赛场盲测。

完整评估逐帧解码 16 段留出视频并缩至 720p。每段素材对应同一阵营和编号。**帧级命中**表示这一帧至少检出一块与该标签相符的板。即使漏了另一块或同时有错误结果，该帧仍计入命中。熄屏、运动模糊和遮挡帧仍计入分母。**标签不符**按报告出的板逐个统计阵营或编号与目录不符的数量。若误检恰好与目录标签相同，该方法无法发现。没有全帧逐板人工真值，不能据此推导逐板召回率、精确率、mAP 或空场误报率。

| 方法 | 命中帧 / 40,544 | 帧级命中率 | 输出板数 | 标签不符 | 同帧至少两块标签相符 |
|---|---:|---:|---:|---:|---:|
| 纯传统视觉 | 40,038 | 98.75% | 41,626 | 169 | 1,419 |
| CPU 轻量版 | 40,418 | 99.69% | 56,304 | 27 | 15,859 |
| PlateNet 融合 | 40,451 | **99.77%** | 56,719 | **16** | 16,252 |
| YOLOv8n-Pose | 40,134 | 98.99% | 58,118 | 950 | 17,034 |

| 拍摄条件 | 帧数 | 纯传统 | CPU 轻量 | PlateNet 融合 | YOLO |
|---|---:|---:|---:|---:|---:|
| 15 mm，约 5 m 平视 | 10,920 | 96.05% | 99.48% | 99.78% | 96.88% |
| 24 mm，约 2 m 俯拍 | 13,116 | 99.96% | 100.00% | 100.00% | 100.00% |
| 24 mm，约 3 m 平视 | 16,508 | 99.58% | 99.58% | 99.58% | 99.58% |

远距离场景中，小板正视高度约 20 像素，偏航后可见宽度更小。纯传统视觉在一侧灯边缺失时较难同时定位两块板。1 和 7 在大角度下易混，CPU 版对这类狭窄候选采用更高阈值。YOLO 输出板最多，5 m 场景贡献了 717 个标签不符结果，当前配置下不优先选它。此结论仅针对本次权重和阈值。

### 角点核验

在 16 个留出视频各取两个时刻，放大图像手工读取每帧一块板的四条发光中心线交点，共 32 块、128 个点。参考图裁剪位置用全帧模型辅助选取，标注数值由放大网格读取。按正确类别、同阵营和中心距小于 10 像素关联，统计同序角点的欧氏距离。均值只覆盖匹配到的板，人工标注和原图模糊本身也有误差。

| 方法 | 匹配板数 | 点数 | 平均误差 px | P95 px |
|---|---:|---:|---:|---:|
| 纯传统视觉 | 29 / 32 | 116 | 0.718 | 1.447 |
| CPU 轻量版 | 32 / 32 | 128 | 0.752 | 1.479 |
| PlateNet 融合 | 32 / 32 | 128 | 0.757 | 1.479 |
| YOLOv8n-Pose | 32 / 32 | 128 | 0.800 | 1.513 |

传统视觉缺失 3 块，不能仅凭条件均值认定它精度最高。CPU 轻量版和 PlateNet 的角点差异远小于一个像素，主要差别在检出覆盖。

### 单帧性能

在本机对 160 张预解码 BGR 帧循环运行。每种方法预热 64 次，计时 3,000 次，batch 为 1。包含候选提取、分类、边线细化和 Python 结果构造，GPU 还包含输入传输和结果回读。不计相机、视频解码、缩放、绘制、存盘和显示。下表为独立基准，连续解码时的延迟另存于逐视频结果。

| 方法 | 均值 ms | 中位 ms | P95 ms | 平均耗时折算 FPS |
|---|---:|---:|---:|---:|
| 纯传统视觉 | 0.425 | 0.298 | 1.969 | 2,354 |
| CPU 轻量版 | **0.351** | 0.339 | **0.475** | **2,845** |
| PlateNet 融合 | 0.787 | 0.741 | 1.059 | 1,271 |
| YOLOv8n-Pose | 1.598 | 1.571 | 1.955 | 626 |

**实机建议**　先用 `edge` 在 Ultra 7 上测试，保持输入 1280 × 720。关闭录像和绘制测检测延迟，再打开相机统计采集到业务端拿到角点的总时延、排队和掉帧。120 fps 对应每帧 8.33 ms，240 fps 对应 4.17 ms。检查持续运行后的 P95、功耗限制和温度。现有 FPS 仅为 9900X / RTX 5090 上检测器的换算值。

[完整逐视频统计及异常帧](results/all_video.json) · [独立测速原始结果](results/all_benchmark.json) · [抽帧复核](results/sample_eval.json) · [人工角点](tests/corners.json) · [视频索引](tests/videos.json)

## 5. 缩放适配

实际距离变化由候选尺度、局部归一化和全帧多尺度特征处理。针对只缩放内部图案的假设，另提供 `--adaptive`。此选项在 `edge` 和 `gpu` 上增加颜色差分、闭运算、四边形候选和模板尺度搜索，优先保留高相关的形状。纯传统视觉也能扩大模板库。YOLO 对照未使用这一后处理。

```powershell
python run.py 0 --mode edge --adaptive --show
python benchmark.py "camera_720p.mp4" --mode edge --adaptive
```

- **整板大小**。对 32 张标注图像在目标附近做尺度变换。两版默认在 0.8、1、1.5、2、3 倍均为 32/32。缩至 0.6 倍时均为 29/32，打开自适应为 30/32。
- **内部图案大小**。固定发光外框、只改变内部图案，测试 0.60、0.70、0.80、0.90、1.00、1.08 倍。六类、两色、四档高度和三档斜切，每档 144 张，共 864 张。判定要求阵营和类别正确，中心误差小于参考板高的 22%。合成器与模板库共用点阵定义，背景简单，结果只能作为程序回归测试。
- **实际收益与代价**。内部缩放合成测试中，CPU 从 290/864 提高到 852/864，PlateNet 从 511/864 提高到 860/864。单帧耗时均值分别升至 1.62 和 1.96 ms。在 1,133 张实拍抽帧中，两版各多命中 1 帧，平均角点误差分别变为 0.779 和 0.786 px。当前素材优先使用默认模式。
- **未验证部分**。没有基地、前哨站或运行时动态缩小编号的实拍样本。两种建筑图案由附录点阵重绘，并通过合成数据训练。不能把实拍四个编号的结果外推给建筑类或未知灯效。

[默认缩放数据](results/stress_baseline.json) · [自适应缩放数据](results/stress.json) · [自适应实拍抽帧](results/adaptive_sample.json) · [自适应性能](results/adaptive_benchmark.json)

## 6. 复现与维护

### 运行测试

下列命令针对官方原始目录结构。训练、全视频解码与重新制作视频的环境另需 FFmpeg，带 CUDA 解码、scale_cuda 和 h264_nvenc 支持。视频排版脚本读取 Windows 字体目录。仅使用 CPU 检测和摄像头不需要这些组件。

```powershell
$py = ".\.venv\Scripts\python.exe"
$root = "新装甲板视频素材-无声音"
& $py -m unittest discover -s tests -v
& $py -m tools.sample $root --gpu
& $py -m tools.evaluate --source $root --mode all --out results/retest_video.json
& $py -m tools.evaluate --mode all --out results/retest_sample.json
& $py benchmark.py .work/frames --mode all --count 3000 --out results/retest_speed.json
& $py -m tools.stress --baseline
& $py -m tools.stress
```

直接使用 `--source` 可对原视频逐帧测评。抽帧工具默认每 36 帧保留一张 PNG，省略 `--gpu` 可在 CPU 上缩放。两种缩放和色彩转换实现会带来细小差异。本次连续评估使用 FFmpeg 硬解及双线性缩放，通用 `run.py` 对 4K 输入使用 OpenCV 区域缩放。缓存位于 `.work`，只运行检测器不依赖缓存。更换原始素材、排序、抽帧间隔后需要更新相应的划分和标注索引。

视频索引从 0 开始。留出序列为 `0, 2, 6, 8, 11, 13, 14, 16, 20, 22, 24, 27, 29, 31, 33, 37`。文件键 `11_069` 表示索引 11 的第 69 个抽帧间隔，对应原始帧号 2484。演示视频画面上的序号从 1 开始。

### 训练链路

随附权重可直接推理。重新训练会覆盖同名权重，建议在项目副本中进行。先执行抽帧命令。以下给出算法复现实验的顺序，重新提取伪标签和 GPU 非确定性可能导致具体数字略有区别。

```powershell
& $py build.py --bootstrap
& $py -m tools.data
& $py -m tools.prepare
& $py -m tools.train_dense
& $py -m tools.crops
& $py -m tools.train_pose
& $py -m tools.train_edge
& $py build.py
& $py -m tools.train_yolo
```

1. `tools.data` 用无学习权重版本提取候选。目录只提供弱标签，颜色、点阵相关性、边框对比度等约束剔除不可靠样本。
2. `tools.prepare` 生成 112 × 112 局部图像及角点。初次训练包含 3,867 个实拍正负样本和 4,200 个合成样本。合成涵盖发光强度、离散灯点、模糊、斜切及远侧遮挡。
3. `tools.train_dense` 训练 PlateNet，共 3,200 步，使用中心热图、角点偏移、阵营与图案分类损失。`tools.crops` 在训练来源中筛选高置信预测，辅助训练轻量网络。
4. `tools.train_pose` 训练 24 × 24 候选网络并导出 [pose.h](armor/pose.h)。`tools.train_edge` 训练 400→64→32→7 的小分类器，导出 [weights.h](armor/weights.h)。重编译后生效。
5. `tools.train_yolo` 从 YOLOv8n-Pose 架构初始化，使用相同来源的局部数据拼成 256 × 256 训练图，2,600 步，类别数 6，关键点形状为 [4, 2]。没有用 YOLO 替代 PlateNet。

### 重制视频

```powershell
& $py -m tools.demo $root
& $py -m tools.academic $root
& $py -m tools.music
```

以上命令会重写各自输出。画面由每帧的模型输出绘制。演示剪辑使用统一的时间选择规则，不代表每个场景的最佳帧。正式数字以完整留出视频测评为准。

### 现场验证优先项

1. 在实际 720p 相机上采集近、中、远距离，以及不同曝光、增益、白平衡下的样本。检查发光线是否饱和、压缩后是否分离。
2. 补充同帧多车、异色背景、反光、长时间熄屏、基地和前哨站。按整场或场馆独立划分，人工标全每帧可见板，统计逐板漏检、误检及按板宽分组的角点误差。
3. 使用实物测量发光边中心线的间距并核对镜头畸变。当前库提供图像平面识别及关键点，未将虚拟角点转换为实物外壳尺寸。


## 7. 全车四板建模与 100 ms 预测

提供两条可分别验证的路径。

1. **Linux C++ 实车工程**。主相机、全向感知与离线工具复用 [点阵检测核心](armor/core.cpp) 和 [PnP 解算](vision/tasks/auto_aim/pnp.cpp)。输入为同序四角和实测标定，检查平面双解、正深度及重投影误差。[回放工具](vision/src/armor_replay.cpp) 在已关联的单目标上使用原工程的 11 维 EKF，用跟踪状态副本外推 100 ms，逐帧导出 `observed`、`model` 和 `forecast_100ms`。离线工具不发送串口指令。
2. **演示视频与单目几何实验**。官方素材没有每段配套的实测内参和 IMU 数据，因此 [离线实验](armor/chassis.py) 通过 CPU 轻量检测结果进行单车几何拟合。按 90° 排列建立四个相对槽位，用可见板四角、边线支持度和上一帧状态约束车心、投影尺度、角度、半径及两组对向板高差。若连续缺测超过 150 ms 就清空状态。演示中的三维比例和俯视车体仅为示意。

从根目录在已安装开发依赖的 Windows 环境中运行。原始视频按官方目录解压，使用支持 CUDA 解码和 NVENC 编码的 FFmpeg。

```powershell
$py = ".\.venv\Scripts\python.exe"
$root = "新装甲板视频素材-无声音"
& $py -m tools.chassis_eval $root
& $py -m tools.chassis_demo $root
```

生成 `RMU2027_Chassis.mp4`，时长 60 秒，1920 × 1080，60 fps。先按第 6 节制作学术配乐版后，给最后一条命令追加 `--music` 可复用本地原创配乐。逐帧轨迹保存到 `.work/trace_*.json`，视频与轨迹留在本地。

### 实验结果和限制

8 段 7.5 秒视频共 3,600 帧，其中 3,564 帧有至少一块观测通过关联，1,456 帧有两块。计入短时外推后共 3,599 帧有模型输出。对 6 帧之后可再次关联的板位比较预测图像中心与后续检测中心，共有 4,862 对。下表两种方法使用同一批匹配。

| 100 ms 后的中心位置 | 中位偏差 | P95 偏差 |
|---|---:|---:|
| 保持原来的模型中心 | 23.45 px | 47.92 px |
| 按当前运动状态外推 | 3.83 px | 16.38 px |

以上是离线几何实验的时序对照。基准为后续图像中模型关联到的检测中心，未独立标注实际物理板编号，对后续不可见的板没有误差真值。演示片段中包含训练来源和留出来源，不能由此声称实际比赛的隐藏板精度、绝对距离精度或 C++ EKF 实车精度。相机内参、灯边中心距、底盘半径和相邻板高差均应在实车上校验。
