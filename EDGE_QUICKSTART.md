# RMU 2027 · Windows x64 CPU 部署

在解压目录打开 PowerShell，使用 64 位 Python 3.10 或更新版本。需 AVX2、FMA，已附 C++ 动态库。

```powershell
python -m pip install -r requirements.txt
python run.py 0 --mode edge --show
python run.py 0 --mode classical --show
python benchmark.py "camera_720p.mp4" --mode edge --count 3000 --out ultra7.json
```

`edge` 使用候选小网络和几何精修。`classical` 仅用传统视觉。可加 `--adaptive` 扩大图案缩放搜索，需额外耗时。相机参数为设备序号，亦可传入图片或视频路径，用 `--output annotated.mp4 --jsonl frames.jsonl` 导出标注视频和逐帧数据。按 Q 或 Esc 退出。

摄像头驱动或 SDK 可用 Python 接口 `from armor import make_detector`，先创建 `det = make_detector("edge")`，循环传入 `det(frame)`，frame 为 1280×720、BGR、uint8 数组。返回红蓝方、编号或图案、浮点角点和支持度。角点按左上、右上、右下、左下排列，使用四条发光中心线的交点。图案包括 1、3、4、7、基地和前哨站，后两类未做实拍验证。

C++ 可调用 armor/core.h 的 armor_detect。重编译时使用 g++ 和 `python build.py`、`python build.py --bootstrap`。纯传统模式需要 seed.dll，轻量模式需要 core.dll。此包只包含 CPU 路径，完整工作区另有 GPU 模式和评估文档。
