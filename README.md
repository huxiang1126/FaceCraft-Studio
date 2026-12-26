# FaceCraft Studio（换脸工坊）

面向视频创作者的 **Apple Silicon（macOS）** 本地换脸工作台，基于 PySide6 与 ONNX Runtime / CoreML 构建。照片和视频都在本机处理，不上传。

*A local face-swap studio for video creators on Apple Silicon Macs: per-segment characters, click-to-assign faces, live camera, optional voice conversion. The interface is in Chinese.*

## 来源与致谢（Attribution）

本项目在交互架构、稳定性与创作者工作流上受到开源项目 **[hacksider/Deep-Live-Cam](https://github.com/hacksider/Deep-Live-Cam)** 的启发并兼容其模型权重，底层推理依赖开源人脸分析与修复模型生态（InsightFace `buffalo_l`、`inswapper_128_fp16`、`GPEN-BFR-512`、`GFPGAN-1024`）。

感谢上游开源社区与作者的贡献。本仓库仅包含独立编写的桌面应用与推理封装代码，**不包含任何模型权重文件**。各模型有各自的授权；InsightFace 的预训练模型官方声明仅供非商业研究，商用前请自行核实。

## 能做什么

1. **看得见的时间轴**：缩略图条上直接切段，每段换成不同的人，边界可以拖；一次导出。
2. **点脸指定**：画面里有好几个人时，点一下脸，指定这个人换成谁，或者保持原脸。整条片子跟住同一个人。
3. **多张参考照**：同一个人放 2–4 张不同角度的照片，转头更像。照片太小、太糊、不是同一个人会直接提示；iPhone 的 HEIC 可以直接用。
4. **先试看再导出**：任意位置试看 3 秒；空格播放原片，按住 X 看原片，左右对比、放大看脸。
5. **看图挑效果**：自然、精修、快速三种效果直接显示在当前这张脸上；「自然」把脸按两倍细度换，保留毛孔和发丝。
6. **角色和设置会记住**：保存在 `~/Library/Application Support/FaceCraft Studio`，只存在本机。
7. **连声音一起换（可选）**：在应用里直接录，或者选一段、几段录音，软件会检查录音好不好用。导出时人声换成这个声音，配乐和说话节奏保留，也可以先单独听 8 秒。
8. **实时摄像头**：找脸和换脸同时进行，并补回原画面的皮肤细节；「录一段」保存摄像头原片，停下后用高画质导出。摄像头画质和导出画质互不影响。

## 技术要点

- **稳**：关键点用前后几帧一起平滑，不拖影；检测偶尔漏一两帧时补上，不会闪回原脸；切镜时自动重新开始。
- **色彩正确**：解码、预览、导出走同一条 BT.709 路径，并写好色彩标签；iPhone HDR 会转成 SDR。
- **手机变帧率素材**：先转成恒定帧率再处理，声画不错位；60 帧素材可以减半导出。
- **不卡界面**：预览、读照片、导出、摄像头都在后台线程；解码检测、换脸、编码三条线同时跑。
- **Apple Silicon**：检测走 CPU，换脸和高清修复走 CoreML，导出用 `h264_videotoolbox`。

| 文件 | 内容 |
|---|---|
| `app.py` | 窗口和交互 |
| `engine.py` | 换脸、修复、整片渲染 |
| `fc_tracking.py` | 跟踪、平滑、切镜判断 |
| `fc_media.py` | 视频读写、色彩、帧率 |
| `fc_record.py` | 录目标声音的小窗口 |
| `packaging/mac/` | 生成 Mac 应用 |
| `fc_voice.py` / `voice_worker.py` | 变声：前者在应用里，后者在单独的环境里跑 |
| `fc_panels.py` / `fc_widgets.py` / `fc_theme.py` | 大块界面 / 小控件 / 外观 |
| `fc_workers.py` / `fc_store.py` | 后台线程 / 角色和设置的存储 |

逻辑测试（不加载模型）：`python -m unittest discover -s tests`

## 环境要求

- macOS（推荐 Apple Silicon M1/M2/M3/M4）
- Python 3.10+
- FFmpeg（`brew install ffmpeg`）

## 快速开始

### 1. 安装依赖

```bash
git clone https://github.com/huxiang1126/FaceCraft-Studio.git
cd FaceCraft-Studio
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. 准备模型文件

在项目根目录创建 `models/` 文件夹（或通过环境变量 `FACECRAFT_MODELS_DIR` 指定已有模型目录），下载并放入以下模型文件：

- **必选换脸模型**：[inswapper_128_fp16.onnx](https://huggingface.co/hacksider/deep-live-cam/blob/main/inswapper_128_fp16.onnx)
- **可选高清修复模型**：[gfpgan-1024.onnx](https://huggingface.co/hacksider/deep-live-cam/blob/main/gfpgan-1024.onnx) 或 `GPEN-BFR-512.onnx`

- **可选挡脸识别模型**：手、头发、衣服挡在脸前面时保留原样，不再被新脸盖住。用谷歌 MediaPipe 的 [selfie_multiclass_256x256.tflite](https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite)（约 16 MB，Apache-2.0），下载后转一次格式（需要 `onnx`，装 `insightface` 时已经带上）：

  ```bash
  python tools/convert_occlusion.py selfie_multiclass_256x256.tflite models/selfie_multiclass_256x256.onnx
  ```

  没有这个文件也能正常换脸。实时预览的「流畅」档为了帧数不使用它。

（`buffalo_l` 检测与特征提取模型会在首次运行时由 `insightface` 自动下载到 `~/.insightface/models/buffalo_l/`。）

### 3. 启动应用

```bash
python app.py
```

也可以做成一个双击就能开的 Mac 应用（需要 Xcode 命令行工具）。应用和这个文件夹相连，改代码不用重新做：

```bash
packaging/mac/build_app.sh "$(pwd)/venv/bin/python"   # 你运行 app.py 用的那个 Python，写完整路径
```

### 4. 变声（可选）

变声用单独的 Python 环境，不影响换脸。默认放在本项目旁边的 `FaceCraftVoice/`，也可以用环境变量 `FACECRAFT_VOICE_DIR` 指定：

```
FaceCraftVoice/
  venv/                 Python 3.11，安装 chatterbox-tts==0.1.7 和 demucs==4.1.0
  models/chatterbox/    s3gen.safetensors、conds.pt（Hugging Face: ResembleAI/chatterbox，MIT）
  models/demucs/        955717e8-8726e21a.th（Meta Demucs，MIT）
  samples/              自带的目标声音，菜单里可以直接选
```

没装这部分时，应用里不会出现变声选项。Chatterbox 会在生成的声音里加入听不见的水印。

## 合规与伦理声明

本项目仅供学习研究、个人创意视频制作与技术交流使用。使用者须遵守所在地法律法规，在使用他人肖像或声音前应获得合法授权，严禁用于欺诈、冒充、诽谤或任何违法违规用途。
