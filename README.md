# vision-servo-tracker

[![Checks](https://github.com/huhuhujjj/vision-servo-tracker/actions/workflows/checks.yml/badge.svg)](https://github.com/huhuhujjj/vision-servo-tracker/actions/workflows/checks.yml)

基于 Logitech C922、YOLO26n 和 ByteTrack 的目标检测与点选跟踪原型。主机端输出选定目标相对画面中心的偏差，供后续双轴舵机控制使用。

## 当前进度

| 部分 | 状态 |
| --- | --- |
| Windows 摄像头采集、GPU 检测、目标编号 | 已用真实 C922 画面验证 |
| 树莓派 C922 → Wi-Fi / SSH视频转发 → 主机 GPU 检测 | 已通过30帧实时取流验证，并打开实时识别窗口 |
| 点选、解除锁定、慢速移动跟踪、LOST 后不自动换目标 | 已进行实机操作验证 |
| 偏差计算、类别变化处理、过期点击拒绝 | 有逻辑测试 |
| 树莓派 CPU / NCNN 部署与浏览器预览 | 已部署：416 输入 NCNN 模型，实时摄像头约 18 帧/秒；需主动散热，网页点选尚未在树莓派上验证 |
| PCA9685 与两台 MG996R 的独立供电、I²C 通信、单轴短时动作 | 两轴 1450–1550 µs 短时测试通过；现场观察镜头与画面随两轴移动 |
| WASD 手动控制云台 | 2026-11-29 实机确认四个方向正确 |
| 继电器发射控制（喷空气） | 软件已实现，GPIO17 电平切换已实机确认；带载动作尚未确认 |
| Xbox 兼容手柄控制 | 已实现，模拟测试通过；真实手柄已能读取，尚未用它驱动舵机 |
| 视觉偏差驱动云台、闭环跟随 | 点选跟随与自动追人已实现；做过实机试用和调整，最后一版（框中心、变速）尚未实机验收 |

模型采用 Ultralytics 官方 COCO 预训练权重，没有进行模型训练、微调或无人机视角验证。快速移动、遮挡、手机转动后的类别变化和目标重新入画仍需测试。

## 实物进展

以下照片记录了双轴云台、树莓派与 C922，以及 PCA9685 控制板的装配和联调状态。[查看详细测试记录](docs/progress.md)。

| 双轴云台 | 树莓派与 C922 | PCA9685 与舵机 |
| --- | --- | --- |
| <img src="docs/images/dual-axis-gimbal.jpg" alt="双轴云台侧面" width="220"> | <img src="docs/images/raspberry-pi-c922.jpg" alt="树莓派 5 与 C922" width="220"> | <img src="docs/images/pca9685-servos.jpg" alt="PCA9685 控制板与舵机接线" width="220"> |

上方舵机控制俯仰，下方舵机控制水平转动；两轴短时动作均已带动 C922 镜头与画面。C922 画面经树莓派通过 Wi-Fi 转发到主机，已用于实时识别。机械行程、持续供电负载和视觉闭环跟随仍需验证。

## Windows 运行

需要 Python 3.11 或更新版本。主机已验证的组合为 Python 3.14、PyTorch 2.11.0、CUDA 12.8、Ultralytics 8.4.213；其他组合需自行验证。

在仓库根目录的 PowerShell 中创建环境：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

按 [PyTorch 官方说明](https://pytorch.org/get-started/locally/)先安装适合显卡的 PyTorch。下面是已验证主机使用的版本：

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -e ".[desktop]"
.\.venv\Scripts\python.exe -m vision_servo_tracker.models
.\.venv\Scripts\python.exe -m vision_servo_tracker.desktop
```

也可以双击 `scripts/run_windows.cmd`。不需要修改 PowerShell 执行策略。模型下载工具会将权重放到 `models/yolo26n.pt`；已有文件会保留。

仅有 CPU 时，先从 PyTorch 的 CPU 仓库安装对应版本，再使用 `--device cpu`。不保证 CPU 下的帧率。

```powershell
.\.venv\Scripts\python.exe -m vision_servo_tracker.desktop --device cpu --imgsz 640
```

### 操作

- 鼠标点击带编号的检测框：选择目标。多个框重叠时取较小的框，便于选择人物手里的手机。
- 空格：在尚未锁定时选择最靠近画面中心的目标。
- `R`：解除锁定。
- `Q`：退出并释放摄像头。

默认参数为摄像头索引0、输入尺寸960、检测入口阈值0.1、镜像开启。需要时可调整：

```powershell
.\.venv\Scripts\python.exe -m vision_servo_tracker.desktop --camera 1 --target-class person --imgsz 640 --no-mirror
```

目标丢失时保留所选 ID 和类别、清空位置，不自动切换到其他编号。相同 ID 和类别重新出现可恢复输出，但 ByteTrack ID 是临时编号，不保证遮挡或出画后的物理身份一致。

### 偏差约定

设检测框中心为 `(cx, cy)`，画面尺寸为 `(width, height)`：

```text
dx = cx - width / 2        # 向右为正
dy = height / 2 - cy       # 向上为正
x  = dx / (width / 2)
y  = dy / (height / 2)
```

镜像在检测前完成，点击、检测框和偏差始终使用同一张显示图像。舵机方向必须另行标定，不能直接把像素偏差当成角度。

运行摘要保存在 `runs/`，包含帧数、临时 ID、类别计数和目标状态，不保存视频。跨帧检测次数不是独立目标数量，处理帧数也不能代表检测准确率。

## 树莓派采集、电脑识别

摄像头接树莓派，由 ustreamer 输出 HTTP MJPEG；电脑读取视频并使用本机GPU检测。树莓派无需为此安装YOLO。

1. 树莓派以1280×720、MJPEG、15FPS启动取流服务，只监听本机：

   ```bash
   ustreamer --device=/dev/video0 --format=MJPEG --resolution=1280x720 --desired-fps=15 --host=127.0.0.1 --port=8080
   ```

   若系统已有 ffmpeg 但没有 ustreamer，可临时使用：

   ```bash
   while true; do
     ffmpeg -hide_banner -loglevel error -f v4l2 -input_format mjpeg -video_size 1280x720 -framerate 15 -i /dev/video0 -c:v copy -f mpjpeg -listen 1 http://127.0.0.1:8080/stream
     sleep 1
   done
   ```

   此模式一次只服务一个客户端；电脑端断开后，循环会重新等待连接。

2. 电脑建立SSH转发，替换用户名和地址，保持终端打开：

   ```powershell
   ssh -N -L 127.0.0.1:8080:127.0.0.1:8080 YOUR_USER@PI_ADDRESS
   ```

3. 在仓库根目录运行识别，或双击 `scripts/run_network.cmd`：

   ```powershell
   .\.venv\Scripts\python.exe -m vision_servo_tracker.desktop --source http://127.0.0.1:8080/stream
   ```

`--source`与`--camera`互斥。网络读取线程持续解包MJPEG，仅保留最新帧；推理变慢时不积压已接收的旧帧。三秒未收到新图像或连接失败时，窗口显示`STREAM OFFLINE`并清空偏差；自动重连后重置跟踪器并解除选择，需要重新点选目标。

首次30帧实时取流检查产生了跟踪编号，后续窗口已显示真实场景与检测框。该结果验证采集、传输和推理链路，不代表检测准确率、目标锁定稳定率或端到端延迟已经验收。画面质量、镜头朝向与Wi-Fi状况仍影响实际表现。

按`Q`关闭识别窗口，只结束电脑识别；树莓派取流程序与SSH转发需分别停止。

## 手动控制云台（WASD）

2026-11-29 实机确认 W/A/S/D 四个方向正确。扩大行程、断网停机时间和画面延迟尚未验收。

窗口显示树莓派摄像头画面，按住按键或界面上的 WASD 按钮移动云台。需要 SSH 密钥登录，树莓派用户在 `i2c` 组内，摄像头取流服务按上一节启动。取流服务只接受一个客户端，先关闭识别窗口。

```powershell
.\scripts\run_manual.cmd --host YOUR_USER@PI_ADDRESS --identity PATH_TO_KEY
```

程序会把 `servo.py` 上传到树莓派的 `~/vision-servo-manual/`，并在同一条 SSH 连接上转发视频端口。

| 按键 | 作用 |
| --- | --- |
| Enter | 启用舵机。首次启用两轴立即转到 1500 µs |
| 按住 W / S 或 ↑ / ↓ | 上仰 / 下俯 |
| 按住 A / D 或 ← / → | 左转 / 右转（从镜头后方看） |
| 空格 / 发射按钮 | 继电器通电 0.5 秒（见下） |
| Esc | 关闭舵机输出并断开继电器 |
| Q | 退出 |

也可以用 Xbox 兼容手柄（Windows XInput，不需要额外安装）。窗口在前台时才响应，B 键停止除外。

| 手柄 | 作用 |
| --- | --- |
| 左摇杆 | 移动，推得越多越快，推到底为 `--speed` |
| 十字键 | 同 WASD，按住从慢到快 |
| A / B | 启用舵机 / 关闭输出 |
| X / Y | 自动追人 / 点选跟随 |
| View | 解除目标 |

推摇杆或十字键会退出自动跟随。加 `--no-gamepad` 不读取手柄。

### 识别、点选与自动跟随（闭环待实机验收）

同一窗口默认加载 `models/yolo26n.pt`（需要 `.[desktop]` 依赖，`--model` 指定其他位置），画出带编号的检测框。点击框选择目标，`R` 解除。画面不做镜像。只需手动控制时加 `--no-vision`。

启用舵机并选中目标后，按 `F` 开启自动跟随，再按一次关闭。默认关闭。偏差超过画面半宽或半高的3%才移动（`--follow-deadzone`，来回摆动时调大），变速转向：离中心越远越快，靠近时放慢，左右上限为 `--speed`，俯仰为其一半。手动按住时从25%的速度起步，约1秒升到 `--speed`。自动运动限制在开启位置两侧 `--follow-range`（默认300 µs）以内；`--follow-pan-range` 单独设置左右范围，设为2000时左右只受舵机限位约束，注意线缆缠绕和堵转。

| 情况 | 处理 |
| --- | --- |
| 目标暂时丢失 | 立即停住；持续1秒则关闭输出并退出跟随 |
| 改选或解除目标、视频中断或重连 | 关闭输出并退出跟随 |
| 画面超过0.3秒未更新 | 停住，超过0.7秒按中断处理 |
| 按 WASD、窗口失去焦点 | 退出跟随，保持当前位置 |
| Esc、退出程序 | 关闭输出 |

点选跟随不会自动改选其他目标。关闭输出后需要重新启用舵机并开启跟随。

**自动追人（`G`）** 不需要点选：从置信度不低于0.5、连续出现3帧的人里选框最大的一个，瞄准框的正中心。它与点选跟随的区别：目标丢失时停住但保持输出，1秒后可改选其他人；连续30秒没有人才关闭输出。点其他人的框可换人，`R` 重新选人。手动接管、失去焦点、断流和停止键的处理与上表相同，活动范围固定在开启位置两侧。人数多时可能换到别人身上，它不做身份识别。

### 发射控制（继电器，尚未带负载验收）

继电器模块（高电平触发档）接树莓派：DC+ 到物理 2 脚，DC− 到 9 脚，IN 到 11 脚（GPIO17）。负载用独立电源，经 COM 与 NO 串联，并加续流二极管。本功能用于只喷空气的装置，不装弹丸，也不用于弹丸发射器。

按空格或点“发射”通电 0.5 秒，两次之间至少间隔 1 秒。以下情况不发射，已在通电的立即断开：舵机未启用、画面中断或超过 0.3 秒未更新、自动跟随中、窗口失去焦点。画面里检测到人时只显示提示，不阻止发射。

树莓派端在 0.5 秒后断开，连接中断 0.5 秒也会断开，另有独立进程兜底。树莓派死机时无法保证断开，需能直接切断负载电源。跳线若在低电平档，逻辑会反过来，接负载前先确认。

### 停止与限位

松键后保持当前位置。画面中断超过0.7秒时按键无效；窗口失去焦点时停止移动。树莓派超过0.5秒收不到命令会关闭输出，需要重新启用。关闭输出后舵机可能松动，俯仰轴注意下坠。

手控程序按水平舵机接 11 通道、俯仰舵机接 15 通道输出。15 通道的单脉冲测试已带动镜头：脉宽增大时镜头向下（早期记录为 8 通道、脉宽增大向上）。

默认限位为已动作过的1450–1550 µs。扩大行程用 `--pan-min`、`--pan-max`、`--tilt-min`、`--tilt-max`，每次放宽约50并观察是否顶住结构；程序上限为500–2500，这个范围可能超出舵机或结构的实际行程，顶住时先按反方向退回；按 Esc 停止后不要直接重新启用（会回到停止前的脉宽），应退出重开。`--speed` 为移动速度，默认80 µs/s。

程序被 `kill -9` 或树莓派卡死时，PCA9685 会保持最后的脉宽，需要断开舵机电源。

不接硬件时可用 `--simulate` 在本机模拟舵机。

## 树莓派部署（待实机验收）

如果树莓派只负责采集、由电脑运行模型，可先使用下面的网络取流方案；本节的树莓派独立推理是另一种部署方式。

目标平台为 Raspberry Pi 5、64位 Raspberry Pi OS、C922 USB 摄像头。先确认系统和存储卡能够稳定读写，再安装依赖。

把仓库源文件放到树莓派后，在仓库根目录执行：

```bash
bash scripts/setup_pi.sh
.venv/bin/python -m vision_servo_tracker.web
```

脚本会安装系统依赖、CPU 版 PyTorch 和 NCNN，然后将模型导出为416输入尺寸。首次安装需要联网，NCNN 导出可能较慢。CPU 约束用于避免 ARM64 默认依赖下载不需要的 CUDA 组件。导出失败时脚本停止；成功导出不等于摄像头和网页链路已经验收。

服务只监听树莓派的 `127.0.0.1:8081`。在电脑另开终端，替换用户名与地址后建立转发：

```powershell
ssh -N -L 127.0.0.1:8081:127.0.0.1:8081 YOUR_USER@PI_ADDRESS
```

保持该窗口打开，浏览器访问 <http://127.0.0.1:8081/>。在运行网页服务的树莓派终端按 `Ctrl+C` 停止识别；只关闭网页不会结束推理。

网页点击附带实际显示帧编号，超过3秒或已从缓存移除的帧不能用于选择。摄像头故障或画面超过3秒未更新时，状态清空偏差并显示离线。相机读取线程只保留最新帧，避免 CPU 推理积压。

其他摄像头节点或模型尺寸可通过参数设置：

```bash
.venv/bin/python -m vision_servo_tracker.web --camera /dev/video0 --model models/yolo26n_ncnn_model --imgsz 416
```

NCNN 的推理尺寸必须与导出尺寸一致。将416改为640前，先用 `vision-export-ncnn --imgsz 640` 重新导出。更大的输入可能有利于小目标检测，但需要实测速度和漏检情况。

## 测试

核心逻辑与网页协议测试只用 Python 标准库，不打开摄像头、不下载模型：

只查看代码或运行这些测试时，直接安装基础包即可，不需要安装 PyTorch、OpenCV 或下载权重：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

开发时也可不安装包，直接从源码测试：

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

它们覆盖重叠框点选、目标丢失、类别变化、偏差方向、离线清空、帧过期、HTTP 控制请求，以及运动计划的限步长和停止条件。测试通过不能代替树莓派部署和舵机联调。

每次推送和提交 Pull Request 后，GitHub Actions 会在 Windows、Linux 的 Python 3.13 环境检查安装和核心测试；Linux 任务还检查安装脚本的 Bash 语法及网页脚本的 JavaScript 语法。流程不打开摄像头、不安装推理依赖、不发布模型。

后续验收项目见 [开发计划](docs/roadmap.md)。提交问题时可使用仓库中的故障报告模板，附上运行平台、复现步骤和报错即可，不需要提供摄像头画面或密码。

## 目录

```text
src/vision_servo_tracker/
  desktop.py           主机摄像头窗口
  manual.py            主机云台控制窗口：识别点选、WASD 手动、自动跟随
  vision.py            视频读取与检测线程
  follow.py            目标偏差到两轴速度
  servo.py             树莓派舵机接收端，限位与超时关断
  target_lock.py       目标选择、状态和中心偏差
  motion.py            校准后才可启用的限幅运动计划；不直接输出 PWM
  web.py               树莓派推理线程与 HTTP 服务
  models.py            官方预训练权重下载
  export.py            NCNN 导出入口
  static/              网页预览和远程点选
scripts/               Windows 启动和树莓派安装
tests/                 目标逻辑与网页协议测试
docs/architecture.md   数据流、状态约定与硬件联调计划
```

第三方来源见 [THIRD_PARTY.md](THIRD_PARTY.md)。权重、虚拟环境、日志、摄像头画面和个人设备配置不随仓库分发。
