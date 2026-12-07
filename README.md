# 二维检测框单目测距与 ROS 坐标转换

仅凭单目摄像头与 YOLO 二维检测框，完成**目标测距 → 相机坐标 → 机体坐标 → ROS 世界坐标**的完整数学推导、标定流程、误差分析与可运行参考实现。

> **核心链路示例**（教学复算参数，完整算例见 [docs/coordinate-transforms.md](docs/coordinate-transforms.md#worked-example)）：

```mermaid
flowchart LR
    A["YOLO 检测框<br/>(340,150)–(540,450)<br/>h=300px, H=1m, fy=600px"] -->|"D = fy·H/h"| B["光轴深度<br/>D = 2.000 m<br/>(斜距 r = 2.049 m)"]
    B -->|"中心 (440,300) + 内参"| C["相机光学坐标<br/>(0.4, 0.2, 2.0)<br/>camera_optical_frame"]
    C -->|"安装外参 Rbc, tbc"| D["机体坐标<br/>(2.1, -0.4, -0.16)<br/>base_link"]
    D -->|"四元数位姿 Rwb, twb"| E["世界坐标<br/>(1.4, 4.1, 1.34)<br/>world"]
```

---

## 仓库结构与导航

| 文件 | 说明 |
|---|---|
| `README.md` | 本文：符号定义、两种单目测距方法、标定与误差分析、三维转换概览 |
| [docs/coordinate-transforms.md](docs/coordinate-transforms.md) | 像素 → 相机 → 机体 → 世界坐标完整推导、四元数旋转、算例复算与 [ROS 消息 / TF 演示](docs/coordinate-transforms.md#ros-publishing) |
| [reference/tf_fransform_frame.py](reference/tf_fransform_frame.py) | 实机参考节点：接收上游机体相对坐标，以完整四元数转世界坐标并发布 `/move_base_simple/goal` 与 TF |

---

## 1. 符号与距离定义

由 YOLO 检测框左上角 `(x1, y1)`、右下角 `(x2, y2)` 得框尺寸 `w = x2 - x1`、`h = y2 - y1` 及中心 `u = (x1 + x2) / 2`、`v = (y1 + y2) / 2`。**框尺寸定远近，框中心加内参定视线方向。**

| 符号 | 含义 | 单位 |
|---|---|---|
| `w, h` / `W, H` | 检测框像素宽、高 / 目标真实宽、高 | `px` / `m` |
| `fx, fy` / `cx, cy` | 相机内参焦距 / 主点坐标（像素单位，非镜头毫米焦距） | `px` |
| `D` | **光轴深度**（相机光学坐标 `Zc`），尺寸模型直接求得此量 | `m` |
| `r` | **直线斜距**（光心到目标中心欧氏距离），离轴时 `r > D` | `m` |
| `k` | 实测反比标定系数（宽度 `k_w` 与高度 `k_h` 不可混用） | `m·px` |

**严禁混用 `D` 与 `r`**：令归一化视线 `a = (u - cx) / fx`、`b = (v - cy) / fy`，二者满足

$$
r = D\sqrt{1 + a^2 + b^2}
$$

全链路建议统一传递光轴深度 `D`；仅当下游明确需要斜距时在最后一步换算并区分变量名（`depth_m` vs `range_m`）。

---

## 2. 两种测距方法与选型

两种方法本质均基于固定尺寸目标的针孔相似三角形，区别仅在于比例系数来源：

| 对比维度 | 方法一：相机模型法（推荐主路） | 方法二：实测反比法（快速标定） |
|---|---|---|
| 核心公式 | `D_h = fy · H / h`、`D_w = fx · W / w` | `D ≈ k / w`，`k = median(D_ref · w_ref)` |
| 所需前置 | 标定内参 `fx, fy` + 去畸变 + 各类真实 `W, H` | 已知距离下采集多组 `(D_ref, w_ref)` |
| 优势 | 物理意义明确，支持宽高双路互相校验，换尺寸直接改表 | 无需标定内参，贴合当前检测框系统性偏差 |
| 局限 | 内参或真实尺寸不准会直接引入系统误差 | 换目标尺寸、分辨率或镜头必须重新标定 `k` |

### 2.1 方法一：焦距 + 真实尺寸（推荐主路）

在针孔模型下，设目标近似正对相机且上下端同深 `D`，由 `v_top = fy · Y_top / D + cy`、`v_bottom = fy · Y_bottom / D + cy` 相减消去 `cy` 得：

$$
D_h = \frac{f_y H}{h}, \qquad D_w = \frac{f_x W}{w}
$$

**标定与取点规范：**
1. 用棋盘格 / CharuCo 跑 `calibrateCamera` 导出 `camera_info.yaml`（重投影误差 `< 0.5 px`）。
2. 运行时订阅 `/camera/camera_info` 使用校正投影矩阵 `P`（或对原图框做 `cv2.undistortPoints`）；若图像经缩放/letterbox，务必同步还原框坐标或缩放内参。
3. **双路互相校验**：同时算 `D_h` 与 `D_w`，若偏差超过 `20%` 说明目标存在遮挡、倾斜或框不完整，直接丢弃该帧。
4. **区分取点**：求地面落点（导航/跟随）用底边中心 `((x1+x2)/2, y2)`，求目标躯干三维点用框中心 `(u, v)`。

```python
import math

# 按类别配置真实尺寸（米），不同类别不可共用
SIZE_TABLE = {
    "gate":   {"W": 1.20, "H": 2.00},
    "person": {"W": 0.45, "H": 1.70},
}


def depth_from_bbox(x1, y1, x2, y2, fx, fy, size, max_rel_diff=0.20):
    """保留浮点框计算光轴深度，返回 (D_h, D_w)（米）；异常或双路失配返回 None。"""
    w, h = float(x2) - float(x1), float(y2) - float(y1)
    vals = (w, h, fx, fy, size["W"], size["H"])
    if not all(math.isfinite(v) and v > 0 for v in vals):
        return None
    d_h = fy * size["H"] / h
    d_w = fx * size["W"] / w
    if abs(d_h - d_w) / max(d_h, d_w) > max_rel_diff:
        return None
    return d_h, d_w
```

### 2.2 方法二：实测距离标定框宽反比（配套代码现状）

在多个已知深度记录 `(D_i, w_i)`，取 `k_i = D_i · w_i` 的中位数作为系数 `k`（若 `k_i` 随距离/角度剧烈波动，说明反比近似在该工况下失效）：

```python
import math
from statistics import median


def calibrate_k(samples):
    """samples: [(已知深度_m, 像素框宽_px), ...]"""
    products = [d * w for d, w in samples if math.isfinite(d) and math.isfinite(w) and d > 0 and w > 0]
    if not products:
        raise ValueError("缺少有效标定样本")
    return median(products)


def depth_from_width(x1, x2, k):
    w = float(x2) - float(x1)
    if not (math.isfinite(w) and math.isfinite(k) and w > 0 and k > 0):
        return None
    return k / w
```

- **与配套检测代码对照**：`v888_drone_frame.py` 当前采用方法二，实际公式为 `distance = (4000 / 2.86) / (x2 - x1)`（固定 `k ≈ 1398.60 m·px`，仅用框宽）。源码未记录 `4000` 与 `2.86` 的标定来源且未做零框宽校验，实机移植前需按自身相机重标并加上零/异常值保护。

---

## 3. 误差分析与工程滤波

两种方法同属 `D = k / s`，一阶误差近似满足（远处误差随 `D²` 放大）：

$$
\frac{\delta D}{D} \approx \frac{\delta k}{k} - \frac{\delta s}{s}, \qquad |\delta D| \approx \frac{D^2}{f_y H} |\delta h|
$$

以 `fy = 800 px`、`H = 1.7 m`（行人）为例，仅检测框高度抖动 `5 px` 时：

| 框高 `h` | 对应深度 `D` | `5 px` 抖动引入误差 | 可用性判断 |
|---|---|---|---|
| `400 px` | `3.40 m` | `±0.04 m` | 近距精度高 |
| `200 px` | `6.80 m` | `±0.17 m` | 中距可用 |
| `100 px` | `13.60 m` | `±0.68 m` | 误差开始明显 |
| `50 px` | `27.20 m` | `±2.72 m` | 受像素分辨率物理极限限制，不可信 |

**落地必查与滤波策略：**
- **条件一致**：保证同类目标真实尺寸稳定、无严重遮挡/出画/大幅滚转倾斜、坐标尺度与内参/标定一致；保留浮点框再算深度。
- **时序滤波**：取最近 5 帧 `D` 的中位数，丢弃单帧跳变 `|D_t - D_{t-1}| > max(0.5 m, 0.2 · D_{t-1})` 及非正/NaN/Inf 帧。
- **精度评估**：用**独立验证集**（覆盖近/中/远距离及侧视角）按距离分段统计 `MAE` 与 `MAPE`，不要用拟合 `k` 的同一批样本宣称精度。

---

## 4. 从距离到 ROS 三维世界坐标

得到光轴深度 `D` 与框中心 `(u, v)` 后，按以下三步转到 ROS 世界系（完整推导、算例代码与 TF 树发布命令见 [docs/coordinate-transforms.md](docs/coordinate-transforms.md)）：

**1. 像素 → 相机光学系（`camera_optical_frame`，X 右 / Y 下 / Z 前）**

$$
\mathbf{p}_c = D \begin{bmatrix} (u - c_x)/f_x \\ (v - c_y)/f_y \\ 1 \end{bmatrix}
$$

若上游给的是斜距 `r`，须先归一化视线再乘 `r`，详见 [两种反投影对比](docs/coordinate-transforms.md#pixel-to-camera)。

**2. 相机系 → 机体坐标（`base_link`，X 前 / Y 左 / Z 上）**

$$
\mathbf{p}_b = R_{bc}\,\mathbf{p}_c + \mathbf{t}_{bc}
$$

水平前视无倾角时，纯轴映射为 `(Zc, -Xc, -Yc)` 再叠加光心安装平移 `t_bc`。

**3. 机体坐标 → 世界坐标（`world` / `map` / `odom`）**

$$
\mathbf{p}_w = R_{wb}\,\mathbf{p}_b + \mathbf{t}_{wb}
$$

旋转矩阵 `R_wb` 应由完整姿态四元数算出，仅用 `yaw` 在俯仰/滚转时会产生误差。

**ROS 封装与参考脚本说明：**
- 仅需位置用 `PointStamped`，需朝向或导航目标用 `PoseStamped`；`header.frame_id` 填数据当前所在参考系，时间戳对齐图像采集时刻。
- [reference/tf_fransform_frame.py](reference/tf_fransform_frame.py) 负责后半段转换：接收上游已算好的机体坐标（右手系 `zb` 向上），基于里程计完整四元数转世界坐标，并通过 ROS 参数 `~world_offset_x`、`~world_offset_z`、`~odom_max_age_sec` 分离控制偏移与过期里程计保护（本身不做二维框测距）。

---

## 参考与相关项目

- [ROS CameraInfo 消息与投影定义](https://docs.ros.org/en/noetic/api/sensor_msgs/html/msg/CameraInfo.html) · [ROS REP-103 坐标轴与单位约定](https://www.ros.org/reps/rep-0103.html)
- [yolo-on-rk3588](https://github.com/le12377/yolo-on-rk3588)：YOLO 训练 → ONNX → RKNN → 香橙派 RK3588 NPU + ROS1 实时推理完整流程
- [mid360l-uav-2d-nav](https://github.com/le12377/mid360l-uav-2d-nav)：Livox Mid-360L + FAST-LIO2 + Cartographer 2D + move_base + PX4 无人机室内自主导航

> 注：文中算例数值为便于手算复核的教学参数，实际部署精度请结合自身相机内参与独立实测验证集评估。
