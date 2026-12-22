# SimplerEnv-Spatial

[English](README.md) · 简体中文

[安装](#setup) · [策略接口](#policy) · [运行评测](#evaluate) · [计分](#score)

SimplerEnv-Spatial 评测机器人能否按空间指令完成操作。你的策略每步接收一张 RGB 图像和一条指令，返回一个动作。评测使用仿真中的 Google Robot，接入自己的策略无需下载其他模型的权重。

| 任务组 | 数量 | 机器人要做什么 |
| --- | ---: | --- |
| 空间指代（SRef） | 10 | 根据顺序、远近或相对位置，在相似物体中选出目标。 |
| 空间推理（SRsn） | 10 | 结合观察视角、方向或指定距离，判断物体该往哪移动。 |

<a id="setup"></a>
## 安装与环境检查

使用 Linux 和 Python 3.10，确保 GPU 支持 Vulkan 渲染。在 SimplerEnv-Spatial 仓库根目录执行一次安装命令。

```bash
bash run.sh setup
```

安装脚本创建 `.venv`，安装模拟器并校验 11 张相机背景图，缺失的文件会从 [ManiSkill2_real2sim](https://github.com/simpler-env/ManiSkill2_real2sim/tree/ef7a4d4fdf4b69f2c2154db5b15b9ac8dfe10682/data/real_inpainting) 下载。已有模拟器环境时，将 `SIMPLER_PYTHON` 指向其 Python 可执行文件即可跳过安装。资源目录默认为 `ManiSkill2_real2sim/data`，可用 `MS2_REAL2SIM_ASSET_DIR` 指定其他位置。

```bash
bash run.sh smoke
```

[示例策略](examples/zero_policy.py) 保持机械臂不动。每个任务最多运行两步。看到 `20 tasks checked`，说明渲染、观测读取和动作传递均已跑通。

<a id="policy"></a>
## 接入自己的策略

在仓库根目录创建 `my_policy.py`，也可以使用 `PYTHONPATH` 中能导入的模块。下方示例可直接运行。接入时将返回值换成模型预测的一步动作。若策略一次预测多步，在适配器中缓存剩余动作，每次重置时清空。

```python
import numpy as np

class Policy:
    def reset(self, instruction):
        self.instruction = instruction

    def step(self, image, instruction):
        return np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
```

在 `reset(instruction)` 中清空策略状态，开始一条新轨迹。每一步的 `image` 是形状为 `[512, 640, 3]` 的 RGB `uint8` 数组，`instruction` 为当前英文指令。按以下顺序返回七个有限数值。

| 分量 | 含义 |
| --- | --- |
| `dx, dy, dz` | 末端沿机器人基座坐标轴的位移增量，单位为米。 |
| `rx, ry, rz` | 绕末端旋转的增量，以基座坐标轴表示为旋转向量，向量长度为弧度值。 |
| `gripper` | 闭合传 `0`，张开传 `1`。适配器将大于 `0.5` 的值视为张开。 |

直接返回夹爪的绝对开合值。首步记录初始状态，此后每次开合变化触发 15 步的指令保持。保持期间的新值只更新参考状态，不排队执行。

```bash
bash run.sh smoke my_policy:Policy
```

命令中的参数格式为 `模块名:类名`。可在评测环境中安装模型依赖，也可以在 `step` 中请求独立运行的模型服务。若构造函数接收 `checkpoint`，可以在命令末尾添加 `--policy-kwargs '{"checkpoint":"./weights"}'`。

需要指定渲染 GPU 时，在策略运行命令末尾加上 `--renderer-device cuda:0`。

<a id="evaluate"></a>
## 运行评测

先预览策略表现，每个任务运行 3 条完整轨迹，共 60 条。

```bash
bash run.sh eval-60 my_policy:Policy
```

正式评测覆盖 20 个任务，每个任务运行 72 条轨迹，共 1,440 条。

```bash
bash run.sh eval my_policy:Policy
```

每条轨迹从配置指定的机器人位姿开始。任务成功即结束，每条轨迹最多 120 步。达到步数上限仍未完成任务时记为失败。策略异常会停止运行，错误写入本次运行目录的日志。

<a id="score"></a>
## 查看分数

完整评测会在 `results/eval-XXXXXXXX/` 下保存各任务记录和 `summary.json`。重新计分时，将下方路径换成启动时打印的目录。

```bash
bash run.sh score results/eval-XXXXXXXX
```

计分器核对 1,440 个试验编号的完整性和唯一性。每个任务的得分为 72 次试验的成功率。`SRef` 与 `SRsn` 分别对组内 10 个任务取平均，`Avg` 对全部 20 个任务取平均。终端显示百分比，JSON 保存 0 到 1 的比例。

需要一个完整的模型接入示例时，可参考 [SpaVLA 评测](https://blinleaf.github.io/spavla/docs/#zh-model-evaluation)。评测代码使用 [MIT 许可](LICENSE)。模拟器保留其[许可](ManiSkill2_real2sim/LICENSE)和[声明](ManiSkill2_real2sim/NOTICE)。
