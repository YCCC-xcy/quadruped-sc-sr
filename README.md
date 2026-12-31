# Quadruped SC + SR

**四足机器人全向行走、失衡恢复与双向策略切换**
*Proprioceptive locomotion, recovery and counterfactual switching for quadrupeds.*

[观看高清演示 · 1:24 (1080p)](https://raw.githubusercontent.com/YCCC-xcy/quadruped-sc-sr/main/media/showcase.mp4) · [实验结果与限制](docs/RESULTS.md) · [复现指南](docs/REPRODUCE.md) · [上游来源](THIRD_PARTY_NOTICES.md)

[![倒退盲爬高梯、强外力抢救、碎块翻滚自起与仿真控制权交接](media/preview.gif)](https://raw.githubusercontent.com/YCCC-xcy/quadruped-sc-sr/main/media/showcase.mp4)

机器人正在抬头。它可能在正常跨越台阶，也可能正失去支撑。如何判断这时该继续行走、立即抢救，还是等一拍？恢复策略把身体撑起来之后，行走策略能否接稳并继续移动？

本项目将这两个决定分开学习。训练时，从同一物理状态分出多条未来轨迹，比较失稳、机械负荷、动作调整、进度和时间。运行时，两只判别器只使用此刻可获得的信息。

| 模块 | 输入与输出 | 训练方法 |
|---|---|---|
| [SC 行走](supermimic/agents/supermimic) | 10 × 47 帧内特征 → 12 维关节动作 | 真实仿真转移训练世界模型，短时可微展开更新策略与价值网络。高程供训练使用，Actor 运行时遮蔽 |
| [SR 恢复](sr.py) | 10 × 42 → 12 维当前位置残差 | [分阶段奖励](sr_reward.py)和[带站立教师的 PPO](sr_ppo.py)，动态补步、落地缓冲和翻身起立共用一个 Actor |
| [接管判别器](gates.py) | 420 维本体历史 + 3 维运动指令 → 接管分数 | 比较 SC 自救、立即接入 SR、延迟 1 或 3 拍接入 |
| [交回判别器](gates.py) | 420 维本体历史 → 交回分数 | 比较现在交回与延后交回，验证零速接住、四向起步及制动 |

## 先跑一次完整流程

Linux x86_64，Python 3.11，Git 和 g++。首次安装需要联网和足够的依赖下载空间。训练脚本默认写入新目录。

```bash
git clone https://github.com/YCCC-xcy/quadruped-sc-sr.git
cd quadruped-sc-sr
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-research.txt
python tools/fetch_go2.py
bash tools/smoke.sh runs/first
```

脚本使用 CPU 依次执行软件自检、辨识、Go2 平地 SC 训练与续训、粗糙地形 SC 训练、SR 更新、同状态分叉、双判别器训练和配对评测。查看 `runs/first/joint/results.json`、`continued/results.json` 和 `stairs.json`。只想了解数值算法时，可用 [独立张量示例](docs/PORTABLE.md)。

**复现范围。** 演示和下列指标来自原研究平台。公开工程提供可执行的 Go2 移植和另行获取的公开资产。仓库不含原机型描述、原始数据、部署栈或预训练权重。短跑验证软件路径，极少的更新会产生明显失败和单类标签。请勿将这些检查点用于实机。

## 实验速览

- **全向行走**　固定直梯仿真 288/288 登顶并停稳，其中 260/288 无反复卡脚。无卡允许单次碰撞。
- **倒地自起**　480 个落稳初态全部在 6 秒内达到连续站稳。两版 SR 相比，首次连续站稳中位时间从 2.14 秒缩短至 1.94 秒。
- **双向切换**　284 条正常楼梯轨迹的首次误触从 89 条降到 2 条。另一个 336 起点闭环测试里，任务通过数从 277 降至 260。保留两套门控对照，详见[独立评测](docs/RESULTS.md)。

## 项目导航

| 想看什么 | 建议入口 |
|---|---|
| 可微世界模型与优化器 | [模型](supermimic/agents/supermimic/world_model.py) · [想象展开](supermimic/agents/supermimic/imagine.py) · [Muon + Adam](supermimic/agents/supermimic/optim.py) · [回放](supermimic/agents/supermimic/buffer.py) |
| 任务与课程 | [18 × 9 扫描](sc_scan.py) · [持续受阻和力矩](sc_costs.py) · [楼梯路径与入口判定](stairs.py) · [混合斜面和方块](terrain.py) |
| 策略协作 | [Go2 参数与物理接口](go2_env.py) · [分叉与训练](go2.py) · [标签规则](labels.py) · [投票与回中](switching.py) · [独立评测](evaluate.py) |
| 单轴系统辨识 | [延迟剖面、最小二乘与 CMA-ES](sysid.py) · [C++ 中点积分](torque_ode.cpp) · [CSV 格式](docs/PORTABLE.md#系统辨识) |
| 视频章节 | 00:00 盲爬与抗扰高光，00:13 全向盲走与混合地形，00:29 动态补步与翻身自起，00:44 反事实分叉监督，00:52 连续交接仿真，01:04 同态四向起步，01:10 误触对照与复现入口。[中文字幕](media/zh.srt) |

## 引用与许可

欢迎基于 [CITATION.cff](CITATION.cff) 引用本项目，并按实际使用内容引用上游工作。原创代码采用 [MIT](LICENSE)。SuperMimic、PROOF、Z_RL、MjLab 等来源、修改和许可保留在 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。展示媒体单独保留权利。
