# 独立张量示例与接口参考

**四足机器人的全向行走、失衡恢复与双向切换**

机器人上楼和即将跌倒时都可能大幅抬头。此时继续行走会怎样？立刻切到恢复策略会怎样？这个项目在仿真中保存同一个物理状态，分别执行这些选择，用后续结果训练两只切换器。恢复阶段还需要判断何时可以交回，让机器人接住新指令，继续行走并停稳。

```text
                 接管判别器  ·  423 → 1
             ┌───────────────────────────►
     行走策略 SC                         恢复策略 SR
     47 × 10 → 12                      42 × 10 → 12
             ◄───────────────────────────┘
                 交回判别器  ·  420 → 1
```

## 十分钟内检查接口

在 Linux、Python 3.11 和带 C++17 支持的 g++ 环境中，从仓库根目录运行。合成测试只用 CPU。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python test_pipeline.py
python sysid.py
python train.py sc --steps 2 --out local/sc.pt
```

八项测试覆盖历史编码扩容、SC 模型与策略更新、SR 分组 PPO、双门控训练与数据隔离、反事实标签、切换时序、地形与代价、执行器辨识。最后一条命令使用合成张量检查优化流程。产出的参数仅供软件验证。

## 从哪里读代码

| 模块 | 入口 | 关键问题 |
| --- | --- | --- |
| SC | [策略与扩容](../sc.py) · [训练](../sc_train.py) · [配置摘录](../sc_config.json) | 十帧历史按观测项重排，左右镜像共享编码器，部署时高程支路置零 |
| 行走任务 | [受阻、力矩和速度](../sc_costs.py) · [路线](../sc_routes.py) · [高程采样](../sc_scan.py) | 区分碰沿与持续受阻，保留方向变化、停车和起步的时间结构 |
| 地形 | [直梯](../stairs.py) · [混合网格](../terrain.py) | 在 24 个朝向扇区采样，区分正面斜入与侧切，用承重轨迹复核实际入口 |
| SR | [策略](../sr.py) · [PPO](../sr_ppo.py) · [阶段奖励](../sr_reward.py) · [配置摘录](../sr_config.json) | 同一个 Actor 处理快救、缓冲、翻身、自起和支撑调整 |
| 双向切换 | [分叉](../branches.py) · [标签](../labels.py) · [训练](../gates.py) · [时序](../switching.py) | 严重失稳优先于连续代价，训练与校准按同源前缀隔离 |
| 执行器系统辨识 | [拟合与整圈回归](../sysid.py) · [中点积分内核](../torque_ode.cpp) | 在关节输出端联合估计惯量、黏性阻尼、库仑摩擦和等效延迟 |

## 接入自己的仿真环境

[示例适配器](../example.py) 演示张量接口。[训练入口](../train.py) 用 `--adapter my_adapter` 加载本地 Python 模块。只加载自己信任的模块与权重。测试中的关节几何、力矩上限和数据都是演示假设。

- **SC** 提供 `batch(policy, index, device)` 和可微的 `reward(h,a,next_h,v,forces,tau)`。批次前两维为时间、环境。监督使用当前速度与下一拍速度两个目标，截断时用复位前的末帧计算动力学损失。跨越复位的历史由新初态替换。部署输入按时间从旧到新，每帧为角速度、投影重力、三维指令、关节偏移、关节速度、上一拍目标及相对航向的正余弦。
- **SR** 提供 `recovery(cfg,device)`，返回向量环境、冻结教师与 [Geometry](../geometry.py)。环境实现 `privileged`、`advice`、`step`、`reset_done`。Actor 使用每帧 42 维本体观测，Critic 另用 26 维仿真信息。此配方用于续训，使用 `python train.py sr --adapter my_adapter --start local/parent.pt --steps 100 --out local/sr.pt`。父档需要 actor、critic 和 logstd，优化器恢复要求参数组相容。
- **判别器** 提供 `geometry()` 与两份按方向独立准备的 NPZ。用 `python train.py take --adapter my_adapter --labels local/take.npz --out local/take.pt`。交回侧把 take 换成 back。每份含 x、y、weight、split、uid，x 的宽度分别为 423 和 420，后四项均为一维。split 只含 train 和 cal，uid 为来源字符串。测试集独立保留。用 `--start` 接续同结构 gate。没有父档时仅用于接口实验，尤其应先预训练交回器表征再冻结首层。
- **分叉与评估** 适配器需提供物理快照、恢复、日志和控制器接口。保存滤波器、执行器队列、上一拍目标、剩余扰动与历史。接管比较继续、立即和延后干预。交回评估零速承接、四向起步、制动和再次失衡。真正的交接成功率要在独立起点上执行完整闭环。

## 系统辨识

模型为 `J q̈ + b q̇ + c tanh(q̇ / v_s) = τ(t − d)`。输入是连续关节角，采用弧度、秒、牛米。回放器按 500 Hz 更新 PD，用 1 ms 中点法积分。示例使用固定 20 Nm 夹限、150 Hz 速度滤波与零初速，需要按实际采样和执行器重新配置。这里的等效延迟不能直接叠加到已计时的观测与发布链路上。

```bash
python sysid.py --method cma
python sysid.py --train local/fit1.csv local/fit2.csv --test local/heldout.csv
```

CSV 每行对应一拍。字段为 t_rel_s、pd_ns、rx_ns、tx_ns、q_ref_rad、v_ref_rad_s、kp、kd、q_rad、dq_rad_s、tau_cmd_nm、tau_meas_proxy_nm、phase。默认对整数毫秒延迟做剖面搜索，每档拟合三个连续参数。整圈稳态回归可单独调用 `analyze_constant_velocity_ramps`。无文件时，用同一内核生成两种频率的虚拟轨迹，只验证软件数值闭合。

## 复现边界

本仓库整理个人实现和训练配置，保留四个网络的输入输出及核心训练逻辑。SC 训练器针对公开接口重新实现，使用观测增量预测、外供高程序列与 Adam。配置摘录同时保留研究时的 Muon + Adam 等选项，示例不消费全部实验参数。原并行物理环境、专用底层、完整世界模型训练框架、机器人描述及网格、实测轨迹、标定与训练权重均未分发。完整训练需要自行接入模型、数据和环境。代码没有硬件通信入口。
