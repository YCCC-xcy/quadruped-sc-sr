# 从训练到同状态分叉

下文命令均从仓库根目录执行。使用 Python 3.11，实测环境见 [requirements-research.txt](../requirements-research.txt)。运行 `python tools/fetch_go2.py` 获取固定版本 Go2。已有该版本本地 Git 仓库时可传 `--source /path/to/repo`。脚本只提取经 Git 树校验的公开 Go2 文件，不覆盖内容不一致的文件。

## 1　训练 SC

```bash
python supermimic/scripts/train.py Unitree-Go2-SuperMimic-Flat \
  --device cpu --num-envs 8 --task-config configs/cpu.json \
  --max-iterations 3 --save-interval 3 --log-root runs/flat
SC=$(find runs/flat -name model_3.pt -print -quit)
```

若重复试验，请换新目录，并手动指定目标检查点。接续时传 `--resume "$SC" --continue-run True` 并提高累计迭代数。同目录的 task_config.json 参与恢复。物理轨迹和回放将重新采集。GPU 研究可从以下命令起步，环境数和批量需按显存调整。

```bash
python supermimic/scripts/train.py Unitree-Go2-SuperMimic-Rough \
  --device cuda:0 --num-envs 2048 --max-iterations 10000 \
  --save-interval 250 --log-root runs/rough
```

[训练配置](../supermimic/src/config/go2/go2_reference_supermimic_config.py)控制 Go2 分支。[CPU 配置](../configs/cpu.json)缩小回放和展开规模，关闭编译与 CUDA 图。不要直接把旧平台的 sc_config.json 当作 Go2 配置。

SC 的七组特征按时间帧输入，内部按观测项重排。角速度、重力、命令各 3 维，关节偏移、关节速度、上一拍动作各 12 维，目标相对航向的正余弦共 2 维。历史编码器 470 → 256 → 128 → 64，前三维监督速度。融合当前 47 维和掩码后的 32 维高程编码得到 143 维输入。两条镜像分支共享参数。输出 12 维相对默认关节角的动作。

世界模型学习多步物理增量与接触，独立事件头预测终止。真实和预测转移共享[奖励代码](../supermimic/src/tasks/locomotion/go2_supermimic/mdp/reference_rewards.py)。受阻项需要足端反向受力、沿指令速度不足及持续性，保留原脚撞击项。重新开始部分环境时只对相应行重填延迟队列。SC 使用 MjLab 的 Go2 内置控制器，底层设备专用的电流、总线和编码器链路未移植。

## 2　从同一套 SC 接入 SR

```bash
python go2.py --sc "$SC" --out runs/first-pair --updates 2 \
  --envs 4 --prefixes 4 --fit-steps 4 --test 2
python go2.py --sc "$SC" --resume runs/first-pair/sr_2.pt \
  --out runs/continued-pair --surface mixed --level 1
```

此路径由原生 MuJoCo 在 CPU 上采样，单线程串行步进每个环境。可选 flat、mixed、stairs。坡块与梯高由 level 0 至 7 控制，越高越难。重建几何后需要重新评估尺度是否适合机器人。SC 的 Rough 课程和此处独立的分叉场景由不同入口生成。使用默认前缀量只够检查数据流。

SR 从头训练时允许更新首层。原版只解冻部分参数的配置可在 [sr_ppo.py](../sr_ppo.py) 查阅。站稳后用固定的 SC 产生教师目标。每 250 次更新以及最后一次保存模型与优化器，接续时重建模拟器和初态。保持十帧历史、相同采样步长和单位。模型仅从可信来源加载。

## 3　判别器训练与独立评测

同一初态及其全部切点属于同一组。每四个来源中一个留作校准。接管分叉比较继续 SC、现在切入 SR、等 1 拍、等 3 拍。交回从同一条 SR 轨迹取两处切点，比较现在和等待 10 拍，随后做零速与四向指令对照。训练文件为 take.npz 与 back.npz。两个门控分别在 take.pt 与 back.pt。

公开 Go2 路径使用短时简化代价。仅当出现不同结果类别后，分类统计才有意义。检查结果文件中 train 和 cal 的正例数与警告，使用充分训练的运动策略扩大前缀覆盖。原研究长时规则在 [branches.py](../branches.py) 中，依赖使用方提供完整的世界快照及日志协议，未用于短跑。两个版本的结果请分表报告。

```bash
python evaluate.py --sc "$SC" --run runs/first-pair --surface stairs \
  --level 0 --seed 200000 --test 4 --out runs/stairs.json
```

评测从同一状态复制出 SC-only 和双策略分支。每行给出触发拍、超时、严重失稳、沿指令进度和末拍稳定。初始扰动通过修改根速度施加。接管和交回分别需要连续 3 和 5 票；交回后等待 0.5 秒零速锁、手柄回中与新指令。默认 300 拍 SR 超时。程序使用固定方向和确定性种子，训练产生的单类门控和时间截断都不能当成物理不可恢复的证据。

## 4　贡献

请附 Python 和依赖版本、种子、修改前后配置、完整分母与未通过分类。优先提供合成输入或公开 Go2 复现步骤。提交前运行 `python test_pipeline.py`；涉及物理、采集和回放时运行 `bash tools/smoke.sh runs/check`。不要提交本地资产目录、实测轨迹、账号信息或检查点。
