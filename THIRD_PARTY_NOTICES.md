# 来源、修改与授权范围

本仓库由 YCCC-xcy 发布。有权授权的原创代码按根目录 [MIT](LICENSE) 提供。上游代码适用各自原许可，原版权和条件继续保留。模型权重、视频、配乐与第三方机器人资产不包含在根目录 MIT 授权内。下列依赖及其作者没有为本项目背书。

| 来源 | 范围与许可 |
|---|---|
| [Quadruped Lab / quadruped_supermimic · d998061](https://github.com/kkmjj0721/quadruped_supermimic/tree/d99806156e22874ad5c5244399368cc302e8ffc5) | [原 MIT 全文](supermimic/LICENSE)。选取教师训练、任务、环境与命令行代码，保留文件版权。SC 网络、观测布局和配置也沿用其设计。 |
| PROOF、Z_RL | [PROOF BSD](supermimic/agents/supermimic/LICENSE_proof) · [Z_RL BSD](supermimic/agents/supermimic/LICENSE_z_rl) |
| Go2 SuperMimic、PartyMimic、BlinkMimic、InstantTrack | [上游算法来源、固定版本及 MIT 声明](supermimic/agents/supermimic/NOTICE.md) · [BlinkMimic MIT](supermimic/src/tasks/locomotion/go2_supermimic/mdp/LICENSE_blinkmimic) |
| MjLab | [任务来源说明](supermimic/src/tasks/locomotion/go2_supermimic/NOTICE.md) · [Apache-2.0](supermimic/src/tasks/locomotion/go2_supermimic/rl/LICENSE_mjlab)。继承上游手动重置适配，修改了局部重置和地形观测。 |
| LocoLab、Terrain-Grounded Imagination | 保留[地形来源 BSD](licenses/LICENSE_LocoLab) 和 [MIT](licenses/LICENSE_TGI) 供追溯。没有分发原始场景包。 |

上游 NOTICE 描述原项目，内部的相对链接按对应上游提交解析。此次 Go2 移植加入 47 维航向观测、扩容历史编码、居中扫描、Actor 固定遮蔽、受阻和力矩目标、局部复位隔离、回放扩展点，并限制公开入口到平地和粗糙地形训练。没有移植视觉学生或原有专用设备驱动。

Go2 模型由使用者运行 [下载器](tools/fetch_go2.py) 从上述公开版本单独取得。它校验固定 Git 树，仅提取 Go2 子目录。使用模型前请查阅[上游模型说明](https://github.com/kkmjj0721/quadruped_supermimic/tree/d99806156e22874ad5c5244399368cc302e8ffc5/src/assets/robots/go2)与 [MuJoCo Menagerie 的 Go2 来源](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2)。Python 依赖以各自发布的许可为准。

展示片、预览和字幕用于说明项目。视频含作者实拍、仿真回放与原创生成式器乐配乐。请勿将素材的展示许可理解为单独提取或再授权音视频的许可。
