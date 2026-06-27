# PPO Play Blood

使用 **PPO（Proximal Policy Optimization）** 训练推理打只狼boss智能体。

## 快速开始

```bash
# 1. 安装 uv（如果还没有）
pip install uv

# 2. 同步依赖
uv sync

# 3. 校准血条像素值（可选）
uv run python tools/calibrate_blood.py

# 4. 启动训练
uv run python -m ppo_play_blood
```

## 项目结构

```
├── pyproject.toml                  # uv 项目配置
├── src/
│   └── ppo_play_blood/
│       ├── __init__.py             # 包入口 & 日志配置
│       ├── __main__.py             # python -m 支持
│       ├── main.py                 # PPO 训练循环
│       ├── config.py               # 配置 dataclass
│       ├── agent/
│       │   ├── network.py          # ActorCritic 网络（共享 CNN + 双头）
│       │   └── ppo.py              # PPO 智能体（GAE + clipped loss）
│       ├── env/
│       │   ├── game_env.py         # 游戏环境（Gym-like 接口）
│       │   ├── keyboard.py         # 按键映射
│       │   └── screen.py           # 屏幕截图
│       └── utils/
│           └── blood_detector.py   # 血条检测
├── tools/
│   └── calibrate_blood.py          # 血条像素值校准工具
├── model/
│   └── model_gpu                   # 保存的模型权重
└── README.md
```

## 配置

所有超参数集中在 `src/ppo_play_blood/config.py`，以 dataclass 组织：

| 配置组                   | 主要参数                                                 |
| ------------------------ | -------------------------------------------------------- |
| `EnvConfig`            | 截图区域坐标、输入尺寸、动作冷却                         |
| `PPOConfig`            | gamma、gae_lambda、学习率、n_steps、n_epochs、clip_range |
| `RewardConfig`         | 奖惩值、紧急停止阈值                                     |
| `TrainingConfig`       | 回合数、保存间隔、模型路径                               |
| `BloodDetectionConfig` | 血条扫描行、像素值范围                                   |

## 架构说明

```
游戏画面 ─→ screen.py ─→ GameEnv ─→ PPOAgent ─→ 动作
                ↑                        ↓
           BloodDetector            keyboard.py
                                       ↓
                                    按键模拟
```

- `GameEnv` 提供 Gymnasium 风格接口（`reset` / `step`）
- `PPOAgent` 管理 on-policy 轨迹采集、GAE 优势估计、PPO clipped 更新
- 每采集 N 步批量更新一次策略和价值网络

## PPO 超参数说明

| 参数              | 默认值 | 说明                            |
| ----------------- | ------ | ------------------------------- |
| `gamma`         | 0.99   | 折扣因子                        |
| `gae_lambda`    | 0.95   | GAE 平滑参数                    |
| `learning_rate` | 3e-4   | Adam 学习率                     |
| `n_steps`       | 256    | 每次更新前采集的步数            |
| `n_epochs`      | 4      | 每次更新在数据上重复的 epoch 数 |
| `batch_size`    | 32     | mini-batch 大小                 |
| `clip_range`    | 0.2    | PPO 裁剪范围                    |
| `entropy_coef`  | 0.01   | 熵奖励系数（鼓励探索）          |
| `value_coef`    | 0.5    | 价值损失系数                    |
| `max_grad_norm` | 0.5    | 梯度裁剪上限                    |

## 注意事项

- 确保游戏窗口位置与 `config.py` 中的截图区域一致
- 有 NVIDIA GPU 自动使用 CUDA，否则回退 CPU
- 血条检测依赖像素 B 通道值，可用 `calibrate_blood.py` 校准
