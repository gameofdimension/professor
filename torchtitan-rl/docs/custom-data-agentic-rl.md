# 用 Verifiers + 沙箱内 Agent 做自定义数据集的 Agentic RL

本文总结在 TorchTitan RL（TitanRL）下接入私有数据集、用 Verifiers 管理
rollout、并让 agent loop 与工具全部运行在沙箱内的落地步骤。内容基于仓库里的
ReTool-style 复现（`lab/retool_math/`、`torchtitan/rl/examples/verifiers/retool_math/`），
但去掉了机器相关的路径、内部镜像地址和公司域名；所有外部路径用占位符表示。

## 1. 架构与职责边界

![Agentic RL architecture](../assets/images/agentic_rl_custom_dataset_architecture.png)

图中蓝色是任务侧需要实现或配置的部分（数据、taskset、reward、recipe、
runner），白色虚线框是需要配置的 SIF 与 agent 工具；紫色/橙色/绿色分别是
Verifiers 的 rollout 与 trace、推理服务、以及 GRPO/训练/评估链路。

三条不变量：

1. agent loop、工具、Python 解释器只在沙箱内执行，host 不执行模型产物；
2. 模型调用是唯一离开沙箱的路径，经 interception 端点进入 vLLM；
3. 训练样本的 token 归属来自 ACP trace + renderer 的逐消息 token span，
   tool 输出与 prompt 必须 mask。

## 2. 需要实现或修改的模块

### 2.1 数据与 taskset

| 要做的事 | 参考位置 |
| --- | --- |
| 实现 `vf.Taskset` 子类：`Config` + `load()`，返回 task 列表（prompt、ground truth、system prompt、reward/task 对象） | `torchtitan/rl/examples/verifiers/retool_math/data.py` |
| 私有本地数据：写 local taskset，从环境变量或占位符路径读取 parquet/JSONL/目录 | `lab/retool_math/local_taskset.py`、`lab/dapo_math/local_datasets.py` |
| 注册 taskset alias，让 EnvServer spawn 出的子进程能按 alias 导入 | `torchtitan/rl/examples/verifiers/worker_setup.py` 的 `register_local_taskset_alias` |
| 训练集 / held-out 验证集分开，验证集不参与训练 | recipe 的 `training_dataloader` 与 `validation_dataset` |
| 离线与隐私：`HF_HUB_OFFLINE=1`、本地路径、关闭不需要的远程 logger | runner 已设置 offline 变量 |

taskset 在 EnvServer 的 worker 进程里执行，数据路径必须对该进程可见；多机时用共享文件系统或预分发数据。

### 2.2 Reward

- 结果奖励（最终答案、测试通过、字符串/数值匹配）最简单，优先使用。
- 需要执行代码或测试的 reward 必须也在沙箱里跑：不要让 reward 在 host 上
  `exec` 模型产物。可以在 rollout 结束时通过 runtime 在同一个 SIF 内运行测试，
  把分数回传；或起独立的 checker 沙箱。
- 过程奖励：trace 的每个 turn 有 `env_rewards`，可以携带 turn-level 信号；
  默认 GRPO 使用序列级最终 reward，接入前先确认 trainer 消费方式。
- 防奖励黑客：测试用例、标准答案、隐藏文件不要放在 agent 可读的 workspace；
  对工具输出做截断；限制或关闭外网。

### 2.3 Harness 与沙箱

| 决策 | 说明 |
| --- | --- |
| Harness | 要 agent loop 在沙箱内，选 `PiHarness`（Node/ACP，内置 bash/edit）或继承 `ACPHarness` 写自定义；`NullHarness` 只是单轮无工具 |
| Runtime | `ApptainerConfig(image=<sif_path>)`；harness 需要 runtime 支持 live process |
| 镜像 | 预烘焙 SIF：agent 运行时（Node/pi-acp 等）+ 任务需要的 bash/python/编译工具/测试框架；用版本标记避免每次 rollout 联网安装 |
| 任务文件 | 每个 rollout 的 workspace 要隔离；在 task setup 阶段通过 runtime 把题目附件、仓库或数据库写进沙箱 |
| 工具扩展 | bash/edit 之外的工具走 MCP（`pi-mcp-adapter` + `mcp_urls`），或自定义 harness 暴露工具 |
| 权限门禁 | ACP 的 `request_permission` -> `/tool` gate，可 allow/deny/stop；按任务策略配置 |
| 超时/预算 | `AgentTimeoutConfig(setup, rollout, scoring)`、`max_turns`、`max_total_tokens`、`max_output_tokens` |
| 网络 | 模型调用走 interception，不需要公网；`--containall` 会清空 `/var/tmp`，预烘焙路径要用 `APPTAINER_BIND` 绑回 |

### 2.4 模型与 renderer

- 选择 `<hf_model_dir>`；模型结构由 recipe 里的 `build_rl_model_configs` / 模型配置决定。
- renderer 必须和模型的 tokenizer / chat template 一致：
  `from_renderers(Qwen35RendererConfig(...))` 等。Verifiers worker 会用同一份
  renderer config 构造自己的 renderer，保证 rollout 与 trainer 的 tokenization 对齐。
- 工具调用需要模板支持：确认 chat template 能渲染 tool schema / tool call；
  `transport` 与 `supports_developer_role` 要和模板匹配。
- 长上下文任务：`max_total_tokens`、`max_output_tokens`、模型 `seq_len`、
  `GenerationServer.max_rollout_tokens`、`pack_tokens` 要一致，否则会出现
  400、截断或 padding 问题。
- thinking 模型注意 completion 预算：如果默认 thinking 会吃掉整个输出预算，
  在 renderer 配置里关闭，或提高 context。

### 2.5 Recipe / Rollouter / Trainer

需要检查的配置点（以 `torchtitan_recipes/rl/verifiers_retool_math.py` 为模板）：

```python
VerifiersRollouter.Config(
    training_dataloader=...,
    validation_dataset=...,
    verifiers_env_server=VerifiersEnvServer.Config(
        environment=SingleAgentEnvConfig(
            taskset=...,
            agent=AgentConfig(
                harness=PiHarnessConfig(...),
                runtime=ApptainerConfig(...),
                max_turns=...,
                max_total_tokens=...,
                max_output_tokens=...,
                timeout=AgentTimeoutConfig(...),
            ),
        ),
        serve=...,
    ),
)
VerifiersRolloutWorker.Config(
    reward=RewardFromVerifiers.Config(...),
    generation_server=GenerationServer.Config(max_rollout_tokens=<context>),
    connection_timeout_sec=...,
)
Controller.Config(
    async_loop=AsyncLoopConfig(
        num_training_steps=...,
        num_prompts_per_train_step=...,
        num_samples_per_prompt=...,
        target_offpolicy_steps=...,
        validation=ValidationConfig(...),
        batcher=...,
    ),
    trainer=Trainer.Config(...),
)
```

其他必看：

- `num_prompts_per_train_step` x `num_samples_per_prompt`：GRPO 组大小与 batch；
- `target_offpolicy_steps`：生成与训练的重叠度；
- zero-std 组是否丢弃（`drop_zero_std_reward_groups`）：会过滤全对/全错的组，
  但会降低吞吐；
- 权重同步：NIXL 或 TorchStore（无 RDMA 时用后者）；
- checkpoint：`interval`、`last_save_model_only`、`export_dtype`、`keep_latest_k`；
  4B fp32 full checkpoint 约 48GB，按磁盘规划；
- logger：W&B 或 TensorBoard；
- `generator.debug.seed`：不设时组内样本可能完全相同。

### 2.6 入口与运维

- 入口：`python -m torchtitan.rl.train --module <recipe> --config <function> --output-dir <output_dir>`。
- 复制一个 runner（`run_verifiers_dapo_math.sh` / `run_retool_math.sh`）：
  依赖安装、GPU/Apptainer 检查、fd 限制、offline、`APPTAINER_BIND`、
  `systemd cgroups no`、日志 tee。
- 写 preflight（参考 `lab/retool_math/check_env.py`）：
  - 模型/数据路径完整；
  - SIF 存在；
  - 真的在 SIF 里跑一次 harness 的 `setup()`，而不只是 `python3 -c`；
  - 打印解析后的关键配置。
- 每个 rollout 的 sandbox 要能清理；长跑注意 Apptainer 僵尸实例、
  `/dev/shm`（TorchStore）和端口占用。

## 3. 验证顺序

| 阶段 | 目的 | 做法 |
| --- | --- | --- |
| M0 | 环境/数据/harness 预检 | 无 GPU 跑 preflight；harness 的 `setup()` 在 SIF 内通过 |
| M1 | 端到端正确性 | 1 step、2 prompts x 4 samples、`KEEP_ZERO_STD=1`、不验证；检查 trace 里有工具调用、tool 输出在 `env_messages`、loss 有限 |
| M2 | 基座行为 | 32 prompts x 4 samples，统计 tool-call 率、执行报错、自纠错、答案格式；不达标先调 system prompt（few-shot），不要急着上 SFT |
| M3 | 主训练 | 正式 batch、按模型设置 context、`KEEP_ZERO_STD=0`、按磁盘设 `CKPT_INTERVAL`；按步数/时间验证 |
| 最终 | avg@k | `LOAD_ONLY` + model-only export + `validate_after_training`，held-out 任务 x k 样本 |

## 4. 任务特有的设计决策

1. **reward 的沙箱边界**：凡是执行模型产物的逻辑都在 SIF 内；host 只做协议与调度。
2. **workspace 隔离**：每个 rollout 新建目录；不要复用上一个 rollout 的文件。
3. **数据泄漏**：测试用例、标准答案、隐藏文件不要放在 agent 可读路径。
4. **上下文与 turn 预算**：先量 base 的 `num_turns` / `output_tokens`，再定
   `max_turns` 和 context。
5. **工具设计**：工具越少越可控；每个工具要有输入 schema、超时、输出截断和错误语义。
6. **奖励稀疏**：base 几乎全 0 或全 1 时 zero-std 组很多，训练信号弱；
   需要难度分层、课程或过程奖励。
7. **评测集独立**：训练 taskset 与 validation taskset 不能重叠；私有数据留 held-out。
8. **失败处理**：`agent_timeout` / `max_turns` / `truncated_length` 的比例要在
   M2 就看；太高说明 context 或超时设置不对。

## 5. 常见坑

- `--containall` 清空 `/var/tmp`，预烘焙的 agent 运行时被隐藏 -> 用 `APPTAINER_BIND` 绑回。
- 精确标签协议（例如 `<code>`/`<interpreter>`）在 tokenizer 和 stop token 上不可行
  -> 用模型原生的 tool call。
- thinking 默认吃满 completion 预算 -> 关闭 thinking 或提高 context。
- 组内样本相同 -> 设置 generator seed。
- zero-std 组丢弃导致每步要生成更多组 -> 探针用 `KEEP_ZERO_STD=1`，主跑再关。
- model-only export 不能自动 resume，且 `initial_load_in_hf=True` 会把 DCP 当 HF
  -> 用 `initial_load_path` + `initial_load_in_hf=False` + `validate_after_training`。
- 4B fp32 full checkpoint 约 48GB -> 按磁盘规划 `CKPT_INTERVAL` 和 `keep_latest_k`。
- `drop_zero_std` 时每步生成量约为 batch 的 2-3 倍，生成是瓶颈 -> 并发和 sandbox
  资源要匹配。

## 6. 最小文件清单

```text
torchtitan/rl/examples/verifiers/<task>/data.py        # taskset + prompt + reward
torchtitan_recipes/rl/verifiers_<task>.py              # recipe / rollouter / trainer 配置
lab/<task>/local_taskset.py                            # 私有本地数据（可选）
lab/<task>/check_env.py                                # 预检（可选但建议）
run_<task>.sh                                          # 环境变量 -> recipe 的 runner
lab/<task>/<agent>.def                                 # 预烘焙 SIF
lab/<task>/analyze_rollouts.py                         # 行为分析（可选）
lab/<task>/README.md                                   # 任务说明 + 实测结果
```

## 7. 关键参数速查

| 参数 | 作用 | 常见错误 |
| --- | --- | --- |
| `max_total_tokens` | rollout 的 prompt+completion 总预算 | 小于模型 context 导致 early stop |
| `max_output_tokens` | 单次模型调用输出上限 | 与 thinking 预算冲突 |
| `max_turns` | agent 最大轮数 | 太小截断、太大放大 timeout |
| `max_rollout_tokens` | GenerationServer 的上下文上限 | 与生成器 `max_model_len` 不一致会 400 |
| `pack_tokens` | trainer 每个 micro-batch 的 token 数 | 小于 context 会报错 |
| `drop_zero_std_reward_groups` | 是否丢弃全对/全错组 | 丢弃后每步生成量变大 |
| `CKPT_INTERVAL` | full checkpoint 间隔 | 4B 模型约 48GB/次 |
| `validation.steps` / `freq` / `num_samples_per_prompt` | 验证规模与 avg@k | 与训练重叠会污染评测 |

## 8. 脱敏检查清单

写文档、提交 recipe 或分享 SIF 构建脚本前检查：

- 不出现内部机器路径（模型、数据、SIF、输出目录），统一用 `<placeholder>`；
- 不出现内部镜像/仓库域名、私有 PyPI/npm 地址、代理和凭证；
- 不硬编码主机名、IP、端口、ssh key、token；
- SIF 构建脚本里的包源通过构建参数或环境变量传入，不写死在仓库；
- rollout 日志、`rollout_samples.jsonl`、TensorBoard 可能包含私有 prompt/答案，
  分享前过滤或只保留聚合指标；
- dataset 名称、任务描述和评测集在公开文档里使用脱敏后的别名。
