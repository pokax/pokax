# Pokax 问题清单、格式互转评估与 Ninjask 对照路线图

> 统计基准日期：2026-12-27（`pokax/pokax` 提交 `5d0b53f`，固定 Showdown 提交 `54ec6f086812` / 2026-12-24）。
> 本文严格区分**已核实事实**与**工程方案/权衡**，用于跟踪当前系统的真实缺口与后续优先级。

---

## 1. 当前基线快照（已核实事实）

| 维度 | 当前实测状态 |
|---|---|
| Champions Reg M-D 词典覆盖 | **已追齐**截至 2026-12-27 上游 Showdown `data/mods/champions`：422 物种/形态条目（258 基础宝可梦）、89 个 Mega（含 3 个 Mega-Z）、Reg M-D 新增 24 只与 4 种新 Mega（32/32 全覆盖） |
| 单打引擎机制支持 | `Dex.support_report_json()`：**招式 520/520**（264 特化 + 256 通用）、**道具 178/178**、**特性 236/236**，0 个 `Unsupported` |
| 训练/验证队池覆盖 | 训练集 `regmd_train` **28 队 / 54 种（20.9%）**；验证集 `regmd_eval` **10 队 / 37 种（14.3%）** |
| 当前默认权重 `step_000500.npz` | 2.25M 参数（Actor 1.22M / Critic 1.03M），CPU 试训 **500 步 / 2,481 局 / 64,000 环境步**（仅 1 个 `m_period=500`） |
| 45 对验证队伍胜率 | 采样：vs Random **57.8%** / vs MaxDamage **23.3%**；`--greedy`：vs Random **91.1%** / vs MaxDamage **56.7%** |
| 关键训练病灶 | 对战熵 `H_bat = 1.393`（分布极平）；选出熵 `H_prev = 4.7873` vs 均匀分布上限 `ln(120) = 4.7875`（**120 维选出头几乎完全未学动**） |

---

## 2. 问题清单（按优先级分级）

### P0：阻塞模型变强与主线闭环的核心问题

| 编号 | 问题 | 现状与根因 | 解决方向与验收标准 |
|---|---|---|---|
| **ISS-01** | **120 维 Team Preview 选出头几乎学不动** | `dist/cpu-smoke/train.jsonl` 显示第 1 步 `H_prev=4.7875`，第 500 步仍为 `4.7873`。每局仅 1 个 preview 步（每 batch 仅 10~22 样本），扁平 120 分类配合 NeuRD `1/mu` 极度稀疏且终局奖励衰减严重。 | 拆分为「先选首发 1/6 → 再选后排 2/5」的分解式/自回归选出头，或启用独立 Preview 网络 + `preview_game.py` QRE 矩阵头，或配合 BC 热启动；验收：训练中 `H_prev` 稳定下降且选出胜率显著高于随机选出。 |
| **ISS-02** | **训练规模差 2~3 个数量级，TPU 真机未闭环** | 仅跑通 CPU 500 步烟雾测试；Colab TPU v5e/v6e 三轮分配失败，尚未取得目标模型在真机上的 `host` vs `device` staging、双缓冲吞吐数据及百万局级训练权重。 | 拿到 GPU/TPU 算力完成 16 组吞吐测绘（`examples/colab_tpu.ipynb`），确定瓶颈后跑到百万局级（数十个 `m_period` 周期），并追踪采样模式胜率而不仅依赖 `--greedy`。 |
| **ISS-03** | **依赖 `--greedy` 掩盖欠训练，实战高度可剥削** | `--greedy` 只是对策略网络 logits 做 `argmax`，无搜索过程。当前 `greedy` 胜率暴涨本质是切掉未收敛策略的噪声尾巴；在不完全信息博弈中纯确定性策略会被人类/强对手针对性抓规律。 | 训练充分收敛后以正常采样或低温度采样作为主评估与部署标准；验收：非 greedy 采样模式下对强启发式与历史检查点稳定胜出。 |

### P1：数据、回放生态、评测与训练-部署一致性

| 编号 | 问题 | 现状与根因 | 解决方向与验收标准 |
|---|---|---|---|
| **ISS-04** | **训练队池过小（28 队 / 20.9% Box）且无配置扰动** | 固定 28 队内部自博弈极易过拟合特定速度线与道具；玩家自建队或遇冷门 Reg M-D 宝可梦时缺乏对抗经验。 | 扩充至数百支覆盖主流与变体的 Reg M-D 队池（参考 Ninjask 的 VGCPastes 自动化收集思路），支持合法配招/SP 扰动与对手池多样性采样。 |
| **ISS-05** | **缺少人类高分段回放 BC 热启动管线** | `crates/pkai` 和 `scripts/verify_replays.py` 已支持导出 `.pkai.jsonl.zst` 且有 Rust `ReplayLoader`，但尚未打通「批量拉取真实回放 → 校验导出 → BC 预训练 → R-NaD 微调」训练链路。 | 补充 BC 训练脚本并验证从 BC 权重热启动 R-NaD 能显著加速 Preview 与基础换人/克制收敛。 |
| **ISS-06** | ~~引擎不识别 PS 导出的 `.html` 回放文件~~ **已解决** | 已在 `pokax/pkai/replay.py` 与 `scripts/verify_replays.py` 中支持解析 Showdown `.html`/`.htm` 回放（兼容 `battle-log-data` 与旧版 `class="log"`），并通过单元测试与回放审计。 | — |
| **ISS-07** | ~~缺少一键 `.pkai` 导出入口与反向可视化渲染~~ **已解决** | 已新增双向转换 CLI `scripts/convert_replay.py`（默认 `.pkai.gz` 压缩与 `.pkai` 明文，兼容 `.pkai.jsonl[.zst]`，含语义级 `PkAI -> PS HTML/log` 渲染），并在本地浏览器对战结束后提供 `Export .pkai.gz` 与 `Export .pkai` 一键下载。注：纯 Rust 版反向渲染器后续可按需上提至上游 `pokax/pkai`。 | — |
| **ISS-08** | **评测体系过弱，缺少 Elo 联赛与强启发式/可剥削度基准** | 自动评估仅打 `Random` 和 `MaxDamage`，无法衡量战术提升，也测不出循环或可剥削度。 | 接入历史检查点 Elo 阶梯、带精确伤害/换人逻辑的强规则对手、以及近似 Best-Response 可剥削度评估。 |
| **ISS-09** | **离线引擎 CTS `maybeDisabled`（封印）存在训练-部署信息差** | 离线 Rust 引擎按真值屏蔽被封印招式，而真实 Showdown CTS 仅在玩家误点后返回 `[Unavailable choice]` 才暴露（部署端靠 `ps_bridge.py` 回滚重试补救）。 | 参考 Ninjask `check_player_choices` 设计，提供按玩家可见视角的合法动作掩码 + 引擎内拒绝并揭示状态的重选机制。 |
| **ISS-10** | **公网 Showdown 鉴权与天梯实战尚未联调** | 当前仅本地私有 Showdown 服务端跑通端到端实战，公网 `play.pokemonshowdown.com` 账号登录、天梯排队与赛制匹配尚未真机验证。 | 准备独立测试 Bot 账号完成公网约战与天梯闭环实测并记录日志。 |

### P2：高阶能力、双打扩展与工程加固（含 Ninjask 借鉴项）

| 编号 | 问题 | 现状与根因 | 解决方向与验收标准 |
|---|---|---|---|
| **ISS-11** | **缺少 `Tracker → Battle` 世界重建（无法做不完全信息搜索）** | Belief 头目前只做共享主干辅助损失，推理期纯靠单步网络前向直觉，无法针对隐藏道具/招式/残局做前瞻搜索。 | 借鉴 Ninjask `src/world.rs` 实现 `World::from_view(tracker, assumptions) -> Battle`，并配套 `world_check` 验证真值假设下与真实战斗一致，为 ISMCTS / ReBeL 铺路。 |
| **ISS-12** | **物理特征层未复用真引擎精确伤害与出手序计算** | `rust/src/physics.rs` 为近似特征估算，未直接调用引擎 `damage` 管线，无法给出精确 16 档乱数/暴击/确杀率。 | 借鉴 Ninjask `src/calc.rs` 直接复用引擎伤害/速度逻辑输出精确分布，并用类似 `damage_check` 的大规模实测断言零漂移。 |
| **ISS-13** | **差分测试缺少混沌交互、成对覆盖、分布检验与重构指纹** | 现有 `verify_parity.py` / `fuzz_parity.py` 依赖常规随机与固定夹具，难以高效撞出低概率复杂交互 bug，重构时缺乏零行为漂移指纹锁。 | 补齐 `check_chaos`、`check_pairs`、`check_choices`、分布级 χ² + FDR 检验以及 2,000 局确定性 `fingerprint` 哈希检查。 |
| **ISS-14** | **VGC 双打（`doubles_64/`）完全未实现** | `pokax/` 仅有 `singles_63/`；Champions 竞技核心之一的双打 6 选 4 引擎、联合动作空间与网络头均为空白。 | 在 `pokax/doubles_64/` 与 Rust 引擎中扩展双打站位、AOE 分摊、目标选择与联合动作编解码（复用 `crates/pkai` 已有双打协议）。 |
| **ISS-15** | **缺少精确回合概率分支枚举（残局求解器基础）** | 引擎仅支持 PRNG 采样推进，无法无采样精确展开单回合所有随机结局。 | 参考 Ninjask `Battle::enumerate_outcomes` + `state_key` 等价状态合并，支持残局精确期望评估。 |
| **ISS-16** | **分发门槛高：首次运行需本地安装 Rust 工具链编译** | `./play-local` 虽然能自动调用 `maturin develop --release`，但对没有 Rust/cargo 的普通玩家仍有环境门槛。 | 参考 Ninjask 用 GitHub Actions 构建跨平台 CPython `abi3` 预编译 wheel（Linux/macOS/Windows），让 `./play-local` 优先拉取预编译包。 |

---

## 3. 专题：PS HTML 回放与 `.pkai` 格式等价性及双向转换

### 3.1 PS 导出的 `.html` 回放能否识别？
- **已支持**：`pokax.pkai.extract_showdown_html_replay` / `load_showdown_replay`、`scripts/verify_replays.py` 与 `scripts/convert_replay.py` 均已支持解析 Showdown 本地下载的 `.html`/`.htm` 回放（提取 `<script type="text/plain" class="battle-log-data">` 或旧版 `class="log"` 并反转义 `\/` → `/`）。

### 3.2 `.pkai` 导出与互转入口
- **命令行互转**：`scripts/convert_replay.py` 支持 `.html`/`.json`/`.log` → `.pkai.gz`（默认，gzip 压缩）/ `.pkai`（明文 JSONL，兼容 `.pkai.jsonl[.zst]`），以及 `.pkai`/`.pkai.gz` → 可播放 Showdown `.html` / `.log`。
- **本地浏览器导出**：本地对战结束后，结果栏提供 `Export .pkai.gz` 与 `Export .pkai` 下载按钮（通过 `/export-pkai/<room_id>.pkai[.gz]` 实时转换导出）。

### 3.3 `.pkai` 与 PS 协议是否等价？能否双向转换？

**结论：二者在「战斗状态机与 AI 决策语义」上等价，但不是字节级 1:1 无损等价。**

| 转换方向 | 当前状态 | 等价性与保真边界 |
|---|---|---|
| **PS (`.html`/`.json`/`.log`) → `.pkai`** | **已实现**（支持 `.html`/`.json`/`.log`） | **决策与状态转移严格等价**：完整保留双端观测、稳定 `mon_id ∈ 0..5`、招式/HP/状态/能力变化/天气/场地/侧场/Mega/Mega-Z/Tera/Illusion/Transform/Revive/Request/Choice/胜负。<br>**有意丢弃（不可逆）**：聊天文本（`\|c\|`）、进出房（`\|j\|`/`\|l\|`）、时间戳（`\|t:\|`）、头像/评分 HTML（`\|raw\|`）、纯展示提示（`\|-hint\|`/`\|-message\|`）。 |
| **`.pkai` → PS 协议 / `.html`** | **已实现**（Python 语义渲染器 `pokax.pkai.pkai_to_showdown_lines` + `render_showdown_html`） | **语义等价的有损重建**：可将 `.pkai` 重新渲染成合法 Showdown 协议并套用回放 HTML 外壳，直接拖进 Showdown 浏览器可视化复盘引擎自博弈录像，并能再次通过 Rust `ShowdownAdapter` + `Tracker` 零误差往返校验。<br>**反例（无法 1:1 还原）**：无法复原原局聊天、时间戳、部分未落盘的展示昵称/装饰文本、观战视角原本隐藏的真实 HP 分母，以及 Showdown 原生复合消息的逐字措辞。 |

---

## 4. 专题：从 Ninjask 还能学到什么？（对比 `/home/myo/Desktop/Ninjask`）

`pokax` 早期架构已吸收了 Ninjask 的固定 Showdown 导出 JSON、诚实支持度闸门（`Generic / Implemented / Unsupported`）、`SodiumRNG` 逐字节对齐与 Rayon 批量并行思路。对照 `/home/myo/Desktop/Ninjask` 源码与文档，以下 **8 项高价值能力** 是 `pokax` 尚未实现的：

1. **视角世界重建（`src/world.rs` + `world_check.py`）**：由单个玩家的 `Tracker` 公开视角 + 对手隐藏集合假设直接构造可推演的 `Battle` 实例，并有自动化测试证明真值假设下与真实战斗完全一致。这是把 `pokax` 从「纯策略网络直觉」升级到「Belief + 信息集搜索」的必需接口。
2. **零漂移精确计算器（`src/calc.rs` + `examples/damage_check.rs`）**：直接复用战斗主循环的伤害与速度代码输出全部 16 档乱数、暴击、多段命中、确杀率与出手顺序概率，并用 99,176 次实测命中证明 0 越界；明显强于 `pokax` 当前的近似 `physics.rs`。
3. **严格玩家视角合法选择（消除 CTS 信息泄露）**：按玩家可见信息而非上帝视角枚举合法动作（保留被对方隐藏封印的招式），选到时像 Showdown 一样在引擎内拒收并揭露禁用，彻底抹平离线训练与线上 CTS 对战的微小信息差。
4. **高密度差分验证套件**：
   - `check_chaos.py`：把幻觉、变身、特性互换、反射属性、灭亡之歌、预知未来、接棒、复生祈祷等高耦合机制集中到同队高压轰炸；
   - `check_pairs.py` + `report_coverage.py`：成对覆盖复杂机制并定位随机测试盲区；
   - `check_choices.py`：专门校验拒收/重复/残缺/非法选择字符串与错误文案；
   - `verify_engine.py`：通过 `from_projection` 导入 Showdown 状态快照，对随机结局做 χ² + FDR 分布一致性统计检验；
   - `examples/fingerprint.rs`：2,000 局确定性重构指纹哈希，防止性能优化引入隐蔽语义漂移。
5. **无 PRNG 精确随机结局枚举（`src/battle/enumerate.rs` + `state_key.rs`）**：克隆展开回合所有概率分支并合并等价状态，适合单打残局精确求解与期望值分析。
6. **双打 VGC 引擎与真实赛事队池管理**：完整的 6 选 4 双打机制实现、`Dex.team_problems(team)` 诊断接口，以及 766 支 VGCPastes 真实赛事队池抓取与维护脚本（`scripts/build_vgcpastes_pool.py`）。
7. **基于指令数（`callgrind`）的性能与保真度消融方法论（`research/README.md`）**：量化证明“牺牲引擎还原度换来的端到端训练加速不到 1%，却会让局部对局胜率漂移高达 29 个百分点”，为坚持 100% 精确核心提供硬数据支撑。
8. **跨平台预编译 `abi3` Wheel 分发**：通过 CI 发布覆盖多平台的稳定 ABI wheel，消除普通用户使用 Rust 引擎的编译门槛。
