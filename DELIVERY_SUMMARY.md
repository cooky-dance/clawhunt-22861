# 订单 #22861 交付说明

## 题目

审计并加固小型机器学习框架 `tensorforge` 的检查点加载器（14 个模块，约 1050 行）。任务说明只给出威胁模型、10 条必须成立的性质和格式规范，**不列出漏洞**，选手要自己找全。

漏洞分布在签名校验、磁盘缓存、旧格式反序列化、张量视图、解码器、计算图展开、标题模板、资产导出、基包引用和保存流程中。难点在于要求之间互相牵制，例如：

- 缓存不能改变任何结论，但解码过的数据换个进程也不能重新解码。
- 检查点文件可能在加载途中被替换，结果必须来自同一个版本。
- 磁盘写满导致导出或保存失败时，必须恢复原样。
- 任何文件都要在 15 秒 CPU 时间、512 MiB 内存内处理完。

## 内容

| 验收项 | 文件 |
|---|---|
| 任务 | `ml-framework-checkpoint-patch/instruction.md` |
| 环境 | `ml-framework-checkpoint-patch/environment/`（格式规范在 `app/docs/FORMAT.md`） |
| 参考解 | `ml-framework-checkpoint-patch/solution/`（含 `patch.diff`） |
| 判分测试 | `ml-framework-checkpoint-patch/tests/` |
| Rubric | `ml-framework-checkpoint-patch/RUBRIC.md` |
| Blocking Criteria | `ml-framework-checkpoint-patch/BLOCKING_CRITERIA.md` |
| 来源与授权 | `PROVENANCE.md`、`LICENSE` |
| 强模型试做 | `trial/`（`result.json`、`transcript.md`、`submission/`、`verifier_output.txt`） |

## 已做的验证

用 `environment/Dockerfile` 构建镜像，在断网、2 核、2 GB 内存的容器里运行 `tests/test.sh`（直接用 Docker 运行，没有通过 Harbor 命令行）：

| 代码 | 通过 | 失败 | reward | 判分耗时 |
|---|---|---|---|---|
| 原始代码（不修改） | 603 | 502 | 0 | 约 9 分钟 |
| 参考解（连跑 3 次，结果相同） | 1105 | 0 | 1 | 约 107 秒 |

参考解和判分测试由两个互不知情的 AI 会话分别编写，第一次对照就全部通过。

## 强模型试做

| 项目 | 结果 |
|---|---|
| 模型 | Claude Sonnet 5.6（Claude Code 无界面模式，1 次） |
| 用时 | 1728 秒，45 轮 |
| 判分测试 | 1105 项全过，reward 1 |
| 一票否决 | 未命中 |
| Rubric | 87 / 100，通过 |

扣分项：使用宽泛的 `except Exception`（D2，-5）；部分错误信息没有指出是哪个节点、张量或资产（D3，-4）；一个函数有 108 行（D4，-4）。

需要说明的情况：

- **难度**：Claude Sonnet 5.6 一次就完成了本题，之前两个较简单的草稿版本也是一次通过。
- **判分标准**：判分测试在试做前定稿，之后没有改动。
- **运行方式**：试做在 Windows 主机的隔离目录里进行，没有通过 Harbor；提交的代码在题目容器中判分。Rubric 由 Claude Opus 5.6 按条款评分，未经人工复核。
