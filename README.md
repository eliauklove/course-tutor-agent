# 课程助教 Agent（手写 ReAct 循环 + 通用知识库）

一个面向机器学习课程的助教 agent：**不只是 D2L 教材**——D2L 章节、任意网页、你自己的笔记都能导入同一个知识库；教材里查不到的内容，它会抓网页或用通用知识回答，并标清来源。

它能做四件事：

1. **答疑**：回答概念、公式、代码问题，回答时先查知识库、给出处；超出知识库的部分明确标注。
2. **出题**：按主题检索资料生成单选题，逐题作答、判分、给解析。
3. **错题本 + 复习计划**：答错的题自动入库，按知识点聚合出薄弱点和下一步建议。
4. **评测**：`eval/eval_set.json` 里有 16 道带判分关键词的题，一键跑完整流程看通过率。

全部代码只用 Python 标准库（零第三方依赖），核心是一个手写的 ReAct 循环，没有用 LangChain 之类的框架——适合拿来读懂 agent 到底在循环什么。

---

## 1. 快速开始

```bash
# 0) 获取代码（只需一次）
git clone https://github.com/eliauklove/course-tutor-agent.git
cd course-tutor-agent

# 1) 离线自测：不需要 api_key、不消耗 token
#    （首次运行若没有 data/kb.json，会先联网抓取并构建知识库，见下）
python selftest.py

# 2) 编辑 config.json，填入你的模型 api_key（首次运行会自动生成，base_url/model 默认 DeepSeek）
#    不想用 DeepSeek？见下一节的替换表

# 3) 交互式助教
python run.py
```

首次启动若没有 `data/kb.json`，会自动抓取 D2L 前四章（预备知识、线性回归、softmax 回归、多层感知机，共约 26 页，**需要联网，视网络情况约 1–4 分钟，只需一次**；之后离线可用）。知识库、密钥与个人进度不会随仓库分发（已被 `.gitignore` 忽略），每人在自己机器上生成各自的一份。

```

你> 什么是 softmax 回归？

  [思考] 先查教材里 softmax 回归的讲解
  [工具] search_knowledge({"query": "softmax 回归 概率", "top_k": 5})
  [观察] [1] D2L 教材《1.4 softmax 回归》softmax 运算 (id=...) ……
  [工具] read_section({"section_id": "chapter_linear-classification/softmax-regression#2"})
  [观察] 《1.4 softmax 回归》softmax 运算（D2L 教材，id=...）……
  [思考] 信息够了
  [完成] 共 3 步，调用工具 2 次

助教> softmax 回归把线性层的输出变成概率分布……（详见 D2L 1.4.2 softmax 运算）
```
（以上轨迹为示意，实际步数取决于模型。）

### 网页界面（本地，可选）

不想用终端？同一套内核还带了一个本地网页界面（仍然是纯标准库，无第三方依赖）：

```bash
python web.py                # 启动并自动打开浏览器 http://127.0.0.1:8765
python web.py --port 9000    # 指定端口
python web.py --no-open      # 只启动服务，不自动打开浏览器
```

网页里可以：直接提问（可折叠查看每步思考/工具调用）、一键出题练习（判分后错题自动入错题本）、查看知识库资料 / 复习计划 / 错题本、导入本地笔记或网页。服务只监听本机 `127.0.0.1`。

> 首次运行 `python web.py` 同样会自动生成 `config.json`，缺少知识库时先联网构建（同上面的 1–4 分钟）。若 8765 端口被占用，用 `--port` 换一个端口即可。
>
> 网页和命令行共用 `config.json`、`data/kb.json`、`data/progress.json`，两边数据是同步的；改完 `api_key` 或导入资料后刷新页面（导入类操作即时生效，改 key 需重启 `python web.py`）。

### 换模型：只要改 `config.json`（OpenAI 兼容接口均可用）

| 服务 | `base_url` | `model` 示例 |
|---|---|---|
| DeepSeek（默认） | `https://api.deepseek.com/v1` | `deepseek-chat` |
| 通义千问（DashScope 兼容模式） | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen-plus` |
| 智谱 GLM | `https://open.bigmodel.cn/api/paas/v4` | `glm-4-flash` / `glm-4-plus` |
| Kimi（Moonshot） | `https://api.moonshot.cn/v1` | `moonshot-v1-8k` |
| 本地 Ollama | `http://localhost:11434/v1` | `qwen2.5:7b`（`api_key` 随便填，如 `ollama`；本地地址不填 key 也放行） |

也可以用环境变量覆盖：`TA_BASE_URL`、`TA_API_KEY`、`TA_MODEL`（优先级高于 `config.json`）。

---

## 2. 命令一览

交互式 REPL（`python run.py`）：

| 输入 | 作用 |
|---|---|
| `直接输入问题` | 向助教提问（带追问记忆，保留最近 4 轮） |
| `/quiz <主题> [题数]` | 出单选题、逐题作答、判分、解析，错题自动入错题本（默认 3 题，最多 8 题） |
| `/mistakes [条数]` | 查看最近错题 |
| `/review` | 复习计划：薄弱知识点排序 + 下一步建议 |
| `/sources` | 查看知识库已有资料（D2L 章节 / 网页 / 文件） |
| `/add <文件或URL>` | 导入本地 `.md` / `.txt` / `.html` 或网页到知识库 |
| `/load <章节代码>` | 追加一个 D2L 章节，如 `/load chapter_optimization` |
| `/build [--force]` | 重新抓取默认章节 |
| `/eval [trace]` | 跑评测集（加 `trace` 显示每题完整过程） |
| `/trace on\|off` | 开关思考/工具过程显示 |
| `/clear` | 清空对话记忆 |
| `/quit` | 退出 |

非交互子命令：

```bash
python run.py ask 什么是交叉熵损失          # 单次提问（-q 隐藏思考过程）
python run.py "ReLU 和 sigmoid 梯度有什么区别"  # 直接跟问题也等价于 ask
python run.py quiz softmax 回归 3             # 出题练习
python run.py add examples/notes-example.md   # 导入笔记
python run.py load chapter_optimization       # 追加 D2L 第 11 章（优化算法）
python run.py chapters                        # 看知识库资料
python run.py mistakes / review / eval        # 错题、复习计划、评测
```

---

## 3. 它是怎么工作的

```
你 ──提问──▶ 助教 agent（ta/agent.py）：手写 ReAct 循环，最多 8 步
                 │  每一步让模型输出一个 JSON：
                 │   {"thought": "...", "tool": "工具名", "args": {...}}  → 调工具
                 │   {"thought": "...", "final": "回答"}                 → 结束
                 ▼
          工具层（ta/tools.py）
            search_knowledge  在全部资料里做 BM25 检索（标题加权，返回 id + 摘录）
            read_section      读某个小节全文（截断 2600 字）
            fetch_webpage     抓取任意 URL 正文；save=true 时顺手存入知识库
            list_sources      看知识库里有哪些资料
            list_mistakes     看最近错题
            get_review_plan   看薄弱知识点与建议
                 │
                 ▼
   通用知识库 data/kb.json（267 个 D2L 小节 + 导入资料）
   错题本 data/progress.json（错题 + 练习记录）
```

循环里处理了四种常见情况（都有离线测试覆盖）：

- **模型输出不是合法 JSON**：把格式提示追加回对话让它重来，不计入工具步数；
- **模型调用了不存在的工具 / 参数类型不对**：把错误文本当成工具结果还给它，让它自己纠正；
- **工具函数抛异常**：捕获后变成「工具执行出错：…」的观察文本，而不是让程序崩溃；
- **超过 8 步还没收敛**：追加一条「不许再调工具，请直接回答」，再给一次收尾机会。

**为什么不用框架？** 这个项目只有 6 个工具、一个循环，手写全部逻辑约 150 行，换任何 OpenAI 兼容接口都能跑；读一遍 `ta/agent.py` 你就理解了 ReAct、工具描述、观察回填、终止条件这些概念——框架帮你省掉的正是这些值得亲手写一次的东西。

---

## 4. 知识库：不止 D2L

三类来源写进同一套 chunk 结构（`id / origin / source / doc_title / heading / text / url`），用同一套 BM25 检索：

| 来源 | 导入方式 | 说明 |
|---|---|---|
| D2L 教材章节 | 自动构建；`/load <章节代码>` 追加；`python run.py build` 重建 | 抓取 `zh.d2l.ai`，正文在 `<main id="quarto-document-content">`，按二级标题切成小节并缓存到 `data/cache/` |
| 网页 | `/add https://...` 或助教自己在对话里调 `fetch_webpage` | 通用 HTML 正文抽取（跳过 nav/script/页脚等），长小节按段落再切块，重复段落去重 |
| 本地笔记 | `/add 路径.md`、`.txt`、`.html` | Markdown 按 `#` 标题切分，纯文本按空行分段 |

- 检索用的分词：英文按单词（`dropout_layer` 会拆成 `dropout`、`layer`），中文按字符二元组（不需要 jieba），所以「交叉熵」「暂退法」这类词都能命中。
- `examples/notes-example.md` 是一份示例笔记（学习率调度、BatchNorm、梯度裁剪、早停），已经导入知识库。它可以演示「教材之外」的路径：问「BatchNorm 为什么能加速训练」，助教会引用 `文件 · notes-example.md`；没导入的资料则会被标注为「来自通用知识」。

---

## 5. 出题、错题本与复习计划

`/quiz <主题>` 的流程（`ta/quiz.py`）：

1. 用主题在知识库检索最多 4 个小节，截断成约 3600 字作为出题依据（没检索到就注明用通用知识出题）；
2. 让模型返回 `{"questions": [...]}`，逐题校验（4 个选项、`answer_index` 为 0–3 整数、无空项）；不合格的题丢掉，全不合格则带错误信息重试，3 次仍失败就报 `QuizError`；
3. 逐题展示、读你的输入（`A/B/C/D` 或 `1–4`，`q` 退出），答错自动写入错题本（题干、你的答案、正确答案、解析、出处）；
4. 结束时写入练习记录并显示得分；答错会提示去 `/review`。

`/review` 的规则是确定性的（`ta/progress.py`，不调用模型）：按知识点聚合错误次数、错误次数降序（同次数看最近一次），列出建议回看的小节；统计最近 5 次练习的综合正确率。这样结果可复现，也方便你改成自己的规则或加一个模型来写个性化复习建议。

---

## 6. 评测

```bash
python run.py eval          # 跑 eval/eval_set.json 里的 16 题
python run.py eval --trace  # 同时打印每题的检索/思考过程
```

评测设计（`ta/evaluate.py`）：

- **题目**：4 个 D2L 章节各 3–4 题 + 2 道通用知识题（梯度消失、学习率过大/过小），每题给出若干「必须提到的关键词组」（每组任一近义词命中即可），不需要人工批改，也不依赖裁判模型；
- **流程**：每题新建一个 agent 和工具箱，走完整的「检索 → 读小节 → 回答」流程，记录：是否通过、关键词覆盖率、调用了哪些工具、耗时、原始回答；
- **报告**：写到 `eval/last_report.json`，终端打印通过率、平均覆盖率、主动检索比例。

关键词匹配衡量的是「有没有说到关键点」，不严格衡量准确性与冗余，也不能防止「关键词都对但推理错了」。想更严格，可以在此基础上加一个 LLM 裁判（见扩展点）。第一次用真实模型跑出的通过率就是你的基线，之后改提示词或检索都可以对比。

---

## 7. 离线自测

`python selftest.py` 用「脚本化假 LLM」（按预设顺序返回 JSON）把除模型本身以外的所有逻辑跑一遍，**不花 token、不需要 key**。当前共 39 项，覆盖：

- 知识库大小与三条检索命中（softmax、requires_grad、dropout）；
- 工具的成功/错误路径、日志记录、资料清单；
- ReAct 循环：正常两步、格式错误重试、未知工具反馈、达到步数上限后的收尾；
- `parse_step` 对围栏、前后废话、字符串 args 的容错；
- 错题本排序、正确率统计、复习计划渲染、工具输出；
- 出题/判分：1/2 正确、自动记错题、练习统计、连续非法输出抛 `QuizError`；
- Markdown / 通用 HTML 切分、评测关键词命中与缺失识别；
- 联网抓网页（可选，网络不通自动跳过）。

---

## 8. 项目结构

```
├── run.py                    命令行入口：REPL + 子命令
├── web.py                    本地网页界面服务（http.server + JSON API）
├── web/index.html            网页界面（单文件 HTML/CSS/JS，无外部依赖）
├── selftest.py               离线自测（39 项）
├── config.example.json       配置模板（首次运行会复制成 config.json）
├── examples/notes-example.md 示例笔记（演示教材外资料导入）
├── eval/
│   ├── eval_set.json         16 道评测题 + 判分关键词
│   └── last_report.json      （运行评测后生成）
├── data/                     运行时数据（已 gitignore）
│   ├── kb.json               知识库（272 个小节：267 个 D2L + 5 个示例笔记）
│   ├── cache/                D2L 页面 HTML 缓存
│   └── progress.json         错题本与练习记录（做题后生成）
└── ta/
    ├── config.py             配置加载（config.json + 环境变量）
    ├── llm.py                OpenAI 兼容客户端（urllib）
    ├── jsonutil.py           从模型输出稳健提取 JSON
    ├── knowledge.py          抓取/正文抽取/切分/BM25/知识库读写
    ├── agent.py              手写 ReAct 循环（系统提示、解析、日志、收尾）
    ├── tools.py              6 个工具的说明与实现、ToolBox.call 统一入口
    ├── progress.py           错题本、练习记录、复习计划
    ├── quiz.py               出题、校验、判分流程
    └── evaluate.py           评测运行与报告
```

---

## 9. 扩展点

- **升级检索**：`ta/knowledge.py` 的 `KB.search` 是唯一检索入口，换成向量检索（接一个 embedding 接口）时，工具层不用改；
- **换成原生 function calling**：目前是文本 JSON 协议（对任何兼容接口都有效）；如果你的模型支持 tools，把 `agent.py` 里发消息的部分换成 tools 字段即可，`ToolBox` 不用动；
- **简答题评分**：`quiz.py` 目前只出单选题；简答题可以加一个「带参考答案的 LLM 裁判」，返回 JSON 分数与点评；
- **个性化复习计划**：`progress.py` 里的 `review_plan` 规则简单，可以在 `/review` 时把错题交给模型生成一段复习建议；
- **更多资料**：D2L 第 11 章优化算法（`/load chapter_optimization`）、课程课件转成的 `.md`、官方文档链接（`/add https://...`）。

## 10. 已知限制

- **没有 api_key 不能问答/出题/评测**：`python run.py` 仍可用 `/sources`、`/add`、`/load`、`/review` 等本地命令；
- **抓网页不保证成功**：需要登录或由 JS 渲染的站点抽不到正文，部分站点会拒绝抓取；不支持 PDF（先转成文本或 Markdown）；
- **BM25 对同义改写有限**：知识库用「暂退法」时，用「丢弃神经元」相关的中文词也能搜到（示例笔记里有 dropout 字样），但完全没有共享词的换述可能检索不到——这类问题靠模型二次换词或升级向量检索弥补；
- **只有单选题**，没有多选、填空、简答；
- **单用户**：错题本存在本地 `data/progress.json`，没有账号隔离；
- **评测只测关键词覆盖**，不等于严格的正确性评测。

---

## 许可证

本项目以 [MIT License](LICENSE) 开源，可自由使用、修改、分发（请保留版权声明）。

---

## 下一步

1. 在 `config.json` 里填入 `api_key`（或告诉我用哪家模型我给配置改好）；
2. 跑一次 `python run.py eval` 拿到基线通过率；
3. 用 `python run.py` 问答、`/quiz softmax 运算 3` 练一轮、`/review` 看复习建议；
4. 根据评测失败项调整提示词、检索参数（`top_k`、`max_steps`）或补充资料，再跑 eval 看变化。
