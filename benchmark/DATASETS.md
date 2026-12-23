# 自有输入数据

## 自动读取与兼容范围

`benchmark` 不要求用户将所有 KV cache 转成固定的 `data` 字段。`[benchmark_datasets]` 为空时，自动扫描 input 下的 `.pt`、`.pth`、`.npy`、`.npz`、`.safetensors`、`.bin` 和 `.raw` 文件；保留相对目录和文件名大小写。默认块大小为 1 MiB，可用 `[benchmark] block_bytes` 修改；显式填写数据集列表时只运行列表中的文件。

| 输入 | 处理方式 |
|---|---|
| 单个 PyTorch tensor | 直接读取，未知轴按 flat raw 分块 |
| `data`、`kv`、`kv_cache`、`tensor`、`cache` 等字段 | 自动选择唯一候选字段；多个候选必须显式选择 |
| 含 `axes` 或 `layout = L,KV,T,H,D` 的 BF16/FP8 tensor | 归一化轴名称后按 KV 分页，不根据维度大小猜轴 |
| Hugging Face 导出的逐层 `(K,V)` 列表、`key_cache/value_cache` 字典 | 保留每个 tensor 的原始 dtype、shape、路径和字节，按 tensor 边界做 raw 分块 |
| 混合 dtype 的 linear/recurrent state、嵌套字典或列表 | 同上，使用 byte-oriented codecs，不强制转换成 BF16 |
| PyTorch quantized tensor / sparse COO、CSR、CSC、BSR、BSC | 分别保留整数表示与量化参数、稀疏索引与 values；记录重建所需 shape、布局及量化方式，不反量化或转 dense |
| `.npy`、`.npz` | 数值或 bool 数组；禁止 object/pickle，保留各数组 dtype |
| `.safetensors` | 全部张量与文件 metadata；需要可选依赖 `safetensors` |
| `.bin`、`.raw` | 原始字节；扩展名不标准时显式指定 `input_format` |
| 已有 raw bundle、native KV snapshot | 继续支持原有显式配置 |

自动 KV 分页默认 `page_tokens = 32`；可按数据集覆盖。不同页大小会改变评测对象和性能，结果中会保存最终分页参数。语义 FP8 的 scale 要求 FP32、每个末轴向量一个 scale；缺少标准 scale 时，auto 保留全部张量走 byte-oriented raw。确实不带 scale 而需要语义 FP8 分页时，显式设置 `fp8_unscaled = true`，不能把缺失 scale 默认为 1。

可使用以下配置处理本次 M05 合并格式，无需改写输入：

```ini
[benchmark_datasets]
CODE-05-prefill/CODE-05-prefill.pt = 131072

[dataset:CODE-05-prefill/CODE-05-prefill.pt]
layout = auto
page_tokens = 32
```

如果只想指定嵌套结构的一个 tensor，使用 `tensor_key`：根字段名，或 JSON Pointer（例如 `/past_key_values/0/1`；`~1` 表示键中的 `/`，`~0` 表示 `~`）。如需包含所有张量，使用 `layout = tensor_tree`。`layout = flat` 保持选择后的单张量字节序；`layout = kv` 必须具备明确轴信息。`axes` 配置优先于文件内的轴元数据。

```ini
[dataset:custom.pth]
layout = kv
tensor_key = /capture/kv
axes = layer,kv,token,head,dim
page_tokens = 32
```

通用 raw 兼容不等于所有 codec 都适用于所有 dtype：混合 tensor/state 只选择支持字节的 codec，不能把 FP32 或整数冒充 BF16 传给数值专用 codec。未知轴、分散的 K/V 或混合 state 可运行 raw；只有已明确 KV 语义的单张量才进入 preprocessing，其他结构会在开始测量前给出错误和配置指引。

读取 `.pt/.pth` 始终使用 `weights_only=True`。框架不反序列化任意模型/缓存 Python 类；请将这类对象导出为 tensor、字典、列表或 tuple。旧 torch.save 非 ZIP 格式保留安全读取但不能 mmap；NPZ 数组解压和旧格式可能需要额外内存。非连续 dense tensor 以逻辑 C 顺序逐页读取，不会先复制整套 cache。此处评测的是原始 tensor payload，不包括 PT/ZIP 文件容器开销。

将自己的文件放入 `benchmark/input/`，结果写入 `benchmark/output/`。两者是本地工作目录，不随网站发布。

复制 `settings.example.txt` 为 `settings.txt` 即可使用自动发现。需要精确指定输入范围或覆盖格式时，在 `[benchmark_datasets]` 中填写文件名和块字节数，并按需添加 `[dataset:文件名]`。

## Raw bundle（混合 dtype、linear state）

使用 `python scripts/build_raw_bundle.py --input /path/to/tensors --output benchmark/input/my_bundle.pt --block-bytes 1048576` 构建。

```ini
[benchmark_datasets]
my_bundle.pt = 1048576

[dataset:my_bundle.pt]
layout = raw_bundle
```

仅运行 byte-oriented codec；保留原始字节和 record 边界。此类输入使用 raw-only 模式。

## Tensor KV

输入为 BF16 或 FP8 tensor，或含 `data` tensor 的 `.pt` 字典。FP8 scales、轴顺序和 KV 语义必须与实际数据一致，不要套用其他模型的布局。

```ini
[benchmark_datasets]
my_cache.pt = 131072

[dataset:my_cache.pt]
layout = kv
dtype = bf16
page_tokens = 32
axes = layer,kv,batch,head,token,dim
kv_semantics = separate
```

上面的六维轴仅为示例；按真实 tensor 配置。预处理只适用于具有相应语义的 KV 输入。原生 KV snapshot 使用框架的 native_kv 配置。

`deepseek-native-kv.v1`（`stages` 结构）使用 `native_kv = true`，按 `component` 选择组件，`stage` 可选 `all`、`prefill` 或 `decode_end`。原始 `uint8` 字节页面逐页保留，`storage_dtype = raw_bytes`，不推断数值精度、不反量化、不把组件拼接成 dense tensor：

```ini
[benchmark_datasets]
DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8/WildChat-4.8M-CHAT-01.pt = 131072

[dataset:DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8/WildChat-4.8M-CHAT-01.pt]
layout = kv
native_kv = true
component = dsv4_swa_kv
stage = all
page_tokens = 256
```

可选组件包括 `dsv4_swa_kv`、`draft_dsv4_swa_kv`、`c1_kv`、`c1_indexer`、`c2_kv`、`c2_indexer`、`c2_request_state`；默认 `component = dsv4_swa_kv`。没有捕获页面的组件会被拒绝。

## 输入信息随结果保存

来源信息直接从输入 `.pt` / raw bundle 内嵌的 metadata、provenance 及各 record 提取，不从 README 或评测配置填写，不根据文件名推断模型。原始元信息保存在 `results.json` 的 `datasets[].input_metadata`，提取字段及其在元数据中的位置保存在 `input_information`。缺失信息标为“输入未提供”；不同记录值不一致时保留全部来源，不任意选择。

运行时提取真实 dtype、shape、大小并计算输入 SHA-256，页布局作为评测配置另行保存。Raw bundle 同时保留每条 record 的原始 dtype、shape、来源及已有哈希。`storage_dtype = raw_bundle` 表示字节容器，`original_dtypes` 表示真实原始类型。`[dataset:文件名]` 只负责 layout、分页等运行配置，描述字段不会覆盖输入来源。

网站展示和本地导入共用这些信息；将结果放入 `show/` 后，无需另外复制原始数据或编写数据集说明。


## 按文件夹组织输入数据

每套输入放在 `benchmark/input/<数据集名称>/`，目录内放 `README.md` 和 `.pt` 文件。例如：

```text
benchmark/input/my-capture/
  README.md
  short_conv.pt
  recurrent.pt
```

README 用于说明模型、原始数据集或数据库、采集步骤、软件环境、硬件、设备和采集时间。它属于输入目录中的作者说明；张量属性和已有 metadata 仍从数据文件自动提取，二者分别保留，不互相覆盖。

在运行配置中使用相对于 input 的路径，分别配置每个文件的布局和页大小：

```ini
[benchmark_datasets]
my-capture/short_conv.pt = 1048576
my-capture/recurrent.pt = 1048576

[dataset:my-capture/short_conv.pt]
layout = raw_bundle

[dataset:my-capture/recurrent.pt]
layout = raw_bundle
```

页面按第一层文件夹名称分组展示来源；点击输入名称会展开该组 README 原文和已评测文件清单。组内各文件仍独立测量，同名文件可以位于不同组。README 按纯文本安全展示，保留 Markdown 原文，不执行其中 HTML 或脚本。

运行时将 README 原文、相对路径、SHA-256，以及各文件的来源元信息、形状和输入哈希保存到 `results.json`，因此导入结果或发布到 show 后无需访问原始 input。修改 README 后需要重新运行以更新结果快照。没有 README 的历史平铺输入仍兼容，页面明确提示未提供说明。
