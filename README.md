# TransformerLab

一个cs336的lab1，额外实现了将实现的模型通过vllm部署到本地的export_vllm.py与训练/部署/推理的bash脚本

**使用原版框架**实现了 BPE 分词器、编码器、解码器、Transformer 语言模型和 Muon 训练
优化器。当前模块包括：

- `src/cs336/tokenizer.py`：BPE 训练、预分词、merge 学习与结果保存。
- `src/cs336/encoder.py`：将文本转换为 token ID。
- `src/cs336/decoder.py`：将 token ID 还原为文本。
- `src/cs336/model.py`：带 RoPE、RMSNorm、因果注意力和 SwiGLU 的
  decoder-only Transformer 语言模型。
- `src/cs336/optimizer.py`：面向二维权重的 Muon 优化器、非矩阵参数的自适应
  回退，以及线性 warmup + 余弦退火学习率调度。
- `src/cs336/train.py`：二进制 token 缓存、内存映射采样、训练循环、验证、
  梯度裁剪和 checkpoint 保存/恢复。
- `src/cs336/inference.py`：加载训练 checkpoint，执行贪心或随机采样文本生成。
- `src/cs336/export_vllm.py`：将训练 checkpoint 转换为 vLLM 可读取的 Hugging
  Face Llama 模型目录。
- `src/cs336/kvcache.py`：KV cache 的追加、长度和内存统计。

以下命令均在项目根目录运行。
训练语料文件过大，无法推送到github。训练bpe分词器与transformer需要且仅需要在本地根目录新建data文件夹存放训练需要的的txt文件。

## 环境

项目使用 Python 3.14 和 `uv`：

```bash
uv sync
```

如果当前环境已经创建 `.venv`，也可以直接使用：

```bash
source .venv/bin/activate
python -c "import cs336"
```

## 测试

测试使用 `pytest`，测试数据、参考结果和快照已放在 `tests/fixtures/` 与
`tests/_snapshots/` 中，无需提前准备 `data/` 目录。首次运行前先同步依赖：

```bash
uv sync
```

运行完整测试套件：

```bash
uv run pytest
```

常用测试文件及其覆盖范围：

- `tests/test_train_bpe.py`：BPE 训练、训练速度和特殊 token。
- `tests/test_tokenizer.py`：编解码往返、GPT-2 参考实现对齐和内存占用。
- `tests/test_model.py`：RMSNorm、RoPE、Transformer 前向/反向及因果掩码。
- `tests/test_optimizer.py`：Muon 优化器和学习率调度。
- `tests/test_train.py`：训练数据采样、token 缓存和 checkpoint 恢复。
- `tests/test_inference.py`、`tests/test_kvcache.py`：文本生成与 KV cache。
- `tests/test_export_vllm.py`：vLLM/Llama 模型目录导出。

只运行一个测试文件：

```bash
uv run pytest tests/test_model.py
```

只运行一个测试用例：

```bash
uv run pytest tests/test_tokenizer.py::test_roundtrip_ascii_string
```

显示每个用例的结果，并在第一次失败时停止：

```bash
uv run pytest -vv -x
```

如果已经激活 `.venv`，也可以将上述命令中的 `uv run pytest` 替换为
`pytest`。

## 训练 BPE

当前训练入口使用：

```python
PATH = "data/TinyStoriesV2-GPT4-train.txt"
VOCAB_SIZE = 10000
NUM_PROCESSES = 4
SPECIAL_TOKENS = ["<|endoftext|>"]
```

运行完整bpe训练：

```bash
uv run python -m cs336.tokenizer
```

## 训练 Transformer 模型

使用训练脚本start_training.sh启动transformer神经网络训练，-- 后会解析最后一次生效的训练参数，并据此生成 vLLM 导出模型名，例如：pilot-lr1e-3-bs16-ctx128-d512-l6-h8-do0.1-wu500-steps1000

对应导出目录为：exports/pilot-lr1e-3-bs16-ctx128-d512-l6-h8-do0.1-wu500-steps1000-vllm/

使用方式：
```bash
./src/start_training.sh --session pilot -- \
  --max-learning-rate 1e-3 \
  --batch-size 16 \
  --context-length 128 \
  --d-model 512 \
  --num-layers 6 \
  --num-heads 8 \
  --dropout 0.1 \
  --max-steps 1000
```

## 导出到 vLLM并部署

请通过nvidia-smi确定本地确有空闲的英伟达显卡部署模型
通过./src/init_vllm.sh tinystories-a100-20k（此处tinystories-a100-20k可以替换为任意想要到处的模型名称）部署vllm服务

## 模型推理

通过./src/inference.sh "Once upon a time"（此处Once upon a time可替换为任意提示词）启动续写服务
