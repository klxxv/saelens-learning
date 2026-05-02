# SAELens 学习项目

> **目标**: 系统学习 SAELens 库，从加载预训练 SAE 到训练自定义 SAE
> **覆盖模型**: Llama 3, Qwen 3, DeepSeek V4, Gemma 4

---

## 学习路线

### Phase 1: 加载预训练 SAE（入门）

```python
from sae_lens import SAE
from transformer_lens import HookedTransformer

# 加载模型
model = HookedTransformer.from_pretrained("meta-llama/Meta-Llama-3-8B")

# 加载预训练 SAE
sae, cfg_dict, sparsity = SAE.from_pretrained(
    release="llama-scope-8b",
    sae_id="blocks.12.hook_resid_post",
    device="cuda",
)
```

### Phase 2: 多模型 SAE 加载

| 模型 | SAE 套件 | 来源 |
|------|----------|------|
| **Llama 3** | LlamaScope (32k/131k) | `fnlp/Llama3_1-8B-Base-LXA-32x` |
| **Qwen 3** | QwenScope (32k/64k/80k/128k) | `Qwen/SAE-Res-...` |
| **DeepSeek V4** | DeepSeek SAE | `deepseek_r1` conversion |
| **Gemma 4** | Gemma Scope 2 | `google/gemma-scope-2-...` |

### Phase 3: 特征分析
- Feature dashboard
- Logit attribution
- Feature steering
- Auto-interpretability

### Phase 4: 训练自定义 SAE
- SAELens `LanguageModelSAERunnerConfig`
- 调参: expansion factor, L1 coefficient, warmup

---

## 参考

- [SAELens Docs](https://jbloomaus.github.io/SAELens/)
- [Pretrained SAEs 目录](https://decoderesearch.github.io/SAELens/v6.37.7/pretrained_saes/)
- [SAELens GitHub](https://github.com/decoderesearch/SAELens)
