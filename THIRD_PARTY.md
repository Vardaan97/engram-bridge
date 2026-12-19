# Third-party notices

The [Apache-2.0 licence](LICENSE) covers this project's code. The experiments use the following upstream work. No model weights, upstream inference files, tokenisers, corpus archives or library distributions are bundled.

## Models and reference implementations

| Source | Credit and licence | Use |
|---|---|---|
| [DeepSeek-V4.1-Flash-1214 at 1589ebaa](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/LICENSE) | Copyright (c) 2023 DeepSeek, MIT | Donor config, tokeniser, shards 47 and 48, and reference behaviour from `inference/engram.py` and `inference/model.py`. The bridge implements CPU lookup and compares it against separately obtained source. |
| [Qwen4-35B-A3B at c93e56b8](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/LICENSE) | Copyright 2026 Alibaba Cloud, Apache-2.0 | Frozen recipient, compatibility tokeniser, config and BF16 text weights. |
| [deepseek-ai/Engram](https://github.com/deepseek-ai/Engram/blob/main/LICENSE) | Copyright (c) 2023 DeepSeek, Apache-2.0 | Reference demo for hashed conditional memory. |

## Data

The [first-stage manifest](manifests/data-manifest.json) and [confirmation corpus manifest](manifests/phase2-manifest.json) give source URLs, versions, byte counts, hashes and credits. Text was selected, split into document-local windows and tokenised. The QA probes omit the reference passage. Released evaluation records include identifiers, attribution metadata, predictions and scores.

| Material | Attribution | Terms recorded for the input |
|---|---|---|
| WikiText-103 raw via Salesforce and English and Hindi Wikipedia, 1 November 2023 dumps | WikiText contributors and the respective Wikipedia article contributors | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| SQuAD 1.1 validation | Rajpurkar et al. and the underlying Wikipedia contributors | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| Natural Questions Open validation | Google Research, Lee et al. | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) per the NQ-Open dataset card |
| OPUS Global Voices 2018Q4, English and Hindi, evaluation only | Original article authors and translators, OPUS, Tiedemann (2012) | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| CPython 3.12.8 standard library | Python Software Foundation and contributors | [PSF License v2](https://docs.python.org/3.12/license.html) and notices in the source archive |
| Django 5.1.5, evaluation only | Django Software Foundation and individual contributors | [BSD-3-Clause](https://github.com/django/django/blob/5.1.5/LICENSE) |

For article-level credit, keep the article URL, author and translator names with any reused OPUS text. The [external corpus builder](bridge/add_external.py) records the URL, archive member and available credits in `eval.json`. The corresponding loss records retain that metadata. Preserve source licences, acknowledgements, modification notices and applicable share-alike terms when redistributing source material.

## Dependencies

The [Stage 1 environment](results/stage1/environment.txt), [2D environment](results/phase2d/final/environment.txt) and [setup script](bridge/setup2e.sh) record versions. Hugging Face Transformers, Tokenizers, Safetensors, huggingface_hub, Apache Arrow (PyArrow) and einops use Apache-2.0. PyTorch, NumPy and SymPy use BSD-style licences. Flash Linear Attention and its core package, Triton and the optional tiktoken dependency use MIT. GPU runs also rely on NVIDIA software under its upstream terms. Optional tokeniser comparisons require separately obtained model files and tools, each subject to its own terms.

## DeepSeek MIT notice

Copyright (c) 2023 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
