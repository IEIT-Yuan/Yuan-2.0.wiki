# Welcome to the Yuan-2.0 wiki!
## 持续更新🔥🔥🔥
- [2024-04-23] [新版 2B 模型发布：Yuan2-2B-Mars-hf](https://huggingface.co/IEITYuan/Yuan2-2B-Mars-hf)：模型新增Java、C++、Go编程语言的代码生成能力;支持通过调用API工具进行数值计算，并在输出内容方面进行安全性增强，以及强化模型价值观对齐能力。同时发布GGUF版本 [Yuan2-2B-Mars-hf-GGUF](https://huggingface.co/IEITYuan/Yuan2-2B-Mars-hf-GGUF)，支持使用CPU、GPU、iGPU（Intel AI PC）进行推理加速。
- [2024-03-29] [增加用vLLM部署2B模型](https://github.com/IEI-mjx/Yuan-2.0/blob/main/3rdparty/vllm/README_yuan_vllm.md),详请参见本页中的章节
- [2024-02-29] [新版 2B 模型发布：Yuan2-2B-Februa-hf](https://huggingface.co/IEITYuan/Yuan2-2B-Februa-hf)：新版本的Yuan2-2B模型在数学、代码任务精度上均取得了明显提升。具体评测结果，HumanEval精度从 61.5% 提升至 62.8%，GSM8K的测试精度从 70.2% 提升至 77.7% 。
- [2024-02-04] [增加用 TensorRT-LLM & Triton Server 部署2B模型](https://github.com/IEI-mjx/Yuan-2.0/blob/main/3rdparty/TensorRT-LLM/README_Yuan.md),详请参见本页中的章节
- [2024-01-24] [源2.0适配FastChat框架](https://github.com/lm-sys/FastChat/blob/main/docs/model_support.md)，支持最新[对话模板](https://huggingface.co/IEITYuan/Yuan2-2B-Janus-hf/blob/main/tokenizer_config.json#L6)：FastChat是一个用于训练、部署和评估基于大型语言模型的开放平台。用户可以基于FastChat框架更快、更灵活地使用源2.0大模型。
- [2024-01-13] [新版 2B 模型发布：Yuan2-2B-Janus-hf](https://huggingface.co/IEITYuan/Yuan2-2B-Janus-hf)：从评测结果上来看，新版本的Yuan2-2B模型在推理、代码、对话等领域，均取得了显著的成果。准确率方面，HumanEval的评测结果从54.9%提升至61.5%，GSM8K的评测结果从66.6%提升至70.2% 。
- [2024-01-04] [使用 源Chat(YuanChat) 搭建对话应用](https://github.com/IEIT-Yuan/YuanChat/tree/main):源Chat 是Yuan-2.0 项目的一部分, 作为Yuan-2.0的一个客户端应用. 源Chat 提供了一种简单的交互方式，可以让用户很轻松的使用 Yuan-2.0, 用户可以很方便的进行测试以及使用。
- [2024-01-02] [增加 Hugging Face 版本模型下载链接](https://github.com/IEIT-Yuan/Yuan-2.0?tab=readme-ov-file#hugging-face%E7%89%88%E6%9C%AC-),详情参见本页中的章节。
## 介绍
源2.0 是浪潮信息发布的新一代基础语言大模型。我们开源了全部的3个模型源2.0-102B，源2.0-51B和源2.0-2B。并且我们提供了预训练，微调，推理服务的相关脚本，以供研发人员做进一步的开发。源2.0是在源1.0的基础上，利用更多样的高质量预训练数据和指令微调数据集，令模型在语义、数学、推理、代码、知识等不同方面具备更强的理解能力。

-----

对本仓库源码的使用遵循开源许可协议 **Apache 2.0**。

源2.0模型支持商用，不需要申请授权，请您了解并遵循[《源2.0模型许可协议》](./LICENSE-Yuan)，勿将开源模型和代码及基于开源项目产生的衍生物用于任何可能给国家和社会带来危害的用途以及用于任何未经过安全评估和备案的服务。

尽管模型在训练时我们已采取措施尽力确保数据的合规性和准确性，但模型参数量巨大且受概率随机性因素影响，我们无法保证输出内容的准确性，且模型易被输入指令所误导，本项目不承担开源模型和代码导致的数据安全、舆情风险或发生任何模型被误导、滥用、传播、不当利用而产生的风险和责任。**您将对通过使用、复制、分发和修改模型等方式利用该开源项目所产生的风险与后果，独自承担全部责任。**