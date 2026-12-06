---
layout: home

hero:
  name: vLLM 推理引擎学习
  text: 从基础数学到推理系统
  tagline: 一套按依赖顺序编排的中文课程
  actions:
    - theme: brand
      text: 开始学习
      link: /basics/
---

## 课程目录

1. [基础数学](/basics/numbers)  
   四则运算、分数、负数、乘方、开方、指数、对数、求和符号、代数式、函数、三角函数。

2. [线性代数](/linear-algebra/tensors)  
   标量、向量、矩阵、点积、矩阵乘法、转置、广播。推理代码中大部分形状问题都在这一章。

3. [Transformer](/transformer/embedding)  
   Embedding、自注意力、多头注意力、位置编码、前馈网络、GQA 与 MoE。

4. [推理系统](/inference/prefill-decode)  
   自回归生成、prefill 与 decode、KV cache、PagedAttention、连续批处理、采样、性能模型。

5. [vLLM](/vllm/architecture)  
   架构与执行流程、Git、GitHub、团队协作。

6. [vLLM Ascend](/vllm-ascend/overview)  
   Platform 插件、Attention 后端、自定义算子、量化、项目规范、测试与 CI、提交 PR。

## 前置要求

- 会一点 Python：变量、循环、函数、列表。
- 需要的数学在课程中补齐。
- 有一台能上网的电脑。浏览器可以运行课程中的 Python 练习。

## 使用方式

每节包含三部分：讲解、例题、练习。练习的答案默认折叠，建议先自己写，再展开对照。

标注「代码」的练习可以在浏览器中直接运行 Python 3.12，不需要安装任何软件。首次运行需要下载运行时，之后会缓存。

## 关于 vllm-ascend

vllm-ascend 是 vLLM 的昇腾 NPU 硬件插件。本课程的最终目标是能够在这个项目中阅读代码、提交 PR，并参与代码评审。前面各章都是为此准备的基础。
