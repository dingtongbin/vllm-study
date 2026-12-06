import { defineConfig } from 'vitepress'

export default defineConfig({
  lang: 'zh-CN',
  title: 'vLLM 推理引擎学习',
  description: '从基础数学到 vLLM 与 vllm-ascend 的中文课程',
  base: '/vllm-study/',
  cleanUrls: true,
  lastUpdated: false,
  head: [
    ['meta', { name: 'theme-color', content: '#2f6b64' }],
  ],
  markdown: {
    lineNumbers: true,
    theme: { light: 'github-light', dark: 'github-dark-dimmed' },
  },
  themeConfig: {
    logo: { light: '/logo.svg', dark: '/logo.svg' },
    siteTitle: 'vLLM 推理引擎学习',
    nav: [
      { text: '基础数学', link: '/basics/numbers' },
      { text: '线性代数', link: '/linear-algebra/tensors' },
      { text: 'Transformer', link: '/transformer/embedding' },
      { text: 'vLLM', link: '/vllm/architecture' },
      { text: '测试与生产', link: '/testing/metrics' },
      { text: 'vLLM Ascend', link: '/vllm-ascend/overview' },
    ],
    sidebar: {
      '/start/': [
        {
          text: '课程',
          items: [
            { text: '环境准备', link: '/start/setup' },
            { text: 'transformers 安装', link: '/start/transformers' },
            { text: '使用说明', link: '/start/how-to-study' },
          ],
        },
      ],
      '/basics/': [
        {
          text: '基础数学',
          items: [
            { text: '1. 数字与四则运算', link: '/basics/numbers' },
            { text: '2. 乘方', link: '/basics/powers' },
            { text: '3. 开方', link: '/basics/roots' },
            { text: '4. 指数', link: '/basics/exponents' },
            { text: '5. 对数', link: '/basics/logarithms' },
            { text: '6. 求和符号', link: '/basics/sigma' },
            { text: '7. 代数式与方程', link: '/basics/algebra' },
            { text: '8. 函数', link: '/basics/functions' },
            { text: '9. 三角函数', link: '/basics/trigonometry' },
          ],
        },
      ],
      '/linear-algebra/': [
        {
          text: '线性代数',
          items: [
            { text: '1. 标量、向量、矩阵、张量', link: '/linear-algebra/tensors' },
            { text: '2. 点积', link: '/linear-algebra/dot-product' },
            { text: '3. 矩阵乘法', link: '/linear-algebra/matmul' },
            { text: '4. 转置', link: '/linear-algebra/transpose' },
            { text: '5. 广播', link: '/linear-algebra/broadcast' },
          ],
        },
      ],
      '/transformer/': [
        {
          text: 'Transformer',
          items: [
            { text: '1. Token 与 Embedding', link: '/transformer/embedding' },
            { text: '2. 自注意力', link: '/transformer/attention' },
            { text: '3. 多头注意力', link: '/transformer/multi-head' },
            { text: '4. 位置编码与 RoPE', link: '/transformer/rope' },
            { text: '5. 前馈网络与残差', link: '/transformer/ffn' },
            { text: '6. GQA 与 MoE', link: '/transformer/gqa-moe' },
            { text: '7. Llama 源码（上）', link: '/transformer/llama-1' },
            { text: '8. Llama 源码（下）', link: '/transformer/llama-2' },
          ],
        },
      ],
      '/testing/': [
        {
          text: '测试与生产',
          items: [
            { text: '1. 指标', link: '/testing/metrics' },
            { text: '2. 基准测试', link: '/testing/benchmark' },
            { text: '3. 正确性', link: '/testing/correctness' },
            { text: '4. 部署', link: '/testing/deployment' },
            { text: '5. 生产运行', link: '/testing/production' },
          ],
        },
      ],
      '/vllm/': [
        {
          text: 'vLLM',
          items: [
            { text: '1. 架构与执行流程', link: '/vllm/architecture' },
            { text: '2. 调度器', link: '/vllm/scheduler' },
            { text: '3. PagedAttention', link: '/vllm/paged-attention' },
            { text: '4. 块池内部实现', link: '/vllm/block-pool' },
            { text: '5. 注意力后端接口', link: '/vllm/attention-backend' },
            { text: '6. 完整代码路径', link: '/vllm/engine-flow' },
            { text: '7. 源码地图', link: '/vllm/source-map' },
            { text: '8. Git 基础', link: '/vllm/git' },
            { text: '9. GitHub 流程', link: '/vllm/github' },
            { text: '10. 团队协作', link: '/vllm/collaboration' },
          ],
        },
      ],
      '/vllm-ascend/': [
        {
          text: 'vLLM Ascend',
          items: [
            { text: '1. 项目全景与贡献路径', link: '/vllm-ascend/overview' },
            { text: '2. Platform 与注意力后端', link: '/vllm-ascend/platform' },
            { text: '3. 算子与量化', link: '/vllm-ascend/ops' },
            { text: '4. 提第一个 PR', link: '/vllm-ascend/first-pr' },
            { text: '5. 项目规范', link: '/vllm-ascend/standards' },
            { text: '6. 测试与 CI', link: '/vllm-ascend/testing' },
          ],
        },
      ],

    },
    search: {
      provider: 'local',
      options: {
        translations: {
          button: { buttonText: '搜索', buttonAriaLabel: '搜索' },
          modal: {
            noResultsText: '没有找到结果',
            resetButtonTitle: '清除',
            footer: { selectText: '选择', navigateText: '切换', closeText: '关闭' },
          },
        },
      },
    },
    outline: { level: [2, 3], label: '本页目录' },
    docFooter: { prev: '上一节', next: '下一节' },
    darkModeSwitchLabel: '主题',
    lightModeSwitchTitle: '切换到浅色',
    darkModeSwitchTitle: '切换到深色',
    returnToTopLabel: '回到顶部',
    sidebarMenuLabel: '目录',
    langMenuLabel: '语言',
    externalLinkIcon: true,
  },
})
