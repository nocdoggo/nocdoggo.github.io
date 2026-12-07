---
title: ''
summary: 'Noctis Zhang — machine learning systems, security, and natural language processing at UMass Boston.'
type: landing
sections:
  - block: resume-biography-3
    id: about
    content:
      username: me
      headings:
        about: About
        interests: Research interests
      button:
        text: View Google Scholar
        url: https://scholar.google.com/citations?user=bWKUwUQAAAAJ&hl=en
    design:
      background:
        gradient_mesh:
          enable: true
      name:
        size: md
      avatar:
        size: medium
        shape: circle
      show_status: false
  - block: markdown
    id: research
    content:
      title: Research
      subtitle: Efficient, capable, and trustworthy machine learning.
      text: |-
        My research centers on the systems behind large language and multimodal models: how to train them efficiently, serve them economically, and keep their frameworks and applications secure.

        **Resource-efficient systems.** Improving throughput and latency under compute and memory constraints, from distributed training to inference.

        **Cost-effective ML.** Exploring quantization, sparsity, adaptive batching, and resource management across training and serving.

        **Feature-rich platforms.** Building useful tooling and evaluation workflows without losing sight of performance.

        **Framework and application security.** Understanding threats to ML pipelines, models, and tool-using agents.
    design:
      columns: '1'
  - block: collection
    id: papers
    content:
      title: Selected publications
      text: |-
        I publish as **Wuyang Zhang**. See [Google Scholar](https://scholar.google.com/citations?user=bWKUwUQAAAAJ&hl=en) for the full publication list.
      filters:
        folders:
          - publications
      count: 5
    design:
      view: citation
  - block: markdown
    id: notes
    content:
      title: Notes on LLM inference
      subtitle: From language models to practical serving systems.
      text: |-
        The **LLM Inference Wiki** brings together my learning notes on natural language processing, transformers, attention, tokenization, and the practical trade-offs of inference.

        [Start with the fundamentals →](/courses/llm-inference/getting-started/)

        [Explore latency and cost →](/courses/llm-inference/overview/)

        [Browse all notes →](/courses/)
    design:
      columns: '1'
---
