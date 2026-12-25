---
title: 'ACUMEN: Decision-Aware Multimodal Distillation for Adaptive Cognitive Assessment'
authors:
  - Wuyang Zhang
  - Yue Guo
date: '2026-12-21'
publication_types: ['paper-conference']
publication:
  name: 'International Conference on Learning Representations (ICLR 2027), accepted'
  short_name: 'ICLR 2027'
  preprint_date: true
featured: true
feature_order: 2
research_topic: other
summary: >-
  Which cognitive test would tell us the most about a patient when only part of
  the visit record is available? ACUMEN learns from brain scans and biomarker
  measurements during training. At test time it uses the clinical record alone
  to predict a diagnosis and rank the remaining tests.
hugoblox:
  ids:
    arxiv: '2612.34044'
---

## Research in brief

{{< param summary >}}

Some participants have MRI, PET or cerebrospinal fluid measurements that would be unavailable when choosing the next test. We use those records to train a clinical predictor, then hold that predictor fixed while a second model learns how much each test could reduce its prediction error.

Using clinical inputs alone, ACUMEN matched 90.1% of recorded visit diagnoses in the National Alzheimer’s Coordinating Center data. The same architecture trained without multimodal transfer matched 87.3%. We evaluated test selection by replaying past visits and running simulations. A prospective study would be needed to measure the effect on patient care.

## Publication

**Wuyang Zhang and [Prof. Yue Guo](https://yueguo-50.github.io/)** (University of Illinois Urbana-Champaign). Accepted at **ICLR 2027**. We first posted the preprint on December 21, 2026.

[Read the paper](https://arxiv.org/abs/2612.34044)
