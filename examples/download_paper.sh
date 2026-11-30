#!/usr/bin/env bash
# Download the example papers into examples/papers/. The benchmark in
# examples/questions.json runs on "Attention Is All You Need"; the other
# papers are there to index and question alongside it. Downloaded papers
# are covered by .gitignore and are not committed to the repository.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p examples/papers

# Attention Is All You Need (arXiv:1706.03762)
curl -L -o examples/papers/attention_is_all_you_need.pdf https://arxiv.org/pdf/1706.03762

# Data-Efficient and Weakly Supervised Computational Pathology on
# Whole-Slide Images — the CLAM paper (arXiv:2004.09666)
curl -L -o examples/papers/clam_whole_slide_images.pdf https://arxiv.org/pdf/2004.09666

# BERT: Pre-training of Deep Bidirectional Transformers for Language
# Understanding (arXiv:1810.04805)
curl -L -o examples/papers/bert.pdf https://arxiv.org/pdf/1810.04805

# Deep Residual Learning for Image Recognition — ResNet (arXiv:1512.03385)
curl -L -o examples/papers/resnet.pdf https://arxiv.org/pdf/1512.03385

# U-Net: Convolutional Networks for Biomedical Image Segmentation
# (arXiv:1505.04597)
curl -L -o examples/papers/unet.pdf https://arxiv.org/pdf/1505.04597

echo "Saved 5 papers to examples/papers/"
