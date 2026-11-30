#!/usr/bin/env bash
# Download the paper used by the example benchmark ("Attention Is All You
# Need", arXiv:1706.03762) into examples/papers/. Downloaded papers are
# covered by .gitignore and are not committed to the repository.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p examples/papers
curl -L -o examples/papers/attention_is_all_you_need.pdf https://arxiv.org/pdf/1706.03762
echo "Saved examples/papers/attention_is_all_you_need.pdf"
