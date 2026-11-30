import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

FIXTURE_DOCS = {
    "transformers_attention.md": (
        "# Transformers and Self-Attention\n\n"
        "The Transformer is a sequence transduction model based entirely on "
        "attention mechanisms. Self-attention lets each position in a "
        "sequence attend to every other position, so dependencies between "
        "distant tokens are captured directly. In multi-head attention, "
        "several attention functions run in parallel over different "
        "projected versions of the queries, keys and values. Because no "
        "recurrence is involved, the model processes all positions "
        "simultaneously and trains efficiently on parallel hardware. "
        "Positional encodings are added to the input embeddings so the "
        "model can use the order of the sequence.\n"
    ),
    "convolutional_networks.md": (
        "# Convolutional Networks for Images\n\n"
        "Convolutional neural networks process images with shared-weight "
        "filters that slide across the input. Early layers detect edges "
        "and textures, while deeper layers combine them into shapes and "
        "object parts. Pooling layers reduce spatial resolution and give "
        "a measure of translation invariance. A final classifier head maps "
        "the extracted features to image categories such as cats, cars or "
        "digits. Data augmentation and normalization are commonly used to "
        "improve generalization on image datasets.\n"
    ),
    "recurrent_networks.md": (
        "# Recurrent Networks for Sequences\n\n"
        "Recurrent neural networks process a sequence one element at a "
        "time, updating a hidden state at every step. The hidden state "
        "carries information from earlier elements forward, which lets the "
        "network model temporal dependencies in text, speech and time "
        "series. Gated variants such as the long short-term memory network "
        "use input, forget and output gates to protect information over "
        "long spans. Training proceeds by backpropagation through time, "
        "unfolding the network across the steps of the sequence. Because "
        "each step depends on the previous one, computation cannot be "
        "parallelized across positions.\n"
    ),
}


@pytest.fixture(scope="module")
def papers_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A directory of three fixture documents with distinct vocabularies."""
    directory = tmp_path_factory.mktemp("papers")
    for name, text in FIXTURE_DOCS.items():
        (directory / name).write_text(text, encoding="utf-8")
    return directory
