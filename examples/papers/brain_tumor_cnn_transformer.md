# Explainable Lightweight Deep Learning for Multimodal Brain Tumor Classification: A Hybrid CNN-Transformer Approach

Rizwan Ul Haq, Khan Ahmed, Musa Khan

## Abstract

Brain tumor classification from MRI guides treatment planning, but deep learning systems used for this task are often too heavy for routine clinical hardware and too opaque for clinical trust. This work presents an explainable lightweight framework for multimodal brain tumor classification that combines a convolutional encoder with a transformer module and produces visual explanations for every prediction. The system classifies glioma, meningioma, pituitary tumor and healthy scans across T1, T1 contrast-enhanced, T2 and FLAIR sequences. It reached an accuracy of 97.1 percent with 5.2 million parameters, and gradient-based attention maps agreed with radiologist-marked tumor regions in 89 percent of test cases, supporting its use as a decision-support tool rather than a black box.

## Introduction

Brain tumors differ widely in origin, growth pattern and treatment. Meningiomas are usually benign and slow-growing, pituitary tumors arise in the pituitary gland and affect hormone regulation, and gliomas are malignant and infiltrative. MRI is the standard imaging modality, and different sequences highlight different tissue properties, so accurate classification benefits from using several sequences together. Deep learning classifiers report high accuracy on public datasets, but two barriers limit clinical adoption. First, many models are large ensembles that assume server-grade hardware. Second, clinicians are reluctant to act on predictions they cannot inspect, and most classifiers offer no explanation of which image regions drove the decision.

This work tackles both barriers. A lightweight hybrid CNN-Transformer keeps the parameter count low enough for a workstation GPU or a modern CPU, and an explanation module based on gradient-weighted class activation mapping combined with transformer attention rollout shows the regions behind each prediction.

## Method

Each MRI sequence is processed by a shared convolutional encoder built from depthwise separable blocks, producing feature maps that capture local texture and boundary information. Sequence features are concatenated and passed to a transformer encoder with four layers and eight attention heads, which models relationships between distant regions and between sequences. A classification head predicts one of four classes: glioma, meningioma, pituitary tumor or no tumor.

For explainability, the system combines Grad-CAM heatmaps from the last convolutional block with attention rollout from the transformer, producing a single saliency map per scan. Training used a public multimodal MRI collection of 7,023 images with patient-level splits, augmentation by rotation and intensity shifting, and a weighted cross-entropy loss to handle class imbalance. The final model has 5.2 million parameters and was trained for 100 epochs with the AdamW optimiser.

## Results

The hybrid model achieved 97.1 percent overall accuracy, with the highest per-class F1 of 0.98 for pituitary tumor and the lowest of 0.95 for glioma, which is also the class most often confused with meningioma. Removing the transformer module reduced accuracy to 94.3 percent, and removing the convolutional encoder in favour of patch embeddings alone reduced it to 93.6 percent, showing that both local and global modelling contribute. Explanation quality was assessed against tumor segmentations marked by a radiologist on 300 test scans: the saliency maps overlapped the marked regions with a mean intersection over union of 0.61, and in 89 percent of cases the peak of the saliency map fell inside the tumor. Inference took 0.9 seconds per four-sequence study on a CPU.

## Conclusion

A lightweight hybrid CNN-Transformer with built-in visual explanations classifies multimodal brain MRI accurately while remaining inspectable by clinicians. The combination of convolutional local features, transformer global context and dual-source saliency maps addresses the accuracy, efficiency and trust requirements together. Future work will extend the framework to tumor segmentation and prospective evaluation with radiologists in the loop.
