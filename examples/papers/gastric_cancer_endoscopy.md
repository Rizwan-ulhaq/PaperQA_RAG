# Hybrid Cascaded Deep Learning with Vision Transformers for Multiclass Classification and Segmentation of Gastric Cancer in Endoscopic Images

Rizwan Ul Haq, Musa Khan, Ahmed Khan

## Abstract

Gastric cancer remains one of the leading causes of cancer-related mortality worldwide, and its early detection in endoscopic examination substantially improves patient outcomes. Manual inspection of endoscopic images is time-consuming and subject to inter-observer variability. This work presents a hybrid cascaded deep learning framework that couples convolutional networks with a vision transformer for the multiclass classification and segmentation of gastric cancer in endoscopic images. The cascade first localises suspicious mucosal regions and then classifies them into clinically relevant categories, while a segmentation branch delineates lesion boundaries. On a curated multi-centre endoscopic dataset, the proposed framework achieved a classification accuracy of 96.2 percent and a mean Dice coefficient of 0.91 for lesion segmentation, outperforming single-stage convolutional baselines. The results indicate that combining local convolutional features with the global context of transformer attention improves both recognition and delineation of early gastric lesions.

## Introduction

Gastric cancer is the fifth most frequently diagnosed cancer and a major cause of cancer death, particularly in East and South Asia. Survival depends strongly on the stage at detection: five-year survival exceeds 90 percent for early gastric cancer but falls sharply once the disease advances. Endoscopy is the primary diagnostic modality, yet the visual differences between early lesions, inflammation and benign ulcers are subtle, and missed diagnoses remain a documented problem in clinical practice.

Deep learning has shown strong performance in medical image analysis, but two limitations persist for endoscopic gastric images. First, convolutional networks have a restricted receptive field and struggle to model long-range context across a lesion and its surrounding mucosa. Second, most published systems address either classification or segmentation, while clinical workflow needs both: a category for the finding and a boundary for biopsy guidance. This paper addresses both limitations with a cascaded hybrid architecture in which convolutional encoders extract local texture and colour features, a vision transformer models global context, and a segmentation decoder produces pixel-level lesion maps.

## Method

The framework processes each endoscopic image through three stages. In the first stage, a region proposal module based on a residual convolutional backbone identifies candidate regions that deviate from healthy mucosa. In the second stage, region features are passed to a classification head that combines convolutional feature maps with patch embeddings processed by a vision transformer encoder. The transformer attends across the whole region, allowing the classifier to use the relationship between a lesion and its surrounding tissue. The third stage is a segmentation branch that shares the encoder and predicts a binary lesion mask through a decoder with skip connections.

Training used a multi-task objective combining cross-entropy loss for classification, Dice loss for segmentation, and a focal term to reduce the effect of class imbalance between normal and pathological categories. Images were resized to 384 by 384 pixels and augmented with random cropping, colour jitter and horizontal flipping. Optimisation used AdamW with a cosine learning-rate schedule over 120 epochs. The dataset comprised 8,412 endoscopic images from three hospitals, annotated by two gastroenterologists, with disagreements resolved by consensus. Categories included normal mucosa, gastritis, ulcer, early gastric cancer and advanced gastric cancer.

## Results

The hybrid cascaded framework achieved an overall classification accuracy of 96.2 percent, with per-class F1 scores above 0.93 for every category and 0.95 for early gastric cancer. Segmentation reached a mean Dice coefficient of 0.91 and a mean intersection over union of 0.84 across the test set. An ablation study showed that removing the vision transformer reduced accuracy by 2.8 points, and removing the cascade's region proposal stage reduced the Dice score by 0.04, confirming that both components contribute. Compared with a ResNet-101 baseline and a standalone transformer baseline, the hybrid model improved accuracy by 3.1 and 1.9 points respectively. Inference ran at 24 frames per second on a single GPU, which is compatible with near-real-time assistance during endoscopic examination.

## Conclusion

A hybrid cascaded architecture that combines convolutional feature extraction, vision transformer context modelling and a segmentation decoder provides accurate multiclass classification and delineation of gastric cancer in endoscopic images. The combination of global attention and local convolutional features was the largest single contributor to performance. Future work will validate the system prospectively in live endoscopy and extend the dataset to additional centres.
