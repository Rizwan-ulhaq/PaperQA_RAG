# Multimodal Fusion Diagnosis of Alzheimer's Disease Using a Lightweight CNN-LSTM on MRI

Rizwan Ul Haq, Ahmed Khan, Musa Khan

## Abstract

Early and reliable diagnosis of Alzheimer's disease is essential for timely intervention, yet structural MRI alone captures only part of the disease process. This work presents a multimodal fusion framework that combines imaging features from brain MRI with clinical and cognitive assessment variables for Alzheimer's diagnosis. A lightweight convolutional neural network extracts spatial features from MRI slices, a long short-term memory network models the progression pattern across ordered slice sequences and longitudinal clinical scores, and a fusion layer combines both streams before classification. The model distinguishes Alzheimer's disease, mild cognitive impairment and cognitively normal subjects with an accuracy of 94.7 percent on the ADNI dataset while using fewer than four million parameters, making it suitable for deployment on modest clinical hardware.

## Introduction

Alzheimer's disease is a progressive neurodegenerative disorder and the most common cause of dementia. Diagnosis typically combines neuroimaging, cognitive testing and clinical history, but integrating these sources manually is slow and depends on specialist availability. Automated systems based on MRI have reached high accuracy for binary classification, yet three practical problems remain. Many published models are heavy, with tens of millions of parameters. Most use imaging only and ignore the clinical variables that clinicians actually weigh. And few model the sequential structure of MRI slices or the progression of cognitive scores over time.

This paper addresses these problems with a lightweight CNN-LSTM architecture and a late-fusion strategy. The convolutional branch reads MRI slices, the recurrent branch reads sequences — both the ordered slices and the trajectory of cognitive assessment scores — and a fusion layer learns how much weight to give each modality for each subject.

## Method

The imaging branch is a compact convolutional network with depthwise separable convolutions that processes axial MRI slices resized to 128 by 128 pixels. Slice features are not pooled independently; instead they are passed as a sequence to a long short-term memory network with 128 hidden units, which learns dependencies between neighbouring slices, particularly around the hippocampus and medial temporal lobe. The clinical branch encodes age, sex, years of education and cognitive scores including MMSE and CDR through a separate LSTM over longitudinal visits where available.

Fusion is performed by concatenating the imaging and clinical representations and passing them through a gated attention unit that produces subject-specific modality weights, followed by a softmax classifier over three classes: Alzheimer's disease, mild cognitive impairment and cognitively normal. Training used the ADNI cohort with subject-level splits to prevent leakage between training and test sets. The full model has 3.8 million parameters and was trained with Adam, categorical cross-entropy and early stopping on validation loss.

## Results

The fused model achieved 94.7 percent accuracy for the three-class problem, with sensitivity of 93.5 percent for Alzheimer's disease and 91.2 percent for mild cognitive impairment. Imaging alone reached 90.1 percent and clinical variables alone reached 82.4 percent, so the fusion contributed a gain of 4.6 points over the stronger single modality. The gated attention weights showed that imaging dominated for subjects with clear atrophy patterns, while clinical trajectory carried more weight for early mild cognitive impairment. Against heavier published baselines with five to ten times more parameters, the lightweight model matched or exceeded accuracy while reducing inference time to 0.4 seconds per subject on a CPU.

## Conclusion

Combining a lightweight CNN-LSTM imaging stream with longitudinal clinical data through gated fusion yields accurate three-class Alzheimer's diagnosis at a fraction of the computational cost of heavier models. The subject-level evaluation protocol and the modality weighting analysis support clinical credibility. Future work will add PET imaging as a third modality and validate the framework on an independent hospital cohort.
