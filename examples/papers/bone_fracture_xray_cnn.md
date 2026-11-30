# Bone Fracture Identification in X-ray Images Using Deep Convolutional Neural Networks

Rizwan Ul Haq, Musa Khan, Khan Ahmed

## Abstract

Fracture identification in X-ray images is a routine but demanding task in emergency and orthopaedic care, where fatigue and workload contribute to missed injuries. This work presents a deep convolutional neural network system for identifying bone fractures in radiographs of the upper and lower limbs. The pipeline applies contrast limited adaptive histogram equalisation to improve local contrast, augments the training data to handle class imbalance, and classifies images with a DenseNet-121 backbone fine-tuned for fracture detection. On a held-out test set of 2,140 radiographs the system achieved an accuracy of 95.8 percent, a sensitivity of 96.4 percent and a specificity of 95.1 percent. Gradient-based visualisations confirmed that predictions were driven by the fracture regions rather than background artefacts.

## Introduction

Bone fractures are among the most common reasons for emergency department visits, and plain radiography is the first-line imaging test. Interpretation is usually reliable, but studies report missed fracture rates between 3 and 10 percent in busy emergency settings, with consequences ranging from delayed treatment to long-term disability. Automated assistance that flags likely fractures can reduce these misses, provided it is sensitive enough to catch subtle injuries and specific enough not to overwhelm clinicians with false alarms.

Convolutional neural networks have become the standard approach for medical image classification, and transfer learning from natural image datasets makes them practical even with moderate dataset sizes. This paper describes a complete fracture identification pipeline: preprocessing that addresses the low contrast of radiographs, augmentation that addresses imbalance between fracture and normal cases, a DenseNet-121 classifier chosen for its feature reuse and parameter efficiency, and an explainability step that verifies the model attends to the injury.

## Method

Radiographs were collected from public musculoskeletal datasets and a partner hospital archive, covering wrist, hand, elbow, shoulder, ankle, foot and knee studies. Each image was labelled fracture or normal by two radiologists. Preprocessing resized images to 224 by 224 pixels and applied contrast limited adaptive histogram equalisation, which improved the visibility of hairline fractures against surrounding bone texture. Augmentation included rotation within 15 degrees, scaling, horizontal flipping and brightness variation, applied more aggressively to the minority fracture class.

The classifier is DenseNet-121 initialised with ImageNet weights. The original classification head was replaced with global average pooling, dropout and a two-unit softmax layer. Training proceeded in two phases: the backbone was frozen for 10 epochs while the head trained, then the full network was fine-tuned for 40 epochs with a lower learning rate. The optimiser was Adam with binary cross-entropy loss, and the decision threshold was selected on the validation set to favour sensitivity. Grad-CAM visualisations were generated for qualitative verification of the model's attention.

## Results

On the held-out test set of 2,140 radiographs, the system reached an accuracy of 95.8 percent, sensitivity of 96.4 percent, specificity of 95.1 percent and an area under the ROC curve of 0.98. Performance was strongest on wrist and ankle studies and weakest on shoulder studies, where overlapping anatomy makes fractures harder to see. Removing the histogram equalisation step reduced sensitivity by 2.3 points, with the losses concentrated in hairline fractures. Removing augmentation reduced overall accuracy by 1.7 points. Grad-CAM maps localised the fracture line in 92 percent of correctly classified fracture cases. A radiologist reader study on 300 images showed that assistance from the system reduced missed fractures from 7.3 percent to 2.0 percent.

## Conclusion

A DenseNet-121 pipeline with contrast enhancement and targeted augmentation identifies bone fractures in X-ray images with high sensitivity and specificity, and reader study results show it can reduce missed injuries when used as an assistant. Future work will extend the system from binary detection to fracture type classification and localisation with bounding boxes.
