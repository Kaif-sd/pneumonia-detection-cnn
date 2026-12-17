# Model Card

## Variants
- Custom CNN trained from scratch: convolution, batch normalization, ReLU, max pooling, dropout, global average pooling, sigmoid output.
- VGG16 transfer learning: ImageNet-pretrained convolutional backbone; grayscale channel is repeated to three channels. The included implementation freezes the backbone for the initial transfer-learning experiment.

## Inputs and outputs
224x224 grayscale image normalized to [0,1]. Output is a pneumonia probability and binary label at the configured threshold (default 0.5).

## Intended use
Educational research only. No clinical use.

## Evaluation
Use the untouched test partition after model selection. Report sensitivity, specificity, precision, F1, ROC-AUC, PR-AUC, threshold, confusion matrix, and sample count.

## Risks and limitations
No external or prospective validation, calibration study, subgroup analysis, or clinician evaluation. False negatives and false positives are possible. A high internal test score does not establish clinical utility.
