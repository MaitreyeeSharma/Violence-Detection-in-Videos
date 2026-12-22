# Video Violence Classification using CNN and LSTM

Academic machine-learning prototype for binary video classification. It explores spatial feature extraction using VGG16 and temporal classification with an LSTM.

## Workflow

1. Read video frames with OpenCV and resize them.
2. Extract feature vectors from a trained VGG16 model.
3. Pass the feature sequence to an LSTM classifier.
4. Return a binary classification.

The existing inference notebook uses 20 frames, 224 × 224 input images and 4,096-dimensional features from VGG16's fc2 layer.

## Repository

- `DWDM/dwdm.ipynb`: training and experimentation notebook.
- `DWDM/inference.ipynb`: inference prototype.
- `DWDM/requirements.txt`: historical Python dependency list.

## Reproduction limitations

The notebooks use local file paths and expect model checkpoints (`model.h5` and `vgg16_model.h5`) that are not tracked. The inference prototype assumes a fixed 20-frame sequence and requires handling shorter clips before deployment. Dependency versions, dataset splits and evaluation metrics need verification before reporting accuracy. No production detection guarantees are claimed.

Use licensed or consented sample media and validate false positives/negatives before considering downstream use. This prototype is not a substitute for human review.
