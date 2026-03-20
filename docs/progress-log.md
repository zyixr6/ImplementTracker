## 2026-03-20
Worked on:
- Collected just over 1000 datapoints from previous discus throwing videos.
- Trained a model on exported discus dataset using RTX 3070 GPU.
- Reached `0.902` precision, `0.752` recall, `0.827` mAP50 by epoch 50.
- Verified model can be loaded back into the tracker app for detector review.

Why:
- Needed to move from manual labeling toward detector-assisted tracking.
- Important for the tracking functionality in what will be the larger program.

Results:
- GPU training is now working with CUDA-enabled PyTorch.
- Model appears accurate enough for testing on unseen video.

Next:
- Clean up noise on implementation detection.
- Figure out how to automatically detect the beginning of a throw, hopefully to help with noise issue.
- Need to think more about further implementation, get closer to estimating distances.