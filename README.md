# APARENT-ResNet (PyTorch)

A PyTorch reproduction of [APARENT-ResNet](https://github.com/johli/aparent-resnet), a deep learning model for predicting alternative polyadenylation (APA) from DNA sequences.


## Files

- `layers.py`: Model components (model class, residual blocks, loss functions, etc)
- `training.py`: Helpers for data loading, training loop, evals
- `prepare_data.ipynb`: Documents porting training data from original repo
- `aparent_retrain.ipynb`: Documents training
- `dataset.pth.part.XX`: Ported data (split; just cat to combine)

## Dependencies
Just needs:
```
torch>=2.6.0
numpy>=2.2.6
matplotlib>=3.10.3
```

For porting data, you need [isolearn](https://github.com/johli/isolearn) and [dataset](https://drive.google.com/file/d/1nhVotIIYLINfCEhbJzoQXGLPol6zcgm-/view?usp=drive_link)

