[tuning.md](tuning.md) pushes a known solution to its limit in a scenario
(e.g. a task and some benchmarks)
by twisting some subtles known tricks and hyper-parameters.
But after tuning,
some failures can persist in a (new) scenario.
To solve that,
we need to diagnose (analogous to debugging in programing)
before we can change the solution.

A machine learning system is complicated.
It can fail for many reasons,
either naive or deep.
Here is a checklist of factors to inspect.

Some of them should be checked before [tuning.md](tuning.md),
because a solid baseline (a set of well-tuned representative related methods)
is the starting point of claiming a failure.


# Checklist

## data

1. raw data: e.g. broken image.
2. labels: wrong, noisy, incomplete, missing, inconsistent, ambiguous.
3. too few?
4. pre-processing.

## optimisation

1. lr: too small / big -> range test.
2. gradient: assert no NaN & inf after each step.
3. training dynamic: loss not descending? metric not improving?
4. objective: wrong / conflict supervisory signal?

## randomness

This is not a cause,
but can affect the failure pattern,
and distinguish two failure types:
- that dis/appears occasionally -> near model dicision boundary?
- that persists across seeds -> structural / systematical failure.

1. different training repetitions with different seeds.
2. different testing / predicting seed:
for those involving sampling,
e.g. pointcloud segmentation,
or voting / aggregation of multiple test-time augmentations.

## where

Where does the failure occur?

- training set: cannot fit?
  - model too small?
  - optimisation failure?

- val / test set: cannot generalise?
  - learnt spurious relations / shortcuts, non-generalisable patterns?
  - input information not enough for the task?

## mechanism

What is the learnt logic of the model?
Analogous to white-box testing in programming.

1. What the model really sees? After:
   - sampling (point-cloud) / cropping (3D voxel-grids, nnUNet);
   - data processing (uniforming) & augmentation.

2. how does the model process / predict a sample?
   - intermediate outputs, feature map, T-SNE;
   - activation / attention patterns.

## task formulation

1. input & output.
2. solution framework / pipeline:
how to decompose the path from input to output?

# References

1. [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/) ([gist copy](https://gist.github.com/chicobentojr/d20dd040ff957d24d43a94cdf92e913e))
2. [(cvpr'17) Pyramid Scene Parsing Network](https://openaccess.thecvf.com/content_cvpr_2017/html/Zhao_Pyramid_Scene_Parsing_CVPR_2017_paper.html)
3. [(cvpr'23) Open-Vocabulary Semantic Segmentation With Mask-Adapted CLIP](https://openaccess.thecvf.com/content/CVPR2023/html/Liang_Open-Vocabulary_Semantic_Segmentation_With_Mask-Adapted_CLIP_CVPR_2023_paper.html)
4. [(iclr'24) Vision Transformers Need Registers](https://openreview.net/forum?id=2dnO3LLiJ1)
5. [(cvpr'21) Boundary IoU: Improving Object-Centric Image Segmentation Evaluation](https://openaccess.thecvf.com/content/CVPR2021/html/Cheng_Boundary_IoU_Improving_Object-Centric_Image_Segmentation_Evaluation_CVPR_2021_paper.html)
6. [(eccv'20) TIDE: A General Toolbox for Identifying Object Detection Errors](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/849_ECCV_2020_paper.php)
