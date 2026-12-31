# Frozen evaluation protocol

Parent c26a7fd. The new model will train from random initialization using labeled text and existing native PCA data. No externally pretrained weights or teacher predictions. The reporting sets and metrics below were selected before implementing the new model.

* All 2,126 rows of [SciTail test](https://huggingface.co/datasets/allenai/scitail/tree/0cc4353235b289165dfde1c7c5d1be983f99ce44/snli_format) are reserved for binary entailment accuracy and balanced accuracy. The parquet SHA-256 is 9814bcb18de316ee02bb533626bee2ed8db03bed7b0bd6d0deb9d66536ded627. No SciTail training data will be used.
* Reserve 128 additional WebQuestions test subjects with seed 16007, excluding all earlier named web splits, prior native benchmark questions and mined clause titles. The local JSON SHA-256 is b36ed56d0543debef1956686443caa4492219b30a4fa0576d1196a614a683039. Report exact matches to any listed answer, attempted answers, gains and losses on identical questions. This is single-answer scoring, not official set F1.
* Train on QNLI and MultiNLI training material, constructed contrasts and local training examples. Tune on development data only. Check for normalized question or claim duplicates before releasing benchmark scores. Compare recurrent refinement with an equal-operation independent-pass control. Report both quality and cost.
* Freeze weights and decision settings before scoring. Do not choose the winner using the reporting sets. Preserve the parent and keep the experimental path optional.
