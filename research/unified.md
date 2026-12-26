# Unified PCA lab notebook

## Baseline at 9c947c8

The goal is bidirectional learning between text and media through one workspace.
The old multimodal forward computes shifted text cross entropy. Its image, audio
and video heads emit one vector per latent regardless of resolution. No media
target reaches those heads in the original trainer. The smoke test adds only
workspace regularization to text loss. Passing that test cannot show generation.
The existing 72 tests passed before changes. The local SentencePiece artifact
has 4,096 entries and round-trips the validation script's default English prompt.
The previous CLI defaults to 32,000 output classes, so match it to the tokenizer.

## Implementation plan and acceptance criteria

Keep legacy checkpoints usable through their original entry point. Reuse the
modality encoders, masked Transformer, gated recurrent workspace and causal
text decoder. Query the workspace with output positions independent of latent
count. Optimize both directions separately so a decoder never receives the
answer through the source. Check gradients, masking, geometry, held-out
conditioning against shuffled inputs, and interrupted versus uninterrupted
training. Start on real handwritten digit images. Keep simulator results
separate from neural model evaluations.
