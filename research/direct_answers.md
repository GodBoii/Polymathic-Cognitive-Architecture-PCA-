# Why independent answer generation is weak

## Findings

A question without a passage goes through SentencePiece, the prompt encoder, the latent state and the causal decoder. This route in [grounded_decoder.py](../model_core/grounded_decoder.py) has no retrieval, answer spans or fact lookup. The recall module and the passage verifier can score well without improving this route. The [audit](../scripts/direct_audit.py) uses identical questions and teacher-forced answer prefixes to locate prediction errors. Exact means every greedy token matches including the end token.

1. **The model struggles even on training examples.** At step 53,265 only 5 of 128 fixed English training questions matched. The held-out English set was 4/256. This rules out an explanation based solely on unfamiliar test questions. A question can be in the training pool without having been sampled equally often. The earlier NQ rotation by step 52,800 had drawn 534 batches of 12 questions, just 6,408 of 78,892 rows. The English pool saw 64,160 draws across 6,007 questions.
2. **Early errors dominate.** At 53,265 the model picked the right first token on 71/256. Three starting tokens accounted for 154/256 predictions. Matching the first token can be as easy as predicting a whitespace marker or an initial letter. Only 4/256 matched the entire answer even ignoring the end token. Across 64 actual greedy rollouts, both raw and normalized matching scored 1/64. This makes punctuation or end-token errors unlikely to be the main bottleneck. Normalization does not resolve aliases or partial lists.
3. **The answer vocabulary is sparse.** Only 96/256 target sequences occurred verbatim in the original English MKQA and NQ training answer pools. All four exact matches were among those 96. On average a held-out answer requires about ten pieces before EOS. Some references require multiple aliases or numeric formatting. This audit measures answer-string coverage, not whether every fact was absent from language pretraining.
4. **Question memory contributes weakly on held-out prompts.** At 53,265 English loss was 2.7365 with the right memory, 2.7734 after rotating memories across questions, and 2.7830 using the latent seed. The decoder still sees the original prompt in all conditions. These are tests of the added memory path, not a complete question ablation. The learned interpolation coefficient was 0.185. Its size alone does not establish why performance is low.
5. **The training objectives overlapped.** Passage generation previously sent the same question-only decoder prefix as independent QA. Mismatched contexts could teach “Unknown” under that prefix. The new evidence prefix separates the tasks while retaining the reader and copy path. Other weak signals include first-position supervision spent on whitespace, and general text loss improving while full answer matches stall.

## Intervention

The RTX 3050 continued the full [reasoning schedule](reasoning_pairs.md) from step 53,265. Every optimizer update adds eight direct questions, cycling equally across English MKQA, NQ and a [new pool](../data_pipeline/direct_facts.py). The earlier focused schedule averaged 68 question-only MKQA and NQ examples per 21 updates, so the additional 168 draws per rotation increase this exposure by about 3.5 times per update. Throughput per second also depends on the extra computation.

[Direct training](../train/direct_answers.py) averages answer-token losses per question, adds 0.4 times the first non-whitespace content loss and penalizes cases where the correct memory fails to beat another question's memory by 0.25 loss units. The comparison excludes identical prompts or answers and keeps the same question and gold prefix in the decoder. The margin penalty has weight 0.3. The combined direct objective has weight 0.8. No new model parameters or external model outputs are involved.

| New training pool | Rows |
|---|---:|
| [TriviaQA, context-free training split](https://huggingface.co/datasets/mandarjoshi/trivia_qa) | 67,605 |
| SciQ questions without passages | 10,287 |
| ARC Easy and Challenge | 2,788 |
| [Country and capital records](https://github.com/mledoze/countries) in multiple question forms | 569 |
| Total | 81,249 |

Science content was previously used for text continuation. The new supervision explicitly masks the questions. A WebQuestions download was excluded after overlap checks. The builder filters normalized questions against existing evaluation and training sets and groups geography variants by country. Across 81,249 training prompts there were zero exact token collisions with the 256 English tests or the new development and reporting prompts. Exact answer-string coverage rises from 96 to 103 of 256 using all available training rows. These checks cannot exclude paraphrases, previous text exposure or incorrect source labels.

## Matched results

| Checkpoint | English train exact / 128 | English test exact / 256 | English first piece / 256 | English test loss | NQ exact / 128 | NQ loss |
|---|---:|---:|---:|---:|---:|---:|
| 38,400 | 1 | 4 | 71 | 2.7642 | 0 | 3.0649 |
| 52,800 | 4 | 2 | 70 | 2.7217 | 0 | 2.8645 |
| 53,265, baseline | 5 | 4 | 71 | 2.7365 | 0 | 2.8561 |
| 53,505, first 240 direct updates | 5 | 3 | 57 | 2.7433 | 0 | 2.8588 |

Step 53,505 had used 640 additional examples from each of the three direct pools. English test loss with rotated memory was 2.7796 versus 2.7433 with the correct memory. The difference of 0.0363 is close to the previous 0.0369. The number of distinct predicted first tokens rose from 30 to 43 while first-token correctness declined. The 160-answer unseen group remains defined relative to the original pools for comparability.

The [free-generation check](../scripts/direct_samples.py) decodes up to 24 tokens for the first 64 prompts from the same sample. The number of distinct outputs rose from 52 to 54. Raw and normalized matches both fell from 1 to 0. For the question about who played Momma in *Throw Momma from the Train*, the reference is Anne Ramsey. The baseline generated “Michael Jefferson” and the later checkpoint generated “Jeffrey”. More varied guesses have not improved factual grounding. Keep the baseline. These small repeated diagnostics cannot distinguish a lasting regression from short-run variation. None of the changes has yet demonstrated an independent QA gain.

## Local operation

Live logs are in `train/runs/foundation/direct1.log` and `direct1.err`. The trainer checks device power and disk space as before. Initial saves occur after 48, 240 and 960 direct updates plus multiples of 1,200. Use the [stop and resume instructions](foundation.md) with the direct flag for this schedule. The saved model includes a direct-start field which switches the passage prefix on at inference. Earlier bundles retain the original prefix.

```powershell
$py = '.\lrm-matrix\Scripts\python.exe'
$d = 'train/runs/private/foundation'
& $py -m scripts.direct_audit "$d/step53265.pt" "$d/step53505.pt"
& $py -m scripts.direct_samples "$d/step53265.pt" "$d/step53505.pt"
# Prepare only if missing
& $py -m data_pipeline.direct_facts
# Resume only after stopping the prior trainer and removing STOP
& $py -m train.foundation --interval 1200 --direct
```
