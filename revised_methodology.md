# Experimental Methodology

## 4. Data and corpus analysis

We study Arabic-centric multilingual translation in six directions: Arabic-to-English (Ar$\rightarrow$En), English-to-Arabic (En$\rightarrow$Ar), Arabic-to-Hindi (Ar$\rightarrow$Hi), Hindi-to-Arabic (Hi$\rightarrow$Ar), Arabic-to-Urdu (Ar$\rightarrow$Ur), and Urdu-to-Arabic (Ur$\rightarrow$Ar).  The repository contains parallel Ar--En, Ar--Hi, and Ar--Ur data, with nominal training sizes of 21,000, 20,100, and 20,300 sentence pairs, respectively.  The development split contains 1,000 aligned pairs per language pair and the development-test split contains 500 pairs per pair before removal of blank lines.  Fine-tuned results and the added models' zero-shot results are recorded on the development split, whereas the legacy zero-shot runner is documented as using development-test.  We consequently do not characterize the reported scores as a uniformly held-out, matched test evaluation.

The corpus diagnostics use whitespace-delimited tokens as a language-agnostic descriptive device, rather than as a proxy for any model's subword vocabulary.  Across the training files, Arabic has the largest observed vocabulary (98,062 types in Ar--En; 95,932 in Ar--Hi; and 96,320 in Ar--Ur), compared with 58,233 English, 35,427 Hindi, and 32,960 Urdu types.  Arabic also has the lowest development token coverage (approximately 89.1--89.2\%) and the highest token-level OOV rate (10.8--10.9\%); the corresponding values are 95.4\%/4.6\% for English, 97.5\%/2.5\% for Hindi, and 97.9\%/2.1\% for Urdu.  Arabic unigram overlap with development is near 89\%, but its bigram, trigram, and four-gram overlap falls to approximately 37\%, 9\%, and 3\%, respectively.  These observations are descriptive: they contextualize, but do not establish causes of, directional performance differences.

The split analysis found no exact Arabic train--development duplicates and one exact target-side train--development match for each of English, Hindi, and Urdu (0.1\% of the relevant development split).  Arabic source sentences are substantially reused across the three language-pair corpora; aggregate Arabic counts must consequently not be interpreted as independent examples.

## 4.1 Experimental design

We compare seven systems under zero-shot and supervised direction-specific adaptation conditions: NLLB-200, MADLAD-400, GemmaX2, Hala-9B, AceGPT-v2-8B-Chat, Fanar-1-9B-Instruct, and TranslateGemma-4B-IT.  In zero-shot evaluation, pretrained weights are used without task-specific updates.  For adapted systems, one checkpoint or adapter is trained per translation direction using that direction's training data.  The common set of directions supports analyses of (i) architecture and model-family effects, (ii) Arabic-source versus Arabic-target asymmetry, and (iii) the change associated with supervised adaptation.

The archived result artifacts do not, however, establish a fully matched zero-shot/fine-tuned comparison for every model: the legacy zero-shot runner is documented as using the 500-pair \texttt{devtest} split, whereas legacy fine-tuned results and the added models' results are stored on \texttt{dev}.  Model-specific prompting and decoding also differ as described below.  We therefore treat the reported comparisons as directional analyses within the recorded experimental conditions, and do not claim a uniformly controlled paired zero-shot/fine-tuned test across all seven models.

## 4.2 Model selection and adaptation

Table~\ref{tab:models} summarizes the evaluated checkpoints.  Parameter counts are the checkpoint sizes stated in the repository/model identifiers.  The exact immutable revision is archived for the four newer adapters; no revision hash is recorded for the three legacy systems.

\begin{table*}[t]
\centering
\small
\begin{tabular}{p{2.5cm}p{1.0cm}p{3.0cm}p{3.3cm}p{3.5cm}}
\hline
Model & Size & Checkpoint & Family and relevance & Adaptation setting \\
\hline
NLLB-200 & 3.3B & \texttt{facebook/nllb-200-3.3B} & Translation-specialized M2M-100 encoder--decoder baseline. & Full-parameter fine-tuning. \\
MADLAD-400 & 10B & \texttt{google/madlad400-10b-mt} & Translation-specialized T5-style multilingual encoder--decoder baseline. & LoRA (94,371,840 trainable parameters). \\
GemmaX2 & 28.9B & \texttt{ModelSpace/GemmaX2-28-9B-v0.1} & Decoder-only, instruction-prompted multilingual LLM baseline. & 4-bit QLoRA (54,018,048 trainable parameters). \\
Hala-9B & 9B & \texttt{hammh0a/Hala-9B} (revision \texttt{40412e8\ldots}) & Arabic-oriented, decoder-only instruction LLM; broadens the Arabic-centric comparison. & 4-bit QLoRA (54,018,048 trainable parameters). \\
AceGPT-v2-8B-Chat & 8B & \texttt{FreedomIntelligence/AceGPT-v2-8B-Chat} (revision \texttt{562d0998\ldots}) & Arabic-oriented, decoder-only chat LLM. & 4-bit QLoRA (41,943,040 trainable parameters). \\
Fanar-1-9B-Instruct & 9B & \texttt{QCRI/Fanar-1-9B-Instruct} (revision \texttt{d30938d0\ldots}) & Arabic-oriented, decoder-only instruction LLM. & 4-bit QLoRA (54,018,048 trainable parameters). \\
TranslateGemma-4B-IT & 4B & \texttt{google/translategemma-4b-it} (revision \texttt{10042cb0\ldots}) & Decoder-only translation-oriented instruction model; its text pathway is used. & 4-bit QLoRA (29,802,496 trainable parameters); bf16 inference. \\
\hline
\end{tabular}
\caption{Models evaluated in the final analysis.  Full revision hashes are retained in the released training manifests.}
\label{tab:models}
\end{table*}

NLLB-200 was fine-tuned with bf16 mixed precision and 8-bit AdamW; MADLAD-400 used frozen 8-bit base weights with LoRA; and GemmaX2 used NF4 4-bit QLoRA with bf16 computation.  The newer four systems each use causal-LM LoRA adapters with rank $r=16$, $\alpha=32$, dropout 0.05, no bias adaptation, and adapters applied to all detected linear layers.  For the text-only TranslateGemma experiments, vision-tower and multimodal-projector modules are excluded.  The saved adapter configurations identify the realized target projections; detailed per-model lists are provided in the supplement.

## 4.3 Training and adaptation protocol

The legacy NLLB and MADLAD runs use five epochs, learning rate $5\times10^{-5}$, warm-up ratio 0.10, weight decay 0.01, gradient checkpointing, and an effective batch size of 32.  NLLB uses per-device training/evaluation batches of 16 with two accumulation steps and selects the best checkpoint by development COMET-22.  MADLAD uses batches of 8 with four accumulation steps and selects by minimum development loss.  GemmaX2 is trained for three epochs using a learning rate of $2\times10^{-4}$, warm-up ratio 0.05, weight decay 0.01, bf16 computation, gradient checkpointing, batch size 4 with eight accumulation steps, and minimum development loss for model selection.

Hala-9B, AceGPT, Fanar, and TranslateGemma are trained for two epochs with learning rate $2\times10^{-4}$, warm-up ratio 0.05, weight decay 0.01, bf16 computation, gradient checkpointing, maximum sequence length 512, and seed 42.  Evaluation occurs each epoch; the adapter with minimum development loss is retained.  Their effective batch size is 32, achieved through hardware-dependent microbatching and gradient accumulation.  Training uses NF4 4-bit quantization with double quantization and bf16 compute, together with causal-LM LoRA adapters.

For GemmaX2, Hala-9B, AceGPT, and Fanar, translation is formatted as a direct instruction of the form ``Translate the following text from \{source language\} to \{target language\}: \{sentence\} Translation:''; the target text follows this prefix during supervised training.  NLLB uses source- and target-language codes, with the target language forced at decoder start.  MADLAD prepends the target-language tag to the source.  TranslateGemma uses its required chat template with source- and target-language codes rather than the flat instruction template; the source sentence is supplied in the user turn and the reference translation in the assistant turn during training.

## 4.4 Pre-processing, inference, and evaluation

The loader strips empty source--target pairs while preserving alignment and otherwise applies no heuristic text normalization before native model tokenization.  Decoded outputs are Unicode-NFC normalized.  The legacy inference implementations use beam search ($b=4$), repetition penalty 1.3, no-repeat 3-gram blocking, length penalty 0.8, and a generation cap determined by the smaller of 512 tokens and 2.5 times the encoded source length (256 new tokens for GemmaX2).  The newer LLM evaluation records deterministic greedy decoding ($b=1$, no sampling) with at most 256 new tokens; Hala-9B, AceGPT, and Fanar use repetition penalty 1.3 and no-repeat 3-gram blocking, whereas these two controls are disabled for TranslateGemma.  TranslateGemma is evaluated in full bf16 precision because its recorded NF4 inference path produced invalid logits; this differs from its NF4 QLoRA training configuration.

We report corpus-level COMET-22 (\texttt{Unbabel/wmt22-comet-da}), chrF2++ (SacreBLEU with word order 2), BLEU, and TER.  COMET-22 consumes source, hypothesis, and reference and is the primary semantic metric; BLEU, chrF2++, and TER provide complementary lexical, character/word-overlap, and edit-distance views.  BLEU tokenization is target-specific: \texttt{intl} for Arabic, \texttt{13a} for English, and \texttt{flores101} for Hindi and Urdu.  Higher scores are better except for TER.  Directional results are computed independently and macro-averaged across the six directions when aggregate comparisons are reported.  Although the legacy evaluation module includes COMET-Kiwi, the final result artifacts and figures contain only the four metrics above; COMET-Kiwi is not reported.

## Verification checklist

- [x] Model list verified from the analysis script, checkpoints, manifests, and evaluation artifacts.
- [x] Recorded parameter sizes and newer-model revisions verified from model identifiers/manifests.
- [x] Adaptation methods and LoRA configurations verified from training configuration and adapter files.
- [x] Legacy and newer training configurations verified from configuration/manifests.
- [x] Six translation directions and metric implementations verified from code and result artifacts.
- [x] Corpus diagnostics and nominal split sizes verified from the EDA artifacts and dataset files.
- [x] Zero-shot and fine-tuned result artifacts verified for all seven models.

## Appendix candidates

- Full checkpoint revisions, complete LoRA target-module lists, trainable-parameter counts, and per-direction microbatch/accumulation settings.
- The complete corpus-analysis tables and plots (length distributions, vocabulary coverage, OOV lists, n-gram overlap, and leakage checks).
- Exact prompt serializations and chat-template examples, including TranslateGemma's language-code fields.
- Full decoding settings by model and all per-direction metric tables.

## Items requiring confirmation

- Immutable revision hashes are absent for NLLB-200, MADLAD-400, and GemmaX2.
- The checked-in reverse-direction raw training files for Hindi-to-Arabic and Urdu-to-Arabic have substantially fewer lines than their Arabic-side counterparts, whereas all direction manifests record the nominal pair-level counts.  The released files therefore cannot reproduce those reverse-direction runs without clarification of the data snapshot used for training.
- The development split is both the recorded checkpoint-selection split and the split used for all fine-tuned result artifacts.  The legacy zero-shot runner is documented as using \texttt{devtest}; a separate held-out test evaluation and a uniformly matched zero-shot/fine-tuned split are not verified.
