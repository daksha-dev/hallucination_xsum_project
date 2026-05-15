# Evaluating Hallucination in Neural Text Summarization Systems Using XSum

## Problem Statement
Neural abstractive summarizers can produce fluent summaries that are not fully supported by the source document. This project evaluates that factual inconsistency problem on XSum by comparing two pretrained transformer summarizers with lexical overlap, document-summary similarity, entity support, and a factuality score.

## Dataset Description
The experiment uses the Hugging Face `EdinburghNLP/xsum` dataset. The executed run used the `validation` split with `500` sampled examples and seed `42`. The sampled rows are saved before inference so both models are evaluated on exactly the same documents.

## Architecture / Workflow
Dataset loading -> deterministic sampling -> preprocessing for TF-IDF -> BART and PEGASUS generation -> ROUGE, TF-IDF, entity hallucination, and factuality scoring -> CSV reports and matplotlib figures.

## Models Used
- `facebook/bart-large-xsum`
- `google/pegasus-xsum`

Generation status:
- bart: real_transformer_generation
- pegasus: real_transformer_generation

## Metrics Used
ROUGE-1, ROUGE-2, and ROUGE-L compare generated summaries with XSum references. TF-IDF cosine similarity compares cleaned source documents with cleaned generated summaries. Entity hallucination rate measures generated named entities that are not found in the source. The factuality metric used in this run was `factuality_proxy_score`.

## Results
| model | avg_rouge1 | avg_rouge2 | avg_rougeL | avg_tfidf_cosine | avg_factuality_score | factuality_metric_name | avg_entity_hallucination_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bart | 0.4469 | 0.2188 | 0.3671 | 0.1934 | 0.3611 | factuality_proxy_score | 0.4712 |
| pegasus | 0.4681 | 0.2420 | 0.3922 | 0.1804 | 0.3526 | factuality_proxy_score | 0.4752 |

## Discussion
Based on average ROUGE-L, `pegasus` had the better lexical overlap with the reference summaries in this run. Based on average factuality score, `bart` had the better consistency score. The lower entity hallucination rate was obtained by `bart`. Entity analysis mainly highlights possible extrinsic hallucination: named entities introduced in a generated summary without direct support in the source document. ROUGE and factuality can disagree because ROUGE rewards overlap with the reference summary, while factuality measures whether the generated content is supported by the source document.

## Limitations
The entity check only detects named-entity mismatches and cannot catch every factual error. TF-IDF similarity is a lightweight lexical proxy. If SummaC is unavailable, the fallback factuality score is not a replacement for human factuality annotation.

## Future Scope
Future work can add human annotation, larger sample sizes, stronger NLI-based factuality metrics, newer summarization models, and error categories for intrinsic and extrinsic hallucination.

## Factuality Fallback Note
SummaC was not used successfully. Error or reason captured by the run: `SummaC initialized but failed during scoring: transformers.tokenization_utils_fast.PreTrainedTokenizerFast._batch_encode_plus() got multiple values for keyword argument 'truncation_strategy'`
