# Sources and reproducibility

## Hugging Face datasets
- [MIT-WAL/Gemini_3.1_202_Task_AI_Exposure_Scores](https://huggingface.co/datasets/MIT-WAL/Gemini_3.1_202_Task_AI_Exposure_Scores) — task text and identifiers.
- [MIT-WAL/evidence-grounded-ai-exposure](https://huggingface.co/datasets/MIT-WAL/evidence-grounded-ai-exposure) — research task and occupation exposure estimates.
- [Nason/onet-database](https://huggingface.co/datasets/Nason/onet-database) — O*NET occupations, titles and skills.
- [Anthropic/EconomicIndex](https://huggingface.co/datasets/Anthropic/EconomicIndex) — separate observed Claude usage context.

## Hugging Face models
- [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) — fine-tuned for exposure regression in notebook 02; original encoder also benchmarked for title search.
- [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) — pretrained title embeddings.
- [answerdotai/ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) and [microsoft/deberta-v3-small](https://huggingface.co/microsoft/deberta-v3-small) — optional competing regression encoders in notebook 02.

The source/model manifests specify exact Hugging Face revisions. Default data and model files are downloaded from immutable URLs and checked against SHA-256 hashes. The optional extra encoders use pinned Hugging Face revisions. Repository cards and original research publications describe upstream attribution and licensing. The training script saves the exact experiment configuration and never uploads a model to Hugging Face.
