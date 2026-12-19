# 20262R0136DATA30400: Review-to-Product Retrieval

## Task
Given five customer reviews, identify the corresponding product from a catalog of 50,000 products. For each test query, the system returns 10 distinct product IDs ranked by relevance, evaluated using Recall@10. Each query has exactly one correct product.

## Method
We developed a hybrid retrieval and Learning-to-Rank pipeline combining BM25 and fine-tuned Contriever to capture both lexical and semantic similarities between customer reviews and product descriptions. Contriever (`facebook/contriever-msmarco`) was fine-tuned using labelled review-product pairs with BM25 hard negatives and Multiple Negatives Ranking Loss. The two retrieval systems are combined using weighted Reciprocal Rank Fusion (RRF, α = 0.4) to generate a pool of 100 candidate products per query. Finally, a LightGBM LambdaMART model uses retrieval ranks and semantic similarity features to re-rank the candidates and produce the final top-10 predictions.

## Setup
Environment:
- Platform: AWS SageMaker
- Instance: ml.g6.2xlarge
- GPU: NVIDIA L4 (a CUDA GPU is required for fine-tuning and encoding)
- Python: 3.10

### Installation
```bash
git clone https://github.com/zzatiti/20262R0136DATA30400.git
cd 20262R0136DATA30400
pip install -r requirements.txt
```

The pretrained Contriever model (`facebook/contriever-msmarco`) is downloaded automatically when running the dense retrieval notebooks. The fine-tuned checkpoint is optional, because `run.sh` re-trains it (see [Fine-tuned Model](#fine-tuned-model)).

## Data
Download the competition datasets and place the following files inside the `data/` directory:

```
data/
├── catalog.json
├── train_gold.json
└── test_queries.json
```

- `catalog.json`: Product catalog containing 50,000 products.
- `train_gold.json`: Labelled training examples containing customer reviews and their corresponding product IDs.
- `test_queries.json`: Unlabelled test queries containing five customer reviews per instance.

## Reproduce
```bash
bash run.sh
```

`run.sh` executes notebooks 02 → 03 → 04 → 05_hybrid_ltr_v2 in order and writes the final submission to `submissions/2024320357_final.csv`. Notebook 04 re-trains the model (about 50 minutes on an L4). To skip training, download the checkpoint (see [Fine-tuned Model](#fine-tuned-model)) and skip the training cell in 04.

## Notebook Overview
| Notebook | Description | Main Outputs |
|---|---|---|
| `01_data_exploration` | Loads and explores the datasets, preprocesses product descriptions and customer reviews, creates a reproducible 90/10 training-validation split, and defines Recall@10 evaluation. | – |
| `02_bm25` | Implements optimized BM25 retrieval using sparse matrix operations. Benchmarks retrieval performance and generates top-50 product candidates for training, and top-100 for validation and test queries. | `submissions/bm25.csv` |
| `03_dense_zeroshot` | Implements zero-shot dense retrieval using pretrained Contriever. Generates product and review embeddings, compares concatenated-review and mean-of-reviews representations, and retrieves top-100 candidates using embedding similarity. | `submissions/contriever.csv` |
| `04_finetune_dense` | Fine-tunes Contriever (2 epochs) using labelled review-product pairs, BM25 hard negatives (ranks 3–49, excluding the gold product), and Multiple Negatives Ranking Loss. Generates fine-tuned embeddings and dense retrieval predictions. | `outputs/contriever_ft_v2/`, `submissions/contriever_ft_v2.csv` |
| `05_hybrid_ltr_v2` | Combines BM25 and fine-tuned Contriever v2 using weighted RRF (α = 0.4). Extracts retrieval and semantic similarity features, trains a LightGBM LambdaMART re-ranker, and generates final ranked predictions. | `submissions/hybrid_rrf_v2.csv`, `submissions/2024320357_final.csv` |
| `06_cross_encoder` | Cross-encoder re-ranker experiment. Ablation only: not used in the final submission and not run by `run.sh`. | – |

## Results
The following table summarizes the validation and Kaggle Recall@10 scores achieved by different approaches.

| Method | Validation R@10 | Kaggle R@10 |
|---|---|---|
| BM25 | 0.394 | 0.40527 |
| Contriever zero-shot (mean of reviews) | 0.393 | 0.40769 |
| Contriever fine-tuned (v1, random negatives) | 0.4845 | 0.54043 |
| Contriever fine-tuned (v2, BM25 hard negatives, 2 epochs) | 0.501 | – |
| Hybrid RRF (α = 0.4, FT v1) | 0.5985 | 0.63400 |
| LTR (FT v1) | 0.6125 | 0.64850 |
| **LTR with FT v2 (Final)** | **0.6200** | **0.66643** |

The final hybrid retrieval and Learning-to-Rank system achieved a Kaggle Recall@10 of 0.66643, improving the BM25 baseline from 0.40527 by approximately 64.4% in relative terms.

## Reproducibility
All experiments use random seed 42, including Python, NumPy, PyTorch, the 90/10 training-validation split, and hard-negative sampling. LightGBM uses `random_state=42` and `deterministic=True` to improve reproducibility. Small numerical differences may occur across GPU hardware and software environments.

## Fine-tuned Model
The fine-tuned Contriever v2 checkpoint is too large to include in the GitHub repository.

Download `contriever_ft_v2.zip` here: https://drive.google.com/drive/folders/1bfELz2GGwvgbeQOvrEwlBKrXY3p8FQuy?usp=sharing

Then extract it into `outputs/`:
```bash
unzip contriever_ft_v2.zip -d outputs/
```

The result should be:
```
outputs/
└── contriever_ft_v2/
```
This directory contains the saved Sentence Transformers model files required for loading the fine-tuned checkpoint.

## Repository
GitHub: https://github.com/zzatiti/20262R0136DATA30400
