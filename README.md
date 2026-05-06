# Implementation of QE-RAG
This is the official implementation of the paper "QE-RAG: A Robust Retrieval-Augmented Generation Benchmark for Query Entry Errors" based on PyTorch.

## File Structure
```shell
.
├── dataset  # * dataset path
│   ├── hotpotqa
│   ├── nq
│   ├── ...
│   └── webqa
├── models  # QER and RA-QCG
│   ├── QER # retrieval model training
│   └── RA-QCG # rag query correction
└── benchmark  # * evaluation benchmark
    ├── flashrag  # * requirements codes from flashrag
    ├── evaluate  # * codes for evaluation
    └── shell  # * script for quick evaluation
```


## Satisfy the requirements
You need to check it according to the requirements file.

```
# QE-RAG
conda create -n QE-RAG python=3.10
conda activate QE-RAG
pip install -r requirements.txt
```

## Quick Start

### Model preparation

The bge-base-en-v1.5, Llama3-8b-Instruct, Qwen2-7b-Instruct can be downloaded from [huggingface](https://huggingface.co/models).

### Data preparation.

Check folder `datasets` for details.

### Retrieval Model Training

Training

```bash
cd models/QER
# all correct queries
sh train_cl_bge.sh

# QER
sh train_qe_cl_bge.sh
```

After establishing an index using the trained retrieval model, proceed with testing.

Check folder `models/QER` for details.

### Establishing index.

Establishing an index for trained retrieval models.

```bash
cd benchmark
python -m flashrag.retriever.index_builder \
    --retrieval_method bge_base \
    --model_path ./bge_qe_cl \
    --corpus_path ./wiki-18.jsonl \
    --save_dir indexes/ \
    --use_fp16 \
    --max_length 512 \
    --batch_size 256 \
    --pooling_method cls \
    --faiss_type Flat \
    --faiss_gpu \
    --save_embedding
```


### RA-QCG

After fine-tuning the LLM with 1000 pieces of data, merge lora, and replace the LLM during the test.

```bash
cd models/RA-QCG
# RA-QC SFT 
sh llama_factory/raqc_sft.sh

# merge lora
sh llama_factory/merge_sft.sh
```

Check folder `models/RA-QCG` for details.

### Get RAG Results

```bash
cd benchmark/shell
# for base
sh evaluate_base_llama.sh

sh evaluate_base_qwen.sh

# for RA-QCG
sh evaluate_raqc_llama.sh

sh evaluate_raqc_qwen.sh
```


## Reference
The QE-RAG benchmark is built based on the following projects:
- [FlashRAG](https://github.com/RUC-NLPIR/FlashRAG)
- [Sentence Transformers](https://huggingface.co/sentence-transformers)
- [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)

## Environments
We conducted the experiments based on the following environments:
* CUDA Version: 11.4
* torch version: 2.2.0
* OS: Ubuntu 18.04.5 LTS
* GPU: NVIDIA Geforce RTX A6000
* CPU: Intel(R) Xeon(R) Silver 4214 CPU @ 2.20GHz