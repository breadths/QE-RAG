import os
os.environ["CUDA_VISIBLE_DEVICES"] = '2'
import argparse
from flashrag.config import Config
from flashrag.utils import get_dataset
from flashrag.pipeline import SequentialPipeline, SequentialPipeline_raqc
from flashrag.prompt import PromptTemplate
from transformers import AutoModelForCausalLM, AutoTokenizer
import ast


parser = argparse.ArgumentParser()
parser.add_argument("--model_path", type=str,default="/data1/css/models/Meta-Llama-3-8B-Instruct")
parser.add_argument("--retriever_path", type=str,default="/data1/songjindong/data1/model/bge-base-en-v1.5/")
parser.add_argument("--data_dir", type=str,default="")
parser.add_argument("--dataset_name", type=str,default="")
parser.add_argument("--split", type=str,default="")
parser.add_argument("--index_path", type=str,default="./")
parser.add_argument("--corpus_path", type=str,default="/data1/songjindong/data1/datasets/wiki-18.jsonl")
parser.add_argument("--gpu_id", type=int,default=1)
parser.add_argument("--test_sample_num", type=int,default=1000)
parser.add_argument("--retrieval_topk", type=int,default=3)
parser.add_argument("--is_qc", type=int,default=0)



args = parser.parse_args()

config_dict = {
    # "gpu_id":int(args.gpu_id),
    "data_dir": args.data_dir,
    "dataset_name": args.dataset_name,
    "split": [args.split],
    "index_path": args.index_path,
    "corpus_path": args.corpus_path,
    "model2path": {"bge": args.retriever_path, "llama3-8B-instruct": args.model_path},
    "generator_model": "llama3-8B-instruct",
    "retrieval_method": "bge",
    "metrics": ["em", "f1", "acc"],
    "retrieval_topk": args.retrieval_topk,
    "save_intermediate_data": True,
}

config = Config(config_dict=config_dict)

all_split = get_dataset(config)

test_data = all_split[args.split]

prompt_templete = PromptTemplate(
    config,
    system_prompt="Answer the question based on the given document. \
                    Only give me the answer and do not output any other words. \
                    \nThe following are given documents.\n\n{reference}",
    user_prompt="Question: {question}\nAnswer:",
)

from flashrag.utils import get_generator

generator = get_generator(config)

if args.is_qc:
    # ra-qcg
    pipeline = SequentialPipeline_raqc(config, prompt_template=prompt_templete, generator=generator)
else:
    # base
    pipeline = SequentialPipeline(config, prompt_template=prompt_templete, generator=generator)



output_dataset = pipeline.run(test_data, do_eval=True)
print("---generation output---")
