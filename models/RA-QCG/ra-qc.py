import os
os.environ["CUDA_VISIBLE_DEVICES"] = '1'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import re
device = "cuda" # the device to load the model onto
import json
from tqdm import tqdm
mode_name_or_path = "/merge/qc_raft"

import argparse
from argparse import Namespace
parser = argparse.ArgumentParser(description="Help info:")
parser.add_argument('--test_file', type=str,  help='test_file')
parser.add_argument('--retrieve_file', type=str,  help='retrieve_file')
parser.add_argument('--output_file', type=str,  help='output_file')
parser.add_argument('--setting', type=str,  help='setting')

args = parser.parse_args()


def get_model():
    tokenizer = AutoTokenizer.from_pretrained(mode_name_or_path, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(mode_name_or_path, torch_dtype=torch.bfloat16,  device_map="auto").eval()
  
    return tokenizer, model

def generate(model,tokenizer,prompt):
    with torch.no_grad():
        # prompt
        messages = [
            {"role": "system", "content": "Determine whether the following question has errors. If so, correct the question based on the given document, otherwise output the original question."},
            {"role": "user", "content": prompt}
        ]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = tokenizer([text], return_tensors="pt").to(device)

        generated_ids = model.generate(
            model_inputs.input_ids,
            max_new_tokens=256,
            do_sample=False
        )
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

        
        return response
tokenizer_c, model_c = get_model()


test_file=args.test_file
file_path=args.retrieve_file


data_list = []
with open(test_file, 'r', encoding='utf-8') as file:
    for line in file:
        data_list.append(json.loads(line.strip()))
data_list=data_list[:1000]

with open(file_path+"/intermediate_data.json", 'r', encoding='utf-8') as file:
    data = json.load(file)

inputt="The following are given documents.\n\n  {reference} \n \
            Question: {question}\nCorrected Question:"
for i in tqdm(range(len(data_list))):
    id1=data_list[i]['id']
    id2=data[i]['id']
    if id1==id2:
        qq=data_list[i]['question']
        data_list[i]['orr']=qq
        
        ref=data[i]['output']['retrieval_result']
        format_reference = ""
        for idx, doc_item in enumerate(ref):
            content = doc_item["contents"]
            title = content.split("\n")[0]
            text = "\n".join(content.split("\n")[1:])
            format_reference += f"Doc {idx+1}(Title: {title}) {text}\n"
        
        new_ques_c=inputt.replace('{reference}',format_reference).replace('{question}',qq)
        new_ques=generate(model_c,tokenizer_c,new_ques_c)
        new_ques=new_ques.strip()
        
        data_list[i]['question']=new_ques
    else:
        print('error')
        break
        
outout_file=args.output_file
with open(outout_file, 'w') as jsonl_file:
    for data in data_list:
        json_str = json.dumps(data, ensure_ascii=False)
        jsonl_file.write(json_str + '\n')