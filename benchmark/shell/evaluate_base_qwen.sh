
# qwen
# take 20% corrupted as examples, others chage the split
# bge
python benchmark/evaluate/llama3_pipline.py --data_dir /data1/songjindong/data1/datasets --dataset_name nq --split "test" --index_path /data1/songjindong/indexes/bge_Flat.index --retriever_path /data1/songjindong/data1/model/bge-base-en-v1.5 --gpu_id 0

python benchmark/evaluate/llama3_pipline.py --data_dir /data1/songjindong/data1/datasets --dataset_name popqa --split "test" --index_path /data1/songjindong/indexes/bge_Flat.index --retriever_path /data1/songjindong/data1/model/bge-base-en-v1.5 --gpu_id 1

python benchmark/evaluate/llama3_pipline.py --data_dir /data1/songjindong/data1/datasets --dataset_name hotpotqa --split "test" --index_path /data1/songjindong/indexes/bge_Flat.index --retriever_path /data1/songjindong/data1/model/bge-base-en-v1.5 --gpu_id 1

python benchmark/evaluate/llama3_pipline.py --data_dir /data1/songjindong/data1/datasets --dataset_name web_questions --split "test" --index_path /data1/songjindong/indexes/bge_Flat.index --retriever_path /data1/songjindong/data1/model/bge-base-en-v1.5 --gpu_id 1

python benchmark/evaluate/llama3_pipline.py --data_dir /data1/songjindong/data1/datasets --dataset_name trivalqa --split "test" --index_path /data1/songjindong/indexes/bge_Flat.index --retriever_path /data1/songjindong/data1/model/bge-base-en-v1.5 --gpu_id 1

python benchmark/evaluate/llama3_pipline.py --data_dir /data1/songjindong/data1/datasets --dataset_name 2wikimultihopqa --split "test" --index_path /data1/songjindong/indexes/bge_Flat.index --retriever_path /data1/songjindong/data1/model/bge-base-en-v1.5 --gpu_id 1



