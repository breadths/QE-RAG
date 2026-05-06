
# llama
# take 20% corrupted as examples, others chage the split
# bge
python benchmark/evaluate/llama3_pipline.py --data_dir ../../datasets/nq --dataset_name nq --split "test_new_2" --index_path ./bge_qe_cl_Flat.index --retriever_path ./bge_qer_cl --gpu_id 1  --is_qc 1

python benchmark/evaluate/llama3_pipline.py --data_dir ../../datasets/popqa --dataset_name popqa --split "test_new_2" --index_path ./bge_qe_cl_Flat.index --retriever_path ./bge_qer_cl --gpu_id 1 --is_qc 1

python benchmark/evaluate/llama3_pipline.py --data_dir ../../datasets/hotpotqa --dataset_name hotpotqa --split "test_new_2" --index_path ./bge_qe_cl_Flat.index --retriever_path ./bge_qer_cl --gpu_id 1 --is_qc 1

python benchmark/evaluate/llama3_pipline.py --data_dir ../../datasets/web_questions --dataset_name web_questions --split "test_new_2" --index_path ./bge_qe_cl_Flat.index --retriever_path ./bge_qer_cl --gpu_id 1 --is_qc 1

python benchmark/evaluate/llama3_pipline.py --data_dir ../../datasets/trivalqa --dataset_name trivalqa --split "test_new_2" --index_path ./bge_qe_cl_Flat.index --retriever_path ./bge_qer_cl --gpu_id 1 --is_qc 1

python benchmark/evaluate/llama3_pipline.py --data_dir ../../datasets/2wikimultihopqa --dataset_name 2wikimultihopqa --split "test_new_2" --index_path ./bge_qe_cl_Flat.index --retriever_path ./bge_qer_cl --gpu_id 1 --is_qc 1




