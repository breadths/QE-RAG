# bge
export CUDA_VISIBLE_DEVICES=2

python train.py \
    --model_name our_bge \
    --model_name_or_path bge-base-en-v1.5 \
    --train_file train_new_triple_base.csv \
    --eval_file dev_new_triple_base.csv \
    --output_dir bge_base_cl \
    --gradient_checkpointing True \
    --num_train_epochs 1 \
    --per_device_train_batch_size 64 \
    --per_device_eval_batch_size 64 \
    --gradient_accumulation_steps 1 \
    --learning_rate 2e-5 \
    --max_seq_length 256 \
    --pad_to_max_length True \
    --pooler_type avg \
    --overwrite_output_dir \
    --temp 0.02 \
    --loss_type cos \
    --dataloader_drop_last True \
    --do_train \
    --do_eval \
    --fp16 \
    "$@"
