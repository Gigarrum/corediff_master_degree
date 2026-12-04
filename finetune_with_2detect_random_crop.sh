python main.py\
 --model_name corediff\
 --run_name finetunning_mayo_150k_with_100k_2detect_random_crop\
 --batch_size 32\
 --max_iter 250000\
 --resume_iter 150000\
 --image_size 512\
 --train_dataset 2detect\
 --test_dataset 2detect\
 --test_id 9\
 --context\
 --only_adjust_two_step\
 --save_freq 500\
 --context_mock_strategy_for_1st_and_last_frames copy_neighbor\
 --normalization_strategy min_max\
 --train_set_crop_strategy random\
 --val_set_crop_strategy random\


