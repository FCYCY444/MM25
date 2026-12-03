coco_path=$1
python3 -m torch.distributed.launch --nproc_per_node=4 main.py \
	--output_dir logs/DINO/Strip-mlp-t-12ep-0505 --save_log --find_unused_params -c config/DINO/DINO_4scale_strip_mlp.py --coco_path $coco_path \
	--options dn_scalar=100 embed_init_tgt=False \
	dn_label_coef=1.0 dn_bbox_coef=1.0 use_ema=False \
	dn_box_noise_scale=1.0
