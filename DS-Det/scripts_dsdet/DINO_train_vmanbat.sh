coco_path=$1
python -m torch.distributed.launch --nproc_per_node=4 main.py \
	--output_dir logs/DINO/R50-MS4-0515-vmambat --save_log --find_unused_params -c config/DINO/DINO_4scale_vmambat.py --coco_path $coco_path \
	--options dn_scalar=100 embed_init_tgt=False \
	dn_label_coef=1.0 dn_bbox_coef=1.0 use_ema=False \
	dn_box_noise_scale=1.0