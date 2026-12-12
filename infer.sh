export CUDA=0
export CHECKPOINT_DIR="rtarun1/silica-v1-0"
export INTRINSICS_TXT="example/intrinsics.txt"

# reduce resolution if cuda memory is insufficient or need faster inference, but this may reduce the quality of the output
export RESOLUTION=768

# 1. Depth test set (RGB + raw sensor depth)
CUDA_VISIBLE_DEVICES=$CUDA uv run python -m silica_core.infer \
	--pretrained_model_name_or_path="$CHECKPOINT_DIR" \
	--seed=42 \
	--input_dir="example/depth_test/raw_rgb" \
	--input_sensor_depth_dir="example/depth_test/raw_sensor_depth" \
	--processing_res=$RESOLUTION \
	--output_dir="example/depth_test/output" \
	--intrinsics_file="$INTRINSICS_TXT"

# 2. Segmentation test set (RGB only)
CUDA_VISIBLE_DEVICES=$CUDA uv run python -m silica_core.infer \
	--pretrained_model_name_or_path="$CHECKPOINT_DIR" \
	--seed=42 \
	--input_dir="example/segmentation_test/raw_rgb" \
	--processing_res=$RESOLUTION \
	--output_dir="example/segmentation_test/output" \
	--intrinsics_file="$INTRINSICS_TXT"