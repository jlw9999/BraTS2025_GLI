#!/bin/bash

# 设置错误时退出
set -e

# 从命令行参数获取输入输出路径，如果没有提供则使用环境变量
INPUT_FOLDER=${1:-$INPUT_FOLDER}
OUTPUT_FOLDER=${2:-$OUTPUT_FOLDER}

# 设置环境变量
export RESULTS_FOLDER="/MedNext/checkpoints"

# 创建临时目录存放fold预测结果
TEMP_PREDICTIONS_DIR="/tmp/fold_predictions"
mkdir -p $TEMP_PREDICTIONS_DIR

echo "Starting BraTS2025 prediction with 5-fold cross-validation..."
echo "Input folder: $INPUT_FOLDER"
echo "Output folder: $OUTPUT_FOLDER"

# 使用 5 个 fold 分别预测
for FOLD in 0 1 2 3 4; do
  echo "Processing fold $FOLD..."
  
  mednextv1_predict \
    -i "$INPUT_FOLDER" \
    -o "$TEMP_PREDICTIONS_DIR/predictions_fold${FOLD}" \
    -t Task050_BraTS2025_All \
    -f $FOLD \
    -m 3d_fullres \
    -tr nnUNetTrainerV2_MedNeXt_S_kernel3 \
    -p nnUNetPlansv2.1_trgSp_1x1x1 \
    --save_npz
    
  echo "Fold $FOLD completed successfully."
done

echo "All folds completed. Starting ensemble..."

# 融合五折结果
mednextv1_ensemble \
  -f "$TEMP_PREDICTIONS_DIR/predictions_fold0" \
     "$TEMP_PREDICTIONS_DIR/predictions_fold1" \
     "$TEMP_PREDICTIONS_DIR/predictions_fold2" \
     "$TEMP_PREDICTIONS_DIR/predictions_fold3" \
     "$TEMP_PREDICTIONS_DIR/predictions_fold4" \
  -o "$OUTPUT_FOLDER"

echo "Ensemble completed. Results saved to $OUTPUT_FOLDER"

# 清理临时文件
rm -rf $TEMP_PREDICTIONS_DIR
echo "Temporary files cleaned up."