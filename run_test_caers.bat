@echo off
REM ================================
REM Run test_caers.py with all args
REM ================================

REM Path to your dataset (flat folder of test images)
set DATASET_ROOT=E:\LLM FYP\Exp-CLIP-main\datasets\CAER-S\test

REM Path to CAER-S mapping file (for WAR/UAR)
set MAPPING_FILE=E:\LLM FYP\Exp-CLIP-main\datasets\CAER-S\list_patition_label.txt

REM Path to your checkpoint
set CHECKPOINT=E:\LLM FYP\Exp-CLIP-main\myproject_checkpoint\CAERS_run1-model.pth

REM Job ID (used in output filenames)
set JOB_ID=CAERS_run1

REM Run zero-shot with prompts
python test_caers.py ^
  --mode zero-shot ^
  --dataset-root "%DATASET_ROOT%" ^
  --mapping-file "%MAPPING_FILE%" ^
  --checkpoint "%CHECKPOINT%" ^
  --prompt-type "Expression Ensemble Ten" ^
  --class-order "['Anger','Disgust','Fear','Happy','Neutral','Sad','Surprise']" ^
  --job-id "%JOB_ID%"

pause
