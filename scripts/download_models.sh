#!/usr/bin/env sh
# Downloads the public pretrained weights into models/ (all run locally).
set -e
mkdir -p models
cd models
# 1. Person detection + 17 keypoints + tracking: YOLO11m-pose (Ultralytics, AGPL-3.0)
[ -f yolo11m-pose.pt ] || curl -L -o yolo11m-pose.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m-pose.pt
# 2. Head pose for shelf attention: WHENet ONNX (PINTO0309 port, BSD-3)
[ -f whenet_1x3x224x224_prepost.onnx ] || curl -L -o whenet_1x3x224x224_prepost.onnx \
  https://github.com/PINTO0309/HeadPoseEstimation-WHENet-yolov4-onnx-openvino/releases/download/v1.0.4/whenet_1x3x224x224_prepost.onnx
# 3. Image embeddings for staff recognition: DINOv2-small (Meta, Apache-2.0)
[ -d dinov2-small ] || python -c "from huggingface_hub import snapshot_download; snapshot_download('facebook/dinov2-small', local_dir='dinov2-small', allow_patterns=['config.json','model.safetensors','preprocessor_config.json'])"
echo "models ready"
