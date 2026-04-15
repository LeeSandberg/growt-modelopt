"""Example: Quantize a ViT model with Growt audit."""

import torch
from torch.utils.data import DataLoader, TensorDataset

# import modelopt.torch.quantization as mtq
from growt_modelopt import growt_quantize

# Load your model
# model = timm.create_model("vit_base_patch16_224", pretrained=True)

# Prepare data
# train_dl = DataLoader(train_dataset, batch_size=32)
# deploy_dl = DataLoader(deploy_dataset, batch_size=32)
# calib_dl = DataLoader(calib_dataset, batch_size=32)

# def forward_loop(model):
#     for batch in calib_dl:
#         model(batch[0].cuda())

# Instead of: model = mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)
# model, audit = growt_quantize(
#     model,
#     config=mtq.FP8_DEFAULT_CFG,
#     forward_loop=forward_loop,
#     train_data=train_dl,
#     deploy_data=deploy_dl,
#     fail_on_red_flag=True,
# )
# print(f"Audit: {audit.diagnosis} — {audit.report}")
