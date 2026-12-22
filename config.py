# IT7207 Capstone - shared settings for the SageMaker notebooks.
#
# The AWS Academy sandbox creates a NEW bucket each session.
# At the start of each session: open this file in JupyterLab, paste the
# DemoBucket name (Sandbox > Details > Show) between the quotes, and save.
#
# Do NOT commit a real bucket name to GitHub - keep the placeholder there.

BUCKET = "PASTE_BUCKET_NAME_HERE"

PREFIX = "it7207-capstone"          # folder inside the bucket
TRAIN_INSTANCE = "ml.m5.large"      # permitted training instance type
INFERENCE_INSTANCE = "ml.m5.large"  # permitted endpoint / batch transform instance type
XGB_VERSION = "1.7-1"               # SageMaker built-in XGBoost container version
SEED = 42
