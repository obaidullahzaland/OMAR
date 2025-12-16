# Diffusion Model Assisted One-Shot Federated Learning with Malicious Clients Robustness 

This repository contains the implementation code for the paper "Diffusion Model Assisted One-Shot Federated Learning with Malicious Clients Robustness"

## Reqirements 
torch==1.13.1
torchvision==0.13.1
diffusers==0.11.1
accelerate==0.15.0
transformers==4.25.1
bitsandbytes==0.35.4


### How to run

To run the code with the NICO DG dataset with 60% of the categories malicious and a label_flip attack. Make sure that you have downloaded the datasets, and stored it in a single h5 file for every category-domain pair.
```
python main_nicodg.py --cat_pct 60 --clients 12 --attack label_flip
```