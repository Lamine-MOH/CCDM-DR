print("\n===================================================================================================")

import os
import math
import json
from abc import abstractmethod
import random
import sys

from PIL import Image
import requests
import numpy as np
import torch
import torchvision
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torchvision.utils import save_image
from tqdm import tqdm
import matplotlib.pyplot as plt
import h5py
import gc
import copy
import timeit
from datetime import datetime 
import yaml

from opts import parse_opts
from models import UNet_EDM, UNet_CCDM, resnet18_aux_regre, DiT_models
from dataset import LoadDataSet
from label_embedding import LabelEmbed
from diffusion import ElucidatedDiffusion
from trainer import Trainer
from utils import get_parameter_number, SimpleProgressBar, IMGs_dataset, compute_entropy, predict_class_labels, cal_std_dask
from evaluation.evaluator import Evaluator


##############################################
''' Settings '''
args = parse_opts()

# seeds
random.seed(args.seed)
torch.manual_seed(args.seed)
torch.backends.cudnn.deterministic = True
cudnn.benchmark = False
np.random.seed(args.seed)

# AMP precision: resolve "auto" and validate bf16 support before training.
if args.train_mixed_precision == "auto":
    if not args.train_amp:
        args.train_mixed_precision = "no"
    elif torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        args.train_mixed_precision = "bf16"
    else:
        args.train_mixed_precision = "fp16"
    print("\n AMP precision auto-selected: {}".format(args.train_mixed_precision))
elif args.train_mixed_precision == "bf16" and args.train_amp:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        raise ValueError(
            "--train_mixed_precision bf16 requires an Ampere+ GPU "
            "(compute capability >= 8.0); use fp16 or auto.")
    print("\n AMP precision: bf16")

if args.torch_model_path!="None":
    os.environ['TORCH_HOME']=args.torch_model_path

# load yaml: detailed network configurations
with open(args.model_config) as f:
    model_config = yaml.safe_load(f)

assert model_config["data"]["image_size"] == args.image_size
assert model_config["data"]["num_channels"] == args.num_channels
if "label_dim" in model_config.get("model", {}):
    assert model_config["model"]["label_dim"] == args.dim_embed, \
        "model_config['model']['label_dim'] {} != --dim_embed {}".format(
            model_config["model"]["label_dim"], args.dim_embed)

if args.cond_drop_prob is not None:
    if not (0.0 <= args.cond_drop_prob < 1.0):
        raise ValueError("--cond_drop_prob must be in [0, 1), got {}".format(args.cond_drop_prob))
    model_config["model"]["cond_drop_prob"] = float(args.cond_drop_prob)
    print("\n Overriding cond_drop_prob: {}".format(model_config["model"]["cond_drop_prob"]))

if args.cond_norm is not None:
    if model_config["name"] != "UNet_EDM":
        raise ValueError("--cond_norm is only supported for UNet_EDM")
    model_config["model"]["cond_norm"] = args.cond_norm
    print("\n Overriding cond_norm: {}".format(model_config["model"]["cond_norm"]))

#######################################################################################
'''                                Output folders                                  '''
#######################################################################################
path_to_output = os.path.join(args.root_path, 'output/{}_{}'.format(args.data_name, args.image_size))
os.makedirs(path_to_output, exist_ok=True)

save_setting_folder = os.path.join(path_to_output, "{}".format(args.setting_name))
os.makedirs(save_setting_folder, exist_ok=True)

setting_log_file = os.path.join(save_setting_folder, 'setting_info.txt')
if not os.path.isfile(setting_log_file):
    logging_file = open(setting_log_file, "w")
    logging_file.close()
with open(setting_log_file, 'a') as logging_file:
    logging_file.write("\n===================================================================================================")
    print(args, file=logging_file)

save_results_folder = os.path.join(save_setting_folder, 'results')
os.makedirs(save_results_folder, exist_ok=True)

path_to_fake_data = os.path.join(save_results_folder, 'fake_data')
os.makedirs(path_to_fake_data, exist_ok=True)



#######################################################################################
'''                                Make dataset                                     '''
#######################################################################################

# DRGrading: minority replication (--num_img_per_label_after_replica) feeds the
# label-embedding nets only; the diffusion trainer's real set stays unreplicated.
dataset = LoadDataSet(data_name=args.data_name, data_path=args.data_path, min_label=args.min_label, max_label=args.max_label, img_size=args.image_size, max_num_img_per_label=args.max_num_img_per_label, num_img_per_label_after_replica=args.num_img_per_label_after_replica if args.data_name != "DRGrading" else 0, train_frac=args.train_frac, train_subset_seed=args.train_subset_seed)
    
train_images, train_labels, train_labels_norm = dataset.load_train_data()
num_classes = dataset.num_classes

if args.use_ada_vic and len(train_labels) < args.min_n_per_vic:
    print("\n WARNING: the training subset has {} samples, fewer than "
          "--min_n_per_vic {}; the vicinity will use all available labels.".format(
              len(train_labels), args.min_n_per_vic))

# Label statistics (kappa, kernel_sigma, visual grid) are computed on the full
# training labels so changing --train_frac does not silently change the vicinity
# geometry or the visualisation grid.
stats_labels_norm = train_labels_norm
if getattr(dataset, "train_labels_before_subset", None) is not None:
    stats_labels_norm = dataset.fn_normalize_labels(dataset.train_labels_before_subset)

unique_labels_norm = np.sort(np.array(list(set(stats_labels_norm))))

# Persist the exact subset provenance (counts, seed, and indices when active).
if getattr(dataset, "train_subset_info", None) is not None:
    subset_info = dict(dataset.train_subset_info)
    subset_info["scope"] = args.train_subset_scope
    with open(os.path.join(save_results_folder, "train_subset.json"), "w") as f:
        json.dump(subset_info, f, indent=2)
    print("\n Saved train-subset metadata to {}".format(
        os.path.join(save_results_folder, "train_subset.json")))

if args.kernel_sigma<0:
    std_label = np.std(stats_labels_norm)
    args.kernel_sigma = 1.06*std_label*(len(stats_labels_norm))**(-1/5)

    print("\n Use rule-of-thumb formula to compute kernel_sigma >>>")
    print("\n The std of {} labels is {:.4f} so the kernel sigma is {:.4f}".format(len(stats_labels_norm), std_label, args.kernel_sigma))
##end if

if args.kappa<0:
    n_unique = len(unique_labels_norm)

    diff_list = []
    for i in range(1,n_unique):
        diff_list.append(unique_labels_norm[i] - unique_labels_norm[i-1])
    kappa_base = np.abs(args.kappa)*np.max(np.array(diff_list))

    if args.threshold_type=="hard":
        args.kappa = kappa_base
    else:
        args.kappa = 1/kappa_base**2
##end if

print("\n Kappa:{:.4f}".format(args.kappa))


#######################################################################################
'''                                EDM sigma_data                                   '''
#######################################################################################
# calculate the sigma_data for EDM
# output shape: (B)

def _check_label_type(y):
    if isinstance(y, torch.Tensor):
        return "tensor"
    elif isinstance(y, (int, float)):
        return "scalar"
    else:
        raise TypeError("labels `y` must be a scalar or a torch.Tensor.")

if args.edm_sigma_data_type == "default":  # default value for sigma_data
    print("\n EDM sigma_data: default={}".format(float(args.edm_sigma_data_default)))

    def fn_y2sigma_data(y):
        kind = _check_label_type(y)
        val = float(args.edm_sigma_data_default)

        if kind == "scalar":
            # Scalar input -> return Python float
            return val
        else:  # tensor
            # Tensor input -> return tensor with same dtype/device/shape as y
            return torch.full_like(y, fill_value=val)

elif args.edm_sigma_data_type == "global":  # global data standard deviation
    sigma_data = float(cal_std_dask(train_images))
    print("\n EDM sigma_data: global={:.6f} (EDM default 0.5)".format(sigma_data))

    def fn_y2sigma_data(y):
        kind = _check_label_type(y)
        val = sigma_data

        if kind == "scalar":
            return val
        else:  # tensor
            return torch.full_like(y, fill_value=val)

elif args.edm_sigma_data_type == "local":  # y-dependent data standard deviation

    #   y_unique      = [y_(1), ..., y_(M)]
    #   sigma_unique  = [sigma_{y_(1)}, ..., sigma_{y_(M)}]

    sigma_unique = []
    for lbl in unique_labels_norm:
        idx = np.where(train_labels_norm == lbl)[0]
        assert train_images[idx].max()>1.0
        imgs_for_label = (train_images[idx] / 255.0 - 0.5) / 0.5
        per_image_std = np.std(imgs_for_label.reshape(-1))  # standard deviation for this label
        sigma_unique.append(per_image_std)
    sigma_unique = np.array(sigma_unique, dtype=float)
    y_unique_np = np.asarray(unique_labels_norm, dtype=float)
    print("\n EDM sigma_data: local per-grade (EDM default 0.5)")
    for _lbl, _sd in zip(y_unique_np, sigma_unique):
        print("   grade {:>4g}: {:.6f}".format(float(_lbl) * args.max_label, _sd))

    def fn_y2sigma_data(y, y_unique=y_unique_np, sigma_unique=sigma_unique, shape=None):
        """
        Map label(s) y to the corresponding standard deviation sigma_y using piecewise rules:

        - If y < y_(1): use sigma_{y_(1)}.
        - If y > y_(M): use sigma_{y_(M)}.
        - If y == y_(k): use sigma_{y_(k)}.
        - If y ∈ (y_(k), y_(k+1)): use 0.5 * (sigma_{y_(k)} + sigma_{y_(k+1)}).

        Input:
            y: scalar or torch.Tensor
        Output:
            scalar -> Python float
            tensor -> torch.Tensor with same dtype/device as y
        """
        kind = _check_label_type(y)
        
        len_y_unique = len(y_unique)

        if kind == "scalar":
            # Scalar -> convert to 1D array, apply piecewise rule, convert back to float
            y_np = np.array([float(y)], dtype=float)
            orig_shape = y_np.shape
        else:
            # Tensor -> move to CPU for NumPy operations
            y_np = y.detach().cpu().numpy().astype(float)
            orig_shape = y_np.shape

        y_flat = y_np.ravel()
        idx = np.searchsorted(y_unique, y_flat, side="left")  # interval index
        
        # ensure indices do not go out of bounds
        # np.searchsorted may return len(y_unique), need to constrain to valid range
        idx_clipped = np.minimum(idx, len_y_unique - 1)
        
        res = np.empty_like(y_flat, dtype=float)

        # Case 1: exact matches
        # Use safe index access
        mask_equal = (idx < len_y_unique) & (y_flat == y_unique[idx_clipped])
        res[mask_equal] = sigma_unique[idx_clipped[mask_equal]]

        # Case 2: non-exact matches
        mask_not_equal = ~mask_equal

        # 2.1: y < y_unique[0]
        mask_left = mask_not_equal & (idx == 0)
        res[mask_left] = sigma_unique[0]

        # 2.2: y > y_unique[-1]
        mask_right = mask_not_equal & (idx == len_y_unique)  # idx may equal len_y_unique here
        res[mask_right] = sigma_unique[-1]

        # 2.3: y in between two known points
        # Fix boundary check: ensure idx is within valid range and not a boundary case
        mask_between = mask_not_equal & (idx > 0) & (idx < len_y_unique)
        idx_between = idx[mask_between]
        # For intermediate cases, use idx-1 and idx as indices (both within valid range)
        res[mask_between] = 0.5 * (
            sigma_unique[idx_between - 1] + sigma_unique[idx_between]
        )

        # Reshape to original shape
        res = res.reshape(orig_shape)
        if shape is not None:
            res = res.reshape(shape)

        if kind == "scalar":
            # Return Python float
            return float(res.reshape(-1)[0])
        else:
            # Return tensor with same dtype/device as input tensor
            return torch.from_numpy(res).to(device=y.device, dtype=y.dtype)

else:
    raise ValueError("Invalid data variance type!")

# Persist the sigma_data configuration so generate_from_ckpt.py can reconstruct
# the exact fn_y2sigma_data used for training (no silent default fallback).
sigma_meta = {"type": args.edm_sigma_data_type}
if args.edm_sigma_data_type == "default":
    sigma_meta["default_val"] = float(args.edm_sigma_data_default)
elif args.edm_sigma_data_type == "global":
    sigma_meta["default_val"] = float(sigma_data)
elif args.edm_sigma_data_type == "local":
    sigma_meta["default_val"] = None
    sigma_meta["y_unique"] = y_unique_np.tolist()
    sigma_meta["sigma_unique"] = sigma_unique.tolist()
sigma_meta_path = os.path.join(save_results_folder, "edm_sigma_data.json")
with open(sigma_meta_path, "w") as f:
    json.dump(sigma_meta, f, indent=2)
print("\n Saved sigma_data metadata to {}".format(sigma_meta_path))




#######################################################################################
'''                             label embedding method                              '''
#######################################################################################

embed_train_frac = args.train_frac if args.train_subset_scope == "all" else 1.0
embed_subset_kwargs = dict(train_frac=embed_train_frac, train_subset_seed=args.train_subset_seed)
if args.train_subset_scope == "all" and args.train_frac < 1.0:
    print("\n WARNING: --train_subset_scope all subsets the embedding dataset, but "
          "existing model_y2h/model_y2cov checkpoints are reused if present; "
          "remove them to force retraining on the subset.")

if args.data_name == "UTKFace":
    dataset_embed = LoadDataSet(data_name=args.data_name, data_path=args.data_path, min_label=args.min_label, max_label=args.max_label, img_size=args.image_size, max_num_img_per_label=1e30, num_img_per_label_after_replica=200, **embed_subset_kwargs)
elif args.data_name == "DRGrading":
    dataset_embed = LoadDataSet(data_name=args.data_name, data_path=args.data_path, min_label=args.min_label, max_label=args.max_label, img_size=args.image_size, max_num_img_per_label=1e30, num_img_per_label_after_replica=args.num_img_per_label_after_replica, **embed_subset_kwargs)
elif args.data_name in ["Cell200", "RC-49"]:
    dataset_embed = LoadDataSet(data_name=args.data_name, data_path=args.data_path, min_label=args.min_label, max_label=args.max_label, img_size=args.image_size, max_num_img_per_label=args.max_num_img_per_label, num_img_per_label_after_replica=0, **embed_subset_kwargs)
else:
    dataset_embed = LoadDataSet(data_name=args.data_name, data_path=args.data_path, min_label=args.min_label, max_label=args.max_label, img_size=args.image_size, max_num_img_per_label=1e30, num_img_per_label_after_replica=0, **embed_subset_kwargs)

label_embedding = LabelEmbed(
                    dataset = dataset_embed, 
                    path_y2h = path_to_output+'/model_y2h', 
                    path_y2cov = path_to_output+'/model_y2cov', 
                    y2h_type = args.y2h_embed_type, 
                    y2cov_type = args.y2cov_embed_type, 
                    y2cov_y2emb_type = args.net_embed_y2cov_y2emb,
                    h_dim = args.dim_embed, 
                    img_size = args.image_size,
                    nc = args.num_channels, 
                    batch_size = 128, 
                    epochs_cnn_embed = args.epoch_cnn_embed,
                    epochs_net_y2h = args.epoch_net_y2h,
                    resumeepoch_cnn_embed = args.resumeepoch_cnn_embed,
                    batch_size_embed = args.batch_size_embed,
                    epochs_cnn_embed_y2cov = args.epoch_cnn_embed_y2cov,
                    epochs_net_y2cov = args.epoch_net_y2cov,
                    resumeepoch_cnn_embed_y2cov = args.resumeepoch_cnn_embed_y2cov,
                    batch_size_embed_y2cov = args.batch_size_embed_y2cov,
                    device = "cuda" if torch.cuda.is_available() else "cpu",
                    )
fn_y2h = label_embedding.fn_y2h
if args.use_y2cov:
    fn_y2cov = label_embedding.fn_y2cov
else:
    fn_y2cov = None

# Scope "all": record the embedding nets' subset alongside the diffusion one.
if args.train_subset_scope == "all" and getattr(dataset_embed, "train_subset_info", None) is not None:
    subset_path = os.path.join(save_results_folder, "train_subset.json")
    with open(subset_path) as f:
        subset_info = json.load(f)
    subset_info["embedding"] = dataset_embed.train_subset_info
    with open(subset_path, "w") as f:
        json.dump(subset_info, f, indent=2)

#######################################################################################
'''                             Diffusion  training                                 '''
#######################################################################################


#---------------------------
# unet init.

if model_config["name"]=="UNet_CCDM":
    unet_model = UNet_CCDM(**model_config["model"])
elif model_config["name"]=="UNet_EDM":
    unet_model = UNet_EDM(**model_config["model"])
elif model_config["name"]=="DiT":
    unet_model = DiT_models[model_config["setup_name"]](**model_config["model"])
print('Model size:', get_parameter_number(unet_model))


#---------------------------
# auxiliary regression init.
if args.use_aux_reg_loss:
    aux_reg_net = resnet18_aux_regre(nc=args.num_channels)
    path_to_ckpt = os.path.join(path_to_output, "aux_reg_model")
    if args.data_name in ["RC-49_imb"]:
        path_to_ckpt += "/{}".format(args.imb_type)
    path_to_ckpt += "/ckpt_resnet18_epoch_200.pth"
    checkpoint = torch.load(path_to_ckpt, weights_only=True)
    aux_reg_net.load_state_dict(checkpoint['net_state_dict'])
    aux_reg_net.eval()   
else:
    aux_reg_net = None

aux_loss_params = {
    "use_aux_reg_loss":args.use_aux_reg_loss,
    "aux_reg_loss_type": args.aux_reg_loss_type,
    "aux_reg_loss_weight": args.aux_reg_loss_weight,
    "aux_reg_loss_epsilon": args.aux_reg_loss_epsilon,
    "aux_reg_net": aux_reg_net,
}


#---------------------------
# diffusion init.
diffusion_model = ElucidatedDiffusion(
                    net = unet_model,
                    fn_y2sigma_data = fn_y2sigma_data,        # function for coverting y to data's std
                    aux_loss_params = aux_loss_params,
                    loss_weight_legacy = args.loss_weight_legacy,
                    image_size = args.image_size,
                    channels = args.num_channels,
                    num_sample_steps = args.num_sample_steps, # number of sampling steps
                    sigma_data_default = args.edm_sigma_data_default, 
                    sigma_min = args.edm_sigma_min,     # min noise level
                    sigma_max = args.edm_sigma_max,        # max noise level
                    rho = args.edm_rho,               # controls the sampling schedule
                    P_mean = args.edm_P_mean,         # mean of log-normal distribution from which noise is drawn for training
                    P_std = args.edm_P_std,           # standard deviation of log-normal distribution from which noise is drawn for training
                    S_churn = args.edm_S_churn,          # parameters for stochastic sampling - depends on dataset
                    S_tmin = args.edm_S_tmin,
                    S_tmax = args.edm_S_tmax,
                    S_noise = args.edm_S_noise, 
                    cond_drop_prob = model_config["model"]["cond_drop_prob"],  
                    use_y2cov = args.use_y2cov, 
                    fn_y2cov = fn_y2cov, 
                    y2cov_hy_weight_train = args.y2cov_hy_weight_train,
                    y2cov_hy_weight_test = args.y2cov_hy_weight_test,
                )


#---------------------------
# trainer init.

## for visualization
if args.image_size>128:
    n_row=6
else:
    n_row=10
n_col = n_row
start_label = np.quantile(stats_labels_norm, 0.05)
end_label = np.quantile(stats_labels_norm, 0.95)
selected_labels = np.linspace(start_label, end_label, num=n_row)
y_visual = np.zeros(n_row*n_col)
for i in range(n_row):
    curr_label = selected_labels[i]
    for j in range(n_col):
        y_visual[i*n_col+j] = curr_label
y_visual = torch.from_numpy(y_visual).type(torch.float).view(-1).to("cuda" if torch.cuda.is_available() else "cpu")
print(y_visual)



## for training

vicinal_params = {
        "kernel_sigma": args.kernel_sigma,
        "kappa": args.kappa,
        "threshold_type": args.threshold_type,
        "nonzero_soft_weight_threshold": args.nonzero_soft_weight_threshold,
        "use_ada_vic":args.use_ada_vic,
        "ada_vic_type":args.ada_vic_type,
        "min_n_per_vic": args.min_n_per_vic,
        "ada_eps":1e-5,
        "use_symm_vic": args.use_symm_vic,
    }

trainer = Trainer(
        diffusion_model=diffusion_model,
        fn_y2h=fn_y2h,
        data_name=args.data_name,
        train_images=train_images,
        train_labels=train_labels_norm,
        vicinal_params=vicinal_params,
        train_batch_size = args.train_batch_size,
        gradient_accumulate_every = args.gradient_accumulate_every,
        train_lr = args.train_lr,
        train_num_steps = args.train_num_steps,
        stop_at_step = args.stop_at_step,
        ema_update_after_step = args.ema_update_after_step,
        ema_update_every = args.ema_update_every,
        ema_decay = args.ema_decay,
        adam_betas = (args.opt_adam_beta1, args.opt_adam_beta2),
        lr_schedule = args.lr_schedule,
        lr_warmup_steps = args.lr_warmup_steps,
        lr_min_lr_frac = args.lr_min_lr_frac,
        loss_ema_decay = args.loss_ema_decay,
        save_every = args.save_every,
        sample_every = args.sample_every,
        y_visual = y_visual,
        cond_scale_visual = args.sample_cond_scale,
        cond_rescaled_phi_visual = args.sample_cond_rescaled_phi,
        visual_samp_batch_size = args.samp_batch_size,
        results_folder = save_results_folder,
        amp = args.train_amp,
        mixed_precision_type = args.train_mixed_precision,
        dr_aug = args.dr_aug,
        max_grad_norm = 1.,
    )
    
if args.resume_step>0:
    trainer.load(args.resume_step)
trainer.train()




#######################################################################################
'''                         Sampling and evaluation                                 '''
#######################################################################################

if not args.skip_final_sampling:
    print("\n Start sampling fake images from the model >>>")

    ## initialize evaluator
    evaluator = Evaluator(dataset=dataset, trainer=trainer, args=args, device=trainer.device, save_results_folder=save_results_folder) 

    ## initialize evaluation models, prepare for evaluation
    if args.do_eval:
        if args.data_name in ["RC-49","RC-49_imb"]:
            eval_data_name = "RC49"
        else:
            eval_data_name = args.data_name
        conduct_import_codes = "from evaluation.eval_models.{}.metrics_{}x{} import ResNet34_class_eval, ResNet34_regre_eval, encoder".format(eval_data_name, args.image_size, args.image_size)
        print("\r"+conduct_import_codes)
        exec(conduct_import_codes)
        # for FID
        PreNetFID = encoder(dim_bottleneck=512)
        PreNetFID = nn.DataParallel(PreNetFID)
        # for Diversity
        if args.data_name in ["UTKFace", "RC-49", "RC-49_imb", "SteeringAngle"]:
            PreNetDiversity = ResNet34_class_eval(num_classes=num_classes, ngpu = torch.cuda.device_count())
        else:
            PreNetDiversity = None
        # for LS
        PreNetLS = ResNet34_regre_eval(ngpu = torch.cuda.device_count())

    # ## dump fake data in h5 files
    # if args.dump_fake_for_h5:
    #     path_to_h5files = os.path.join(path_to_fake_data, 'h5')
    #     os.makedirs(path_to_h5files, exist_ok=True)
    #     evaluator.dump_h5_files(output_path=path_to_h5files)

    ## dump for niqe computation
    if args.dump_fake_for_niqe:
        if args.niqe_dump_path=="None":
            dump_fake_images_folder = os.path.join(path_to_fake_data, 'png')
        else:
            dump_fake_images_folder = args.niqe_dump_path + '/fake_images'
        os.makedirs(dump_fake_images_folder, exist_ok=True)
        evaluator.dump_png_images(output_path=dump_fake_images_folder)

    ## start computing evaluation metrics
    if args.do_eval:
        now = datetime.now()
        time_str = now.strftime("%Y-%m-%d_%H-%M-%S")
        eval_results_path = os.path.join(save_setting_folder, "eval_{}".format(time_str))
        os.makedirs(eval_results_path, exist_ok=True)
        evaluator.compute_metrics(eval_results_path, PreNetFID, PreNetDiversity, PreNetLS)



print("\n===================================================================================================")