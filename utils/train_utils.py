# -*- coding: utf-8 -*-
# Author: Runsheng Xu <rxx3386@ucla.edu>, Hao Xiang <haxiang@g.ucla.edu>,
# License: TDG-Attribution-NonCommercial-NoDistrib


import glob
import importlib
import yaml
import sys
import os
import re
from datetime import datetime
from torch.optim.lr_scheduler import OneCycleLR

import torch
import torch.optim as optim
import timm
import numpy as np

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


def logging(epoch, batch_id, batch_len, total_loss, pbar=None):
    """
    Print out  the loss function for current iteration.

    Parameters
    ----------
    epoch : int
        Current epoch for training.
    batch_id : int
        The current batch.
    batch_len : int
        Total batch length in one iteration of training,
    writer : SummaryWriter
        Used to visualize on tensorboard
    """
    # total_loss = self.loss_dict['total_loss']

    if pbar is None:
        print(
            "[epoch %d][%d/%d], || Loss: %.4f || precision: %.2f, || recall:%.2f"
            % (epoch, batch_id + 1, batch_len, total_loss)
        )
    else:
        pbar.set_description(
            "[epoch %d][%d/%d], || Loss: %.4f"
            % (epoch, batch_id + 1, batch_len, (total_loss.item()))
        )


def evaluate_id(source, target):
    """
    batch = source.shape[0]
    # u_: ratio of True Positive
    u_=0
    for i in range(batch):
        s_,t_=source[i],target[i]
        index=t_!=0
        s=s_[index]
        t=t_[index]
        count = 0
        c = torch.unique(t)
        unique_=torch.tensor([])
        for k in c:
            d = torch.where(t == k)[0]
            f = s[d]
            # print('f is ',f)
            g=torch.unique(f,return_counts=True)
            e = max(torch.unique(f,return_counts=True)[1])
            unique = g[0][g[1]==e]
            count += e
            unique_ = torch.cat((unique_,unique))
        IoU = count/torch.sum(index)
        u = torch.unique(unique_).shape[0]
        u = u/c.shape[0]
        u_+=u
        # print('u is ', u)
    return u_/batch
    """
    return 0


def plot_feature_map(output_dict):
    fea_map = output_dict["rm"][0]
    fea_map = np.asarray(fea_map.detach().cpu())
    fea_map_2d = np.sum(fea_map, axis=0)
    plt.imshow(fea_map_2d)
    plt.show(block=True)
    pass


def load_saved_model(saved_path, model, epoch=None):
    """
    Load saved model if exiseted

    Parameters
    __________
    saved_path : str
       model saved path
    model : opencood object
        The model instance.

    Returns
    -------
    model : opencood object
        The model instance loaded pretrained params.
    """
    assert os.path.exists(saved_path), "{} not found".format(saved_path)

    def findLastCheckpoint(save_dir):
        if os.path.exists(os.path.join(saved_path, "latest.pth")):
            return 10000
        file_list = glob.glob(os.path.join(save_dir, "*epoch*.pth"))
        if file_list:
            epochs_exist = []
            for file_ in file_list:
                result = re.findall(".*epoch(.*).pth.*", file_)
                epochs_exist.append(int(result[0]))
            initial_epoch_ = max(epochs_exist)
        else:
            initial_epoch_ = 0
        return initial_epoch_

    if epoch != None:
        initial_epoch = int(epoch)
    else:
        initial_epoch = findLastCheckpoint(saved_path)
    if initial_epoch > 0:
        model_file = (
            os.path.join(saved_path, "net_epoch%d.pth" % initial_epoch)
            if initial_epoch != 10000
            else os.path.join(saved_path, "latest.pth")
        )
        print("resuming by loading epoch %d" % initial_epoch)
        checkpoint = torch.load(model_file, map_location="cpu")
        
        # 171177117117771171177117117777117117711711777117117711711777771711771171177711711771171177771171177117117771171177117117777717117711711777117117711711777711711771171177711711771171177777171177117117771171177117117777117117711711777117117711711777771711771171177711711771171177771171177117117771171177117117777717117711711777117117711711777711711771171177711711771171177777171177117117771171177117117777017117711711777117117711711777741711771171177711711771171177771171177117117771171177117117777717117711711777117117711711777711711771171177711711771171177777171177117117771171177117117777017117711711777117117711711777741711771171177711711771171177771171177117117771171177117117777717117711711777117117711711777711711771171177711711771171177777checkpoint
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
        
        model.load_state_dict(state_dict, strict=False)

        del checkpoint

    return initial_epoch, model


def setup_train(hypes):
    """
    Create folder for saved model based on current timestep and model name

    Parameters
    ----------
    hypes: dict
        Config yaml dictionary for training:
    """
    model_name = hypes["name"]
    current_time = datetime.now()

    folder_name = current_time.strftime("_%Y_%m_%d_%H_%M_%S")
    folder_name = model_name + folder_name

    current_path = os.path.dirname(__file__)
    current_path = os.path.join(current_path, "../logs")

    full_path = os.path.join(current_path, folder_name)

    if not os.path.exists(full_path):
        if not os.path.exists(full_path):
            try:
                os.makedirs(full_path)
            except FileExistsError:
                pass
        # save the yaml file
        save_name = os.path.join(full_path, "config.yaml")
        with open(save_name, "w") as outfile:
            yaml.dump(hypes, outfile)

    return full_path


def create_model(hypes, log_dir=None):
    """
    Import the module "models/[model_name].py

    Parameters
    __________
    hypes : dict
        Dictionary containing parameters.

    Returns
    -------
    model : opencood,object
        Model object.
    """
    backbone_name = hypes["model"]["core_method"]  # pointpillars

    model_filename = "models." + backbone_name
    model_lib = importlib.import_module(model_filename)
    model = None
    target_model_name = backbone_name.replace("_", "")

    for name, cls in model_lib.__dict__.items():
        if name.lower() == target_model_name.lower():
            model = cls

    if model is None:
        print(
            "backbone not found in models folder. Please make sure you "
            "have a python file named %s and has a class "
            "called %s ignoring upper/lower case" % (model_filename, target_model_name)
        )
        exit(0)
    # instance = model(backbone_config)
    try:
        instance = model(hypes, log_dir=log_dir)
    except TypeError:
        instance = model(hypes)

    return instance


def create_loss(hypes):
    """
    Create the loss function based on the given loss name.

    Parameters
    ----------
    hypes : dict
        Configuration params for training.
    Returns
    -------
    criterion : The loss function.
    """
    loss_func_name = hypes["loss"]["core_method"]
    loss_func_config = hypes

    loss_filename = "loss." + loss_func_name
    loss_lib = importlib.import_module(loss_filename)
    loss_func = None
    target_loss_name = loss_func_name.replace("_", "")

    for name, lfunc in loss_lib.__dict__.items():
        if name.lower() == target_loss_name.lower():
            loss_func = lfunc

    if loss_func is None:
        print(
            "loss function not found in loss folder. Please make sure you "
            "have a python file named %s and has a class "
            "called %s ignoring upper/lower case" % (loss_filename, target_loss_name)
        )
        exit(0)

    criterion = loss_func(loss_func_config)
    return criterion


def setup_optimizer(hypes, model):
    """
    Create optimizer corresponding to the yaml file

    Parameters
    ----------
    hypes : dict
        The training configurations.
    model : opencood model
        The pytorch model
    """
    method_dict = hypes["optimizer"]
    optimizer_method = getattr(optim, method_dict["core_method"], None)
    print("optimizer method is: %s" % optimizer_method)

    if not optimizer_method:
        raise ValueError("{} is not supported".format(method_dict["name"]))
    
    base_lr = method_dict["lr"]
    
    if "args" in method_dict:
        optimizer = optimizer_method(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=base_lr,
            **method_dict["args"]
        )
    else:
        optimizer = optimizer_method(
            filter(lambda p: p.requires_grad, model.parameters()), lr=base_lr
        )
    
    # Ensure param_groups have initial_lr for OneCycleLR compatibility
    for param_group in optimizer.param_groups:
        param_group['initial_lr'] = base_lr
    
    return optimizer


def setup_lr_schedular(hypes, optimizer, steps_per_epoch=100, epoch=0):
    """
    Set up the learning rate schedular.

    Parameters
    ----------
    hypes : dict
        The training configurations.

    optimizer : torch.optimizer
    """
    lr_schedule_config = hypes["lr_scheduler"]
    if epoch == -1:
        last_epoch = -1
    else:
        last_epoch = steps_per_epoch * (epoch - 1)

    if lr_schedule_config["core_method"] == "step":
        from torch.optim.lr_scheduler import StepLR

        step_size = lr_schedule_config["step_size"]
        gamma = lr_schedule_config["gamma"]
        scheduler = StepLR(optimizer, step_size=step_size, gamma=gamma)

    elif lr_schedule_config["core_method"] == "multistep":
        from torch.optim.lr_scheduler import MultiStepLR

        milestones = lr_schedule_config["step_size"]
        gamma = lr_schedule_config["gamma"]
        scheduler = MultiStepLR(optimizer, milestones=milestones, gamma=gamma)

    elif lr_schedule_config["core_method"] == "exponential":
        print("ExponentialLR is chosen for lr scheduler")
        from torch.optim.lr_scheduler import ExponentialLR

        gamma = lr_schedule_config["gamma"]
        scheduler = ExponentialLR(optimizer, gamma)

    elif lr_schedule_config["core_method"] == "torch.optim.lr_scheduler.OneCycleLR":
        # Ensure param_groups have required params for OneCycleLR compatibility (especially when resuming)
        max_lr = hypes["lr_scheduler"]["max_lr"]
        base_momentum = hypes["lr_scheduler"].get("base_momentum", 0.85)
        max_momentum = hypes["lr_scheduler"].get("max_momentum", 0.95)
        div_factor = hypes["lr_scheduler"].get("div_factor", 25.0)
        min_lr = max_lr / div_factor  # Calculate min_lr from div_factor
        
        # For OneCycleLR, last_epoch should be the total number of steps already completed
        # When resuming from epoch N, we've completed N epochs worth of steps
        # Each epoch has steps_per_epoch steps, so total completed steps = epoch * steps_per_epoch
        if epoch > 0:
            # Resuming training: set last_epoch to total steps completed
            last_epoch = steps_per_epoch * epoch
        else:
            # Starting from scratch
            last_epoch = -1
        
        for param_group in optimizer.param_groups:
            if 'initial_lr' not in param_group:
                param_group['initial_lr'] = param_group['lr']
            if 'max_lr' not in param_group:
                param_group['max_lr'] = max_lr
            if 'min_lr' not in param_group:
                param_group['min_lr'] = min_lr
            if 'base_momentum' not in param_group:
                param_group['base_momentum'] = base_momentum
            if 'max_momentum' not in param_group:
                param_group['max_momentum'] = max_momentum
        scheduler = OneCycleLR(
            optimizer,
            max_lr=max_lr,
            epochs=hypes["train_params"]["epoches"],
            steps_per_epoch=steps_per_epoch,
            div_factor=div_factor,
            pct_start=hypes["lr_scheduler"]["pct_start"],
            base_momentum=base_momentum,
            max_momentum=max_momentum,
            last_epoch=last_epoch,
        )

    elif lr_schedule_config["core_method"] == "cosineannealwarm":
        print("cosine annealing is chosen for lr scheduler")
        from timm.scheduler.cosine_lr import CosineLRScheduler

        num_steps = lr_schedule_config["epoches"] * steps_per_epoch
        warmup_lr = float(lr_schedule_config["warmup_lr"])
        warmup_steps = lr_schedule_config["warmup_epoches"] * steps_per_epoch
        lr_min = float(lr_schedule_config["lr_min"])

        scheduler = CosineLRScheduler(
            optimizer,
            t_initial=num_steps,
            lr_min=lr_min,
            warmup_lr_init=warmup_lr,
            warmup_t=warmup_steps,
            cycle_limit=1,
            t_in_epochs=False,
        )
    elif lr_schedule_config["core_method"] == "torch.optim.lr_scheduler.CosineAnnealingLR":
        print("CosineAnnealingLR is chosen for lr scheduler")
        from torch.optim.lr_scheduler import CosineAnnealingLR

        T_max = lr_schedule_config.get("T_max", hypes["train_params"]["epoches"])
        eta_min = lr_schedule_config.get("eta_min", 0)

        # ???? param_group ???? initial_lr??CosineAnnealingLR ????h
        for param_group in optimizer.param_groups:
            if 'initial_lr' not in param_group:
                param_group['initial_lr'] = param_group['lr']

        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=T_max * steps_per_epoch,
            eta_min=eta_min,
            last_epoch=last_epoch,
        )
    else:
        sys.exit("not supported lr schedular")

    return scheduler


def to_device(inputs, device):
    if isinstance(inputs, list):
        return [to_device(x, device) for x in inputs]
    elif isinstance(inputs, dict):
        return {k: to_device(v, device) for k, v in inputs.items()}
    else:
        if (
            isinstance(inputs, int)
            or isinstance(inputs, float)
            or isinstance(inputs, str)
            or inputs is None
        ):
            return inputs
        return inputs.to(device)
