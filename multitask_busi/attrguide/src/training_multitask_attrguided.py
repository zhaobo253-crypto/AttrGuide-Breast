import argparse
import copy
import logging
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from pprint import pformat

import pandas as pd
import torch
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score as f1
from torchvision.transforms import RandomRotation, RandomHorizontalFlip, RandomVerticalFlip

from src.dataset.BUSI_dataloader import load_datasets
from src.utils.criterions import apply_criterion_binary_segmentation
from src.utils.ema import ModelEMA
from src.utils.experiment_init import device_setup
from src.utils.experiment_init import load_multitask_attrguided_experiment_artefacts
from src.utils.metrics import binary_classification_metrics
from src.utils.metrics import calculate_metrics
from src.utils.metrics import dice_score_from_tensor
from src.utils.metrics import multiclass_classification_metrics
from src.utils.miscellany import init_log
from src.utils.miscellany import load_config_file
from src.utils.miscellany import save_classification_results
from src.utils.miscellany import save_segmentation_results
from src.utils.miscellany import seed_everything
from src.utils.miscellany import write_metrics_file
from src.utils.models import load_pretrained_model
from src.utils.visualization import plot_evolution
from src.utils.attribute_processor import AttributeProcessor
from src.utils.attribute_guided_losses import compute_classification_accuracy


def process_classification_predicted_attrguided(num_classes, cls_outputs, gt_label, gt_list, pred_cls_list, pred_attr_list, pred_fus_list):
    """
    Process classification predictions for attribute-guided model
    Returns three sets of predictions: cls, attr_cls, fus
    """
    cls_logits = cls_outputs['cls_logits']
    attr_cls_logits = cls_outputs['attr_cls_logits']
    fus_logits = cls_outputs['fus_logits']

    # Handle deep supervision (if logits are lists)
    if isinstance(cls_logits, list):
        cls_logits = torch.mean(torch.stack(cls_logits, dim=0), dim=0)
    if isinstance(attr_cls_logits, list):
        attr_cls_logits = torch.mean(torch.stack(attr_cls_logits, dim=0), dim=0)
    if isinstance(fus_logits, list):
        fus_logits = torch.mean(torch.stack(fus_logits, dim=0), dim=0)

    if num_classes > 2:
        # Applying softmax to get probabilities
        cls_probs = torch.nn.functional.softmax(cls_logits, dim=1)
        attr_cls_probs = torch.nn.functional.softmax(attr_cls_logits, dim=1)
        fus_probs = torch.nn.functional.softmax(fus_logits, dim=1)

        # Process ground truth labels
        if isinstance(gt_label, list):
            # If gt_label is a list of one-hot tensors
            gt_label_processed = [torch.argmax(k, keepdim=True).to(torch.float) for k in gt_label]
        elif len(gt_label.shape) == 2 and gt_label.shape[1] == num_classes:
            # If gt_label is a batch of one-hot tensors
            gt_label_processed = [torch.argmax(gt_label[i], keepdim=True).to(torch.float) for i in range(gt_label.shape[0])]
        else:
            # If gt_label is already class indices
            gt_label_processed = [gt_label[i].to(torch.float) for i in range(gt_label.shape[0])]

        pred_cls = [torch.argmax(pl, keepdim=True).to(torch.float) for pl in cls_probs]
        pred_attr = [torch.argmax(pl, keepdim=True).to(torch.float) for pl in attr_cls_probs]
        pred_fus = [torch.argmax(pl, keepdim=True).to(torch.float) for pl in fus_probs]

        # storing the probabilities and ground truth labels in lists
        for la, p_cls, p_attr, p_fus in zip(gt_label_processed, pred_cls, pred_attr, pred_fus):
            gt_list.append(la.detach().item())
            pred_cls_list.append(p_cls.detach().item())
            pred_attr_list.append(p_attr.detach().item())
            pred_fus_list.append(p_fus.detach().item())
    else:
        # Binary classification
        if cls_logits.shape[0] > 1:
            for i in range(cls_logits.shape[0]):
                pred_cls_list.append((torch.sigmoid(cls_logits[i, :]) > .5).double().detach().item())
                pred_attr_list.append((torch.sigmoid(attr_cls_logits[i, :]) > .5).double().detach().item())
                pred_fus_list.append((torch.sigmoid(fus_logits[i, :]) > .5).double().detach().item())
                if isinstance(gt_label, list):
                    gt_list.append(gt_label[i].detach().item())
                else:
                    gt_list.append(gt_label[i, :].detach().item())
        else:
            pred_cls_list.append((torch.sigmoid(cls_logits) > .5).double().detach().item())
            pred_attr_list.append((torch.sigmoid(attr_cls_logits) > .5).double().detach().item())
            pred_fus_list.append((torch.sigmoid(fus_logits) > .5).double().detach().item())
            if isinstance(gt_label, list):
                gt_list.append(gt_label[0].detach().item())
            else:
                gt_list.append(gt_label.detach().item())

    return gt_list, pred_cls_list, pred_attr_list, pred_fus_list


def process_segmentation_predicted(outputs, masks):
    # measuring DICE error
    if isinstance(outputs, list):
        outputs = outputs[-1]
    outputs = torch.sigmoid(outputs) > .5  # converting continuous values into probability [0, 1]

    return dice_score_from_tensor(masks, outputs)


def train_one_epoch(num_classes, attr_embeddings, class_attr_map, ema=None):
    if ema is None:
        raise RuntimeError("EMA is required but ema is None. Attribute-guided training must use EMA.")
    training_loss, training_dice = 0., 0.
    gt_label, pred_cls_label, pred_attr_label, pred_fus_label = [], [], [], []

    # Iterating over training loader
    for k, data in enumerate(training_loader):

        # Loading the input data
        inputs, masks, label = data['image'].to(dev), data['mask'].to(dev), data['label'].to(dev)
        label_long = label.flatten().long()  # For cross-entropy loss

        if num_classes > 2:
            label_onehot = torch.nn.functional.one_hot(label_long, num_classes=num_classes).to(torch.float)
        else:
            label_onehot = label

        # Zero the gradients for every batch
        optimizer.zero_grad(set_to_none=True)

        # Make predictions for this batch (with attribute embeddings - REQUIRED)
        if attr_embeddings is None:
            raise ValueError("attr_embeddings is REQUIRED for attribute-guided model. Cannot be None in training.")
        cls_outputs, seg_outputs = model(inputs, attrs_matrix=attr_embeddings)

        # Compute segmentation loss
        seg_loss = apply_criterion_binary_segmentation(seg_criterion, masks, seg_outputs, config_loss['inversely_weighted'])

        # Compute classification loss (attribute-guided)
        # Get attribute labels from class_attr_map
        attr_labels = class_attr_map[label_long]  # (batch_size, num_attrs)

        cls_loss_dict = cls_criterion(
            outputs=cls_outputs,
            labels=label_long,
            attr_labels=attr_labels,
            class_attr_map=class_attr_map
        )
        cls_loss = cls_loss_dict['loss']

        # Total loss: combine segmentation and classification
        total_loss = alpha * seg_loss + (1 - alpha) * cls_loss
        training_loss += total_loss.item()

        # Performing backward step
        total_loss.backward()
        optimizer.step()
        ema.update(model)

        # Processing predictions to calculate training metrics
        training_dice += process_segmentation_predicted(seg_outputs, masks)
        gt_label, pred_cls_label, pred_attr_label, pred_fus_label = process_classification_predicted_attrguided(
            num_classes, cls_outputs, label_onehot, gt_label, pred_cls_label, pred_attr_label, pred_fus_label
        )

    avg_training_loss = training_loss / training_loader.__len__()
    avg_training_dice = training_dice / training_loader.__len__()
    training_acc_cls = accuracy_score(gt_label, pred_cls_label)
    training_acc_attr = accuracy_score(gt_label, pred_attr_label)
    training_acc_fus = accuracy_score(gt_label, pred_fus_label)
    training_f1 = f1(y_true=gt_label, y_pred=pred_fus_label, labels=[0, 1, 2], average='weighted')

    del training_dice, gt_label, pred_cls_label, pred_attr_label, pred_fus_label
    return avg_training_loss, avg_training_dice, training_acc_cls, training_acc_attr, training_acc_fus, training_f1


@torch.inference_mode()
def validate_one_epoch(num_classes, attr_embeddings, class_attr_map):
    val_loss, seg_val_loss, cls_val_loss, val_dice = 0.0, 0.0, 0.0, 0.0
    val_gt_label, val_pred_cls_label, val_pred_attr_label, val_pred_fus_label = [], [], [], []

    # Iterating over validation loader
    for k, val_data in enumerate(validation_loader):

        # Loading the input data
        val_inputs, val_masks, val_label = val_data['image'].to(dev), val_data['mask'].to(dev), val_data['label'].to(dev)
        val_label_long = val_label.flatten().long()

        if num_classes > 2:
            val_label_onehot = torch.nn.functional.one_hot(val_label_long, num_classes=num_classes).to(torch.float)
        else:
            val_label_onehot = val_label

        # Make predictions for this batch (with attribute embeddings - REQUIRED)
        if attr_embeddings is None:
            raise ValueError("attr_embeddings is REQUIRED for attribute-guided model. Cannot be None in validation.")
        val_cls_outputs, val_seg_outputs = model(val_inputs, attrs_matrix=attr_embeddings)

        # Compute segmentation loss
        seg_loss = apply_criterion_binary_segmentation(seg_criterion, val_masks, val_seg_outputs, config_loss['inversely_weighted'])

        # Compute classification loss
        val_attr_labels = class_attr_map[val_label_long]
        cls_loss_dict = cls_criterion(
            outputs=val_cls_outputs,
            labels=val_label_long,
            attr_labels=val_attr_labels,
            class_attr_map=class_attr_map
        )
        cls_loss = cls_loss_dict['loss']

        # Total loss
        total_loss = alpha * seg_loss + (1 - alpha) * cls_loss
        seg_val_loss += seg_loss.item()
        cls_val_loss += cls_loss.item()
        val_loss += total_loss.item()

        # Processing predictions to calculate validation metrics
        val_dice += process_segmentation_predicted(val_seg_outputs, val_masks)
        val_gt_label, val_pred_cls_label, val_pred_attr_label, val_pred_fus_label = process_classification_predicted_attrguided(
            num_classes, val_cls_outputs, val_label_onehot, val_gt_label, val_pred_cls_label, val_pred_attr_label, val_pred_fus_label
        )

    # Total segmentation loss and DICE metric for the epoch
    avg_val_loss = val_loss / validation_loader.__len__()
    avg_cls_val_loss = cls_val_loss / validation_loader.__len__()
    avg_seg_val_loss = seg_val_loss / validation_loader.__len__()
    avg_val_dice = val_dice / validation_loader.__len__()
    val_acc_cls = accuracy_score(val_gt_label, val_pred_cls_label)
    val_acc_attr = accuracy_score(val_gt_label, val_pred_attr_label)
    val_acc_fus = accuracy_score(val_gt_label, val_pred_fus_label)
    val_f1 = f1(y_true=val_gt_label, y_pred=val_pred_fus_label, labels=[0, 1, 2], average='weighted')

    del val_dice, val_pred_cls_label, val_pred_attr_label, val_pred_fus_label, val_gt_label
    return avg_val_loss, avg_val_dice, val_acc_cls, val_acc_attr, val_acc_fus, val_f1, avg_seg_val_loss, avg_cls_val_loss


def parse_args():
    parser = argparse.ArgumentParser(description="Train Attribute-Guided Multi-task Breast Cancer Model")
    parser.add_argument("--attr_csv", type=str, default="attributes_3cls_breast.csv",
                        help="Path to attribute CSV file")
    parser.add_argument("--precomputed_attr_emb", type=str, default="attribute_embeddings_3cls_breast.pt",
                        help="Path to precomputed attribute embeddings (.pt file)")
    parser.add_argument("--lambda_fus", type=float, default=0.5, help="Weight for fusion result loss")
    parser.add_argument("--lambda_reg", type=float, default=0.3, help="Weight for regularization loss")
    parser.add_argument("--lambda_attr_pred", type=float, default=0.2, help="Weight for attribute prediction loss")
    parser.add_argument("--fusion_weight", type=float, default=0.45, help="Fusion weight for combining classification branches")
    parser.add_argument("--attr_temperature", type=float, default=0.92, help="Temperature parameter for attribute similarity")
    return parser.parse_args()


# initializing times
init_time = time.perf_counter()
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

# Parse command line arguments
args = parse_args()

# loading config file
config_model, config_opt, config_loss, config_training, config_data = load_config_file(path='./src/config.yaml')
if config_training['CV'] < 2:
    sys.exit("This code is prepared for receiving a CV greater than 1")

# Override architecture to use attribute-guided model
config_model['architecture'] = 'MTnnUNet_AttributeGuided'

# initializing seed and gpu if possible
seed_everything(config_training['seed'], cuda_benchmark=config_training['cuda_benchmark'])
dev = device_setup()

# Load attribute processor and embeddings
logging.info("=============== Loading Attribute Information ===============")
attr_processor = AttributeProcessor(args.attr_csv, use_clip=False)
attr_info = attr_processor.get_attribute_info()
num_attrs = attr_info["num_attrs"]

# Load precomputed attribute embeddings
logging.info(f"Loading attribute embeddings from: {args.precomputed_attr_emb}")
attr_embeddings = attr_processor.encode_attributes_with_clip(precomputed_path=args.precomputed_attr_emb)
attr_embeddings = attr_embeddings.to(device=dev, dtype=torch.float32)
logging.info(f"Attribute embeddings shape: {attr_embeddings.shape}")

# Build class-attribute mapping
class_keys = config_data['classes']
logging.info(f"Dataset classes: {class_keys}")
logging.info(f"Available keys in attribute CSV: {list(attr_processor.attr_dict.keys())}")

# Verify all classes exist in attribute CSV
missing_classes = [cls for cls in class_keys if cls not in attr_processor.attr_dict]
if missing_classes:
    error_msg = f"\n[ERROR] The following classes are not found in attribute CSV:\n"
    for cls in missing_classes:
        error_msg += f"  - {cls}\n"
    error_msg += f"\nAvailable keys in CSV: {list(attr_processor.attr_dict.keys())}\n"
    error_msg += f"Please ensure CSV file has 'name' or 'folder' column matching class names: {class_keys}\n"
    raise ValueError(error_msg)

# Build mapping: class_key -> folder_name (assuming they match, as per reference project)
class_to_folder = {cls: cls for cls in class_keys}  # Class names should match CSV 'name' or 'folder' column
class_attr_map = attr_processor.build_class_attr_map(class_to_folder).to(dev)
logging.info(f"Class-attribute mapping matrix shape: {class_attr_map.shape}")
logging.info(f"Successfully mapped {len(class_keys)} classes to attributes")

# initializing folder structures and log
alpha = config_training['alpha']
run_path = f"runs/{timestamp}_{config_model['architecture']}_{config_model['width']}" \
           f"_batch_{config_data['batch_size']}_{'_'.join(config_data['classes'])}_attrguided"
Path(f"{run_path}").mkdir(parents=True, exist_ok=True)
init_log(log_name=f"./{run_path}/execution.log")
shutil.copyfile('./src/config.yaml', f'./{run_path}/config.yaml')

# Log attribute-guided parameters (fus-only)
logging.info(f"Attribute-guided parameters (fus-only):")
logging.info(f"  lambda_fus: {args.lambda_fus}")
logging.info(f"  lambda_reg: {args.lambda_reg}")
logging.info(f"  lambda_attr_pred: {args.lambda_attr_pred}")
logging.info(f"  fusion_weight: {args.fusion_weight}")
logging.info(f"  attr_temperature: {args.attr_temperature}")

# initializing experiment's objects
n_classes = len(config_data['classes'])
n_augments = sum([v for k, v in config_data['augmentation'].items()])
transforms = torch.nn.Sequential(
    RandomHorizontalFlip(p=0.5),
    RandomVerticalFlip(p=0.5),
    RandomRotation(degrees=360)
)
train_loaders, val_loaders, test_loaders = load_datasets(config_training, config_data, transforms, mode='CV')

# Model parameters
common_dim = 512  # Common dimension for visual and attribute features

for n, (training_loader, validation_loader, test_loader) in enumerate(zip(train_loaders, val_loaders, test_loaders)):
    logging.info(f"\n\n *********************  FOLD {n}  ********************* \n\n")
    logging.info(f"\n\n ###############  TRAINING PHASE  ###############  \n\n")

    # creating specific paths and experiment's objects for each fold
    fold_time = time.perf_counter()
    Path(f"{run_path}/fold_{n}/segs/").mkdir(parents=True, exist_ok=True)
    Path(f"{run_path}/fold_{n}/plots/").mkdir(parents=True, exist_ok=True)
    Path(f"{run_path}/fold_{n}/features_map/").mkdir(parents=True, exist_ok=True)

    # artefacts initialization
    model, optimizer, seg_criterion, cls_criterion, scheduler = load_multitask_attrguided_experiment_artefacts(
        config_data, config_model, config_opt, config_loss, n_augments, run_path,
        num_attrs=num_attrs,
        attr_emb_dim=attr_embeddings.shape[1],
        common_dim=common_dim,
        fusion_weight=args.fusion_weight,
        temperature=args.attr_temperature,
        lambda_fus=args.lambda_fus,
        lambda_reg=args.lambda_reg,
        lambda_attr_pred=args.lambda_attr_pred,
    )
    model = model.to(dev)

    # Set class_attr_map in model (REQUIRED for attribute-guided branch)
    if class_attr_map is None:
        raise ValueError("class_attr_map is REQUIRED for attribute-guided model. Cannot be None.")
    if class_attr_map.shape[0] != n_classes:
        raise ValueError(f"class_attr_map shape mismatch: expected {n_classes} classes, got {class_attr_map.shape[0]}")
    if class_attr_map.shape[1] != num_attrs:
        raise ValueError(f"class_attr_map shape mismatch: expected {num_attrs} attributes, got {class_attr_map.shape[1]}")

    with torch.no_grad():
        # Register class_attr_map as buffer if not already registered
        if model.class_attr_map is None:
            model.register_buffer("class_attr_map", class_attr_map.clone())
        else:
            model.class_attr_map.copy_(class_attr_map)
        model.class_attr_map.requires_grad_(False)

    # Verify attrs_matrix is available
    if attr_embeddings is None:
        raise ValueError("attr_embeddings is REQUIRED for attribute-guided model. Cannot be None.")
    if attr_embeddings.shape[0] != num_attrs:
        raise ValueError(f"attr_embeddings shape mismatch: expected {num_attrs} attributes, got {attr_embeddings.shape[0]}")

    # The released training recipe uses EMA weights.
    use_ema = config_training.get('use_ema', True)
    if not use_ema:
        raise RuntimeError(
            "EMA is required for attribute-guided training. "
            "Set use_ema: True and ema_decay: 0.999 in src/config.yaml, then re-run."
        )
    ema_decay = float(config_training.get('ema_decay', 0.999))
    ema = ModelEMA(model, decay=ema_decay)
    ema_keys = set(ema.state_dict().keys())
    model_keys = set(model.state_dict().keys())
    if ema_keys != model_keys:
        raise RuntimeError(
            f"EMA init failed: key mismatch (ema {len(ema_keys)} vs model {len(model_keys)}). "
            f"Missing in EMA: {model_keys - ema_keys}; extra in EMA: {ema_keys - model_keys}"
        )
    logging.info(f"EMA enabled with decay={ema_decay} (shadow keys={len(ema_keys)})")

    # init metrics file
    write_metrics_file(path_file=f'{run_path}/fold_{n}/metrics.csv',
                       text_to_write=f'epoch,LR,Train_loss,Validation_loss,Train_dice,Validation_dice,'
                                   f'Train_acc_cls,Train_acc_attr,Train_acc_fus,Train_F1,'
                                   f'Validation_acc_cls,Validation_acc_attr,Validation_acc_fus,Validation_F1')

    best_validation_loss = 1_000_000.
    patience = 0
    for epoch in range(config_training['epochs']):
        current_lr = optimizer.param_groups[0]["lr"]
        start_epoch_time = time.perf_counter()

        # Make sure gradient tracking is on, and do a pass over the data
        model.train(True)
        avg_train_loss, avg_dice, train_acc_cls, train_acc_attr, train_acc_fus, train_f1_score = train_one_epoch(
            n_classes, attr_embeddings, class_attr_map, ema
        )

        # Use EMA weights for validation
        model.train(False)
        if ema is None:
            raise RuntimeError("EMA is required but ema is None. Validation must use EMA.")
        training_state = copy.deepcopy(model.state_dict())
        ema.apply_to(model)
        avg_validation_loss, avg_validation_dice, val_acc_cls, val_acc_attr, val_acc_fus, val_f1_score, segmentation_val_loss, classification_val_loss = validate_one_epoch(
            n_classes, attr_embeddings, class_attr_map
        )
        model.load_state_dict(training_state)

        # Update the learning rate at the end of each epoch
        if config_opt['scheduler'] == 'cosine':
            scheduler.step()
        else:
            scheduler.step(avg_validation_loss)

        # Track the best performance, and save the model's state (include EMA for inference)
        if avg_validation_loss < best_validation_loss:
            patience = 0  # restarting patience
            best_validation_loss = avg_validation_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler': 'scheduler',
                'val_loss': best_validation_loss,
                'ema_state_dict': ema.state_dict(),
                'class_attr_map': class_attr_map.cpu(),  # Save mapping matrix
            }, f'{run_path}/fold_{n}/model_{timestamp}_fold_{n}')
        else:
            patience += 1

        # logging results of current epoch
        end_epoch_time = time.perf_counter()
        logging.info(f'EPOCH {epoch} --> '
                     f'|| Training loss {avg_train_loss:.4f} '
                     f'|| Validation loss {avg_validation_loss:.4f} '
                     f'|| Segmentation val loss {segmentation_val_loss:.4f} '
                     f'|| Classification val loss {classification_val_loss:.4f} '
                     f'|| Training DICE {avg_dice:.4f} '
                     f'|| Validation DICE  {avg_validation_dice:.4f} '
                     f'|| Training ACC (cls/attr/fus) {train_acc_cls:.4f}/{train_acc_attr:.4f}/{train_acc_fus:.4f} '
                     f'|| Training F1 {train_f1_score:.4f} '
                     f'|| Validation ACC (cls/attr/fus) {val_acc_cls:.4f}/{val_acc_attr:.4f}/{val_acc_fus:.4f} '
                     f'|| Validation F1 {val_f1_score:.4f} '
                     f'|| Patience: {patience} '
                     f'|| Epoch time: {end_epoch_time - start_epoch_time:.4f}'
                     f'|| Best validation performance: {best_validation_loss:.4f}'
        )

        write_metrics_file(path_file=f'{run_path}/fold_{n}/metrics.csv',
                           text_to_write=f'{epoch},{current_lr:.8f},{avg_train_loss:.4f},{avg_validation_loss:.4f},'
                                         f'{avg_dice:.4f}, {avg_validation_dice:.4f},'
                                         f'{train_acc_cls:.4f},{train_acc_attr:.4f},{train_acc_fus:.4f},{train_f1_score:.4f},'
                                         f'{val_acc_cls:.4f},{val_acc_attr:.4f},{val_acc_fus:.4f},{val_f1_score:.4f}',
                           close=True)

        # early stopping
        if patience > config_training['max_patience']:
            logging.info(f"\nValidation loss did not improve over the last {patience} epochs. Stopping training")
            break

    # store metrics
    metrics = pd.read_csv(f'{run_path}/fold_{n}/metrics.csv')
    plot_evolution(metrics, columns=['Train_loss', 'Validation_loss'], path=f'{run_path}/fold_{n}/loss_evolution.png')
    plot_evolution(metrics, columns=['Train_dice', 'Validation_dice'], path=f'{run_path}/fold_{n}/segmentation_metrics_evolution.png')
    plot_evolution(metrics, columns=['Train_acc_fus', 'Validation_acc_fus'], path=f'{run_path}/fold_{n}/classification_metrics_evolution.png')

    """
    INFERENCE PHASE
    """

    # Load best checkpoint for test (EMA weights when use_ema for better DSC/F1)
    logging.info(f"\n\n ###############  VALIDATION PHASE  ###############  \n\n")
    model = load_pretrained_model(model, f'{run_path}/fold_{n}/model_{timestamp}_fold_{n}', use_ema=use_ema)

    # Set class_attr_map (REQUIRED for attribute-guided branch)
    checkpoint = torch.load(f'{run_path}/fold_{n}/model_{timestamp}_fold_{n}', map_location='cpu')
    if 'class_attr_map' in checkpoint:
        with torch.no_grad():
            if model.class_attr_map is None:
                model.register_buffer("class_attr_map", checkpoint['class_attr_map'].to(dev))
            else:
                model.class_attr_map.copy_(checkpoint['class_attr_map'].to(dev))
    else:
        logging.warning("Checkpoint does not contain class_attr_map, using the one built from CSV")
        with torch.no_grad():
            if model.class_attr_map is None:
                model.register_buffer("class_attr_map", class_attr_map)
            else:
                model.class_attr_map.copy_(class_attr_map)

    if model.class_attr_map is None or model.class_attr_map.numel() == 0:
        raise ValueError("class_attr_map is not set in model. Cannot proceed with inference.")

    # results for test dataset
    logging.info(f"\n\n ###############  TESTING PHASE  ###############  \n\n")
    model.eval()
    test_gt_label, test_pred_cls_label, test_pred_attr_label, test_pred_fus_label = [], [], [], []
    test_dice = 0.0
    results_seg_list = []
    patient_ids_cls_list = []

    with torch.no_grad():
        for test_data in test_loader:
            test_inputs, test_masks, test_label = test_data['image'].to(dev), test_data['mask'].to(dev), test_data['label'].to(dev)
            test_label_long = test_label.flatten().long()
            bs = test_inputs.shape[0]

            if n_classes > 2:
                test_label_onehot = torch.nn.functional.one_hot(test_label_long, num_classes=n_classes).to(torch.float)
            else:
                test_label_onehot = test_label

            # Make predictions for this batch (with attribute embeddings - REQUIRED)
            if attr_embeddings is None:
                raise ValueError("attr_embeddings is REQUIRED for attribute-guided model. Cannot be None in testing.")
            test_cls_outputs, test_seg_outputs = model(test_inputs, attrs_matrix=attr_embeddings)

            test_dice += process_segmentation_predicted(test_seg_outputs, test_masks)
            test_gt_label, test_pred_cls_label, test_pred_attr_label, test_pred_fus_label = process_classification_predicted_attrguided(
                n_classes, test_cls_outputs, test_label_onehot, test_gt_label, test_pred_cls_label, test_pred_attr_label, test_pred_fus_label
            )

            # Per-sample segmentation metrics and patient_id/class for CSVs
            pids = test_data['patient_id']
            if torch.is_tensor(pids):
                pids = pids.cpu().tolist()
            else:
                pids = [pids] if not isinstance(pids, (list, tuple)) else list(pids)
            classes_batch = test_data['class']
            if not isinstance(classes_batch, (list, tuple)):
                classes_batch = [classes_batch] * bs
            patient_ids_cls_list.extend(pids)

            seg_out = test_seg_outputs
            if isinstance(seg_out, list):
                seg_out = seg_out[-1]
            seg_binary = (torch.sigmoid(seg_out) > 0.5).float()
            for i in range(bs):
                mask_np = test_masks[i].detach().cpu().numpy().squeeze().astype("uint8")
                seg_np = seg_binary[i].detach().cpu().numpy().squeeze().astype("uint8")
                pid = pids[i] if i < len(pids) else pids[0]
                cl = classes_batch[i] if i < len(classes_batch) else classes_batch[0]
                metrics_seg = calculate_metrics(mask_np, seg_np, str(pid))
                metrics_seg['class'] = cl
                results_seg_list.append(metrics_seg)

    num_test_batches = len(test_loader)
    avg_test_dice = (test_dice / num_test_batches) if num_test_batches > 0 else 0.0

    # Save per-fold results for aggregation by save_segmentation_results / save_classification_results
    fold_dir = f"{run_path}/fold_{n}"
    if results_seg_list:
        pd.DataFrame(results_seg_list).to_csv(f"{fold_dir}/results_segmentation.csv", index=False)
    if patient_ids_cls_list and test_gt_label and test_pred_fus_label:
        pd.DataFrame({
            'patient_id': patient_ids_cls_list,
            'ground_truth': test_gt_label,
            'predicted_label': test_pred_fus_label,
        }).to_csv(f"{fold_dir}/results_classification.csv", index=False)
    test_acc_cls = accuracy_score(test_gt_label, test_pred_cls_label)
    test_acc_attr = accuracy_score(test_gt_label, test_pred_attr_label)
    test_acc_fus = accuracy_score(test_gt_label, test_pred_fus_label)
    test_f1 = f1(y_true=test_gt_label, y_pred=test_pred_fus_label, labels=[0, 1, 2], average='weighted')

    logging.info(f"Test Segmentation DICE: {avg_test_dice:.4f}")
    logging.info(f"Test Classification ACC (cls/attr/fus): {test_acc_cls:.4f}/{test_acc_attr:.4f}/{test_acc_fus:.4f}")
    logging.info(f"Test Classification F1: {test_f1:.4f}")

    if n_classes > 2:
        logging.info(f"\nClassification metrics (Fused):\n\n{pformat(multiclass_classification_metrics(test_gt_label, test_pred_fus_label))}")

    # Clear the GPU memory after evaluating on the test data for this fold
    torch.cuda.empty_cache()

    del model


# saving final results as an Excel file
save_segmentation_results(run_path)

# saving final results as an Excel file
save_classification_results(run_path, len(config_data['classes']))

# Measuring total time
end_time = time.perf_counter()
logging.info(f"Total time for all of the folds: {end_time - init_time:.2f}")
