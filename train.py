import numpy as np
import os
import argparse
import pickle
import time
import importlib
import importlib.util
import logging
from sklearn import metrics
from sklearn.neighbors import KNeighborsClassifier

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.utils.tensorboard import SummaryWriter

from model.encoder import Encoder
from utils.dataloader import get_HBKC_data_loader, Task, get_target_dataset, tagetSSLDataset
from utils import utils, loss_function

import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
# from model.encoder import LearnablePrompt
import random
class SASG(nn.Module):
    def __init__(self, input_dim, output_dim, group_scale=4):
        super(SASG, self).__init__()
        
        self.norm_identity = nn.LayerNorm(input_dim)
        
        self.gPS = group_scale
        if input_dim // group_scale < 1:
            self.gPS = 2

        self.divisible_dim = (input_dim // self.gPS) * self.gPS
        self.hidden_dim = self.divisible_dim // self.gPS
        
        self.gate_fc = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),  
            nn.PReLU(),                                       
            nn.Dropout(0.1),                                  
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.Sigmoid()
        )

        self.align_proj = nn.Linear(self.hidden_dim, output_dim)
        self.bn = nn.BatchNorm1d(output_dim)

    def forward(self, x):
        is_4d = False
        if x.dim() == 4:
            is_4d = True
            b, c, h, w = x.shape
            x = x.permute(0, 2, 3, 1).contiguous().view(-1, c)
            
        x = self.norm_identity(x)

        batch_size = x.shape[0]
        x_div = x[:, :self.divisible_dim]
        x_reshaped = x_div.view(batch_size, self.hidden_dim, self.gPS)
        
        mean_feat = x_reshaped.mean(dim=2)
        max_feat = x_reshaped.max(dim=2)[0]
        
        combined = torch.cat([mean_feat, max_feat], dim=1)
        alpha = self.gate_fc(combined)
        
        fused_feat = alpha * max_feat + (1 - alpha) * mean_feat
        
        out = self.align_proj(fused_feat)
        out = self.bn(out)

        if is_4d:
            new_c = out.shape[1]
            out = out.view(int(b), int(h), int(w), int(new_c)).permute(0, 3, 1, 2)

        return out
    
def CVDW_metric(query, support, temperature=1.0): 
    q_exp = query.unsqueeze(1)    
    s_exp = support.unsqueeze(0)  
    
    dist_sq = (q_exp - s_exp) ** 2  
    
    mean_dist = dist_sq.mean(dim=1)  
    std_dist = dist_sq.std(dim=1, unbiased=False)  
    cv = std_dist / (mean_dist + 1e-8)  
    
    cv_mean = cv.mean(dim=1, keepdim=True)
    cv_std = cv.std(dim=1, unbiased=False, keepdim=True) + 1e-8
    z_l = (cv - cv_mean) / cv_std
    
    z_l = torch.clamp(z_l * temperature, min=-10.0, max=10.0) 
    omega = torch.sigmoid(z_l) 
    omega = omega / (omega.sum(dim=1, keepdim=True) + 1e-8) 
    
    omega_exp = omega.unsqueeze(1) 
    D = dist_sq.shape[-1]
    weighted_dist = (omega_exp * dist_sq).sum(dim=2) * D 
    
    return -weighted_dist

class ADCA_Augmentor:
    def __init__(self, patch_size=7, spatial_mask_ratio=0.8, spectral_drop_ratio=0.2, noise_std=0.03):
        
        self.patch_size = patch_size
        self.spatial_mask_ratio = spatial_mask_ratio  
        self.spectral_drop_ratio = spectral_drop_ratio
        self.noise_std = noise_std
        self.crop_size = max(4, patch_size - 1) 

    def _anchor_spatial_masking(self, x):
        N, C, H, W = x.shape
        random_mask_spatial = torch.rand(N, 1, H, W, device=x.device)
        random_mask_spatial = torch.where(random_mask_spatial > self.spatial_mask_ratio, 
                                          torch.tensor(1.0, device=x.device), 
                                          torch.tensor(0.0, device=x.device))
        return x * random_mask_spatial

    def _dynamic_spectral_resampling(self, x):
        N, C, H, W = x.shape
        num_keep = max(1, int(C * (1 - self.spectral_drop_ratio)))
        
        indices = torch.randperm(C, device=x.device)[:num_keep].sort()[0]
        x_kept = x[:, indices, :, :]
        
        x_1d = x_kept.view(N, num_keep, H * W).permute(0, 2, 1) 
        x_interp = F.interpolate(x_1d, size=C, mode='nearest')
        return x_interp.permute(0, 2, 1).view(N, C, H, W)

    def _dynamic_hybrid_noise(self, x):
        N, C, H, W = x.shape
        x_noisy = x + torch.randn_like(x) * self.noise_std
        
        top = random.randint(0, H - self.crop_size)
        left = random.randint(0, W - self.crop_size)
        x_crop = x_noisy[:, :, top:top+self.crop_size, left:left+self.crop_size]
        
        return F.interpolate(x_crop, size=(H, W), mode='nearest')

    def get_contrastive_views(self, x):
        
        aug1 = self._anchor_spatial_masking(x)
        
        if random.random() < 0.5:
            aug2 = self._dynamic_spectral_resampling(x)
        else:
            aug2 = self._dynamic_hybrid_noise(x)
            
        return aug1, aug2

    
parser = argparse.ArgumentParser(description="Few Shot Visual Recognition")
parser.add_argument('--config', type=str, default=os.path.join( './config', 'Indian_pines.py'))
args = parser.parse_args()

# load hyperparameters
spec = importlib.util.spec_from_file_location("config", args.config)
config_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config_module)
config = config_module.config
train_opt = config['train_config']
data_path = config['data_path']
source_data = config['source_data']
target_data = config['target_data']
target_data_gt = config['target_data_gt']
log_dir = config['log_dir']
patch_size = train_opt['patch_size']
batch_task = train_opt['batch_task']
emb_size = train_opt['d_emb']
SRC_INPUT_DIMENSION = train_opt['src_input_dim']
TAR_INPUT_DIMENSION = train_opt['tar_input_dim']
N_DIMENSION = train_opt['n_dim']
SHOT_NUM_PER_CLASS = train_opt['shot_num_per_class']
QUERY_NUM_PER_CLASS = train_opt['query_num_per_class']
EPISODE = train_opt['episode']
LEARNING_RATE = train_opt['lr']
GPU = config['gpu']
TAR_CLASS_NUM = train_opt['tar_class_num'] # the number of class
TAR_LSAMPLE_NUM_PER_CLASS = train_opt['tar_lsample_num_per_class'] # the number of labeled samples per class
WEIGHT_DECAY = train_opt['weight_decay']

utils.same_seeds(0)

# get src/tar class number -> label semantic vector
labels_src = ["water", "bare soil school", "bare soil park", "bare soil farmland", "natural plants", "weeds in farmland", "forest", "grass", "rice field grown", "rice field first stage", "row crops", "plastic house", "manmade non dark", "manmade dark", "manmade blue", "manmade red", "manmade grass", "asphalt", "Pavedground"]

# IP
labels_tar = ["Alfalfa", "Corn notill", "Corn mintill", "Corn", "Grass pasture", "Grass trees", "Grass pasture mowed", "Hay windrowed", "Oats", "Soybean notill", "Soybean mintill", "Soybean clean", "Wheat", "Woods", "Buildings Grass Trees Drives", "Stone Steel Towers"]

# houston
# labels_tar = ["Healthy grass", "Stressed grass", "Synthetic grass", "Trees", "Soil", "Water", "Residential", "Commercial", "Road", "Highway", "Railway", "Parking Lot 1", "Parking Lot 2", "Tennis Court", "Running Track"]

# salinas
# labels_tar = ["Brocoli green weeds 1", "Brocoli green weeds 2", "Fallow", "Fallow rough plow", "Fallow smooth", "Stubble", "Celery", "Grapes untrained", "Soil vinyard develop", "Corn senesced green weeds","Lettuce romaine 4wk", "Lettuce romaine 5wk", "Lettuce romaine 6wk", "Lettuce romaine 7wk" , "Vinyard untrained", "Vinyard vertical trellis"]

# longkou
# labels_tar = ["Corn", "Cotton", "Sesame", "Broad-leaf soybean", "Narrow-leaf soybean", "Rice", "Water", "Roads and houses", "Mixed weed"]

SRC_CLASS_NUM = len(labels_src)  # 19类

# 加载预训练模型Bert
from transformers import BertModel, BertTokenizer
model = BertModel.from_pretrained('pretrain-model/bert-base-uncased')
model.eval()
tokenizer = BertTokenizer.from_pretrained('pretrain-model/bert-base-uncased')

encoded_inputs_src = tokenizer(labels_src, padding=True, truncation=True, return_tensors='pt')
with torch.no_grad():
    outputs_src = model(**encoded_inputs_src)
semantic_mapping_src = outputs_src.last_hidden_state[:, 0, :]  # (num_classess, 768)

encoded_inputs_tar = tokenizer(labels_tar, padding=True, truncation=True, return_tensors='pt')
with torch.no_grad():
    outputs_tar = model(**encoded_inputs_tar)
semantic_mapping_tar = outputs_tar.last_hidden_state[:, 0, :]  # (num_classess, 768)

semantic_mapping_src = semantic_mapping_src.cpu().numpy()
semantic_mapping_tar = semantic_mapping_tar.cpu().numpy()
##################################################################################################




# 加载源域数据集
with open(os.path.join(data_path, source_data), 'rb') as handle:
    source_imdb = pickle.load(handle)

data_train = source_imdb['data']
labels_train = source_imdb['Labels']

keys_all_train = sorted(list(set(labels_train)))
label_encoder_train = {}
for i in range(len(keys_all_train)):
    label_encoder_train[keys_all_train[i]] = i
train_dict = {}
for class_, path in zip(labels_train, data_train):
    if label_encoder_train[class_] not in train_dict:
        train_dict[label_encoder_train[class_]] = []
    train_dict[label_encoder_train[class_]].append(path)
del keys_all_train
del label_encoder_train

metatrain_data = utils.sanity_check(train_dict)

for class_ in metatrain_data:
    for i in range(len(metatrain_data[class_])):
        metatrain_data[class_][i] = np.transpose(metatrain_data[class_][i], (2, 0, 1))
##################################################################################################



# 加载目标域数据集
test_data = os.path.join(data_path,target_data)
test_label = os.path.join(data_path,target_data_gt)
Data_Band_Scaler, GroundTruth = utils.load_data(test_data, test_label)


# 损失函数的设计--初始化
crossEntropy = nn.CrossEntropyLoss().to(GPU)
cos_criterion = nn.CosineSimilarity(dim=1).to(GPU)
infoNCE_Loss = loss_function.ContrastiveLoss(batch_size=TAR_CLASS_NUM).to(GPU)
infoNCE_Loss_SSL = loss_function.ContrastiveLoss(batch_size=128).to(GPU)
SupConLoss_t = loss_function.SupConLoss(temperature=0.1).to(GPU)


# 实验结果指标
nDataSet = 10
acc = np.zeros([nDataSet, 1])
A = np.zeros([nDataSet, TAR_CLASS_NUM])
k = np.zeros([nDataSet, 1])
best_predict_all = []
best_G, best_RandPerm, best_Row, best_Column, best_nTrain = None,None,None,None,None

seeds = [1236, 1237, 1226, 1227, 1211, 1212, 1216, 1240, 1222, 1223]




# 日志设置
experimentSetting = '{}way_{}shot_{}'.format(TAR_CLASS_NUM, TAR_LSAMPLE_NUM_PER_CLASS, target_data.split('/')[0])
utils.set_logging_config(os.path.join(log_dir, experimentSetting), nDataSet)
logger = logging.getLogger('main')
logger.info('seeds_list:{}'.format(seeds))

for iDataSet in range(nDataSet):
    logger.info('emb_size:{}'.format(emb_size))
    logger.info('patch_size:{}'.format(patch_size))
    logger.info('seeds:{}'.format(seeds[iDataSet]))

    utils.same_seeds(seeds[iDataSet])

    # 加载目标域数据集来进行训练和测试
    train_loader, test_loader, target_da_metatrain_data, G, RandPerm, Row, Column,nTrain, target_aug_data_ssl, target_aug_label_ssl = get_target_dataset(
        Data_Band_Scaler=Data_Band_Scaler,
        GroundTruth=GroundTruth,
        class_num=TAR_CLASS_NUM,
        tar_lsample_num_per_class=TAR_LSAMPLE_NUM_PER_CLASS,
        shot_num_per_class=TAR_LSAMPLE_NUM_PER_CLASS,
        patch_size=patch_size)

    target_ssl_dataset = tagetSSLDataset(target_aug_data_ssl, target_aug_label_ssl)
    target_ssl_dataloader = torch.utils.data.DataLoader(target_ssl_dataset, batch_size=64, shuffle=True, drop_last=True)

    num_supports, num_samples, query_edge_mask, evaluation_mask = utils.preprocess(TAR_CLASS_NUM, SHOT_NUM_PER_CLASS, QUERY_NUM_PER_CLASS, batch_task, GPU)
    
    # 实例化模型
    mapping_src = SASG(SRC_INPUT_DIMENSION, N_DIMENSION).to(GPU)
    mapping_tar = SASG(TAR_INPUT_DIMENSION, N_DIMENSION).to(GPU)
    encoder = Encoder(n_dimension=N_DIMENSION, patch_size=patch_size, emb_size=emb_size, dropout=0.3).to(GPU)

    
    
    # 优化器-学习率设置
    mapping_src_optim = torch.optim.SGD(mapping_src.parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=WEIGHT_DECAY)
    mapping_tar_optim = torch.optim.SGD(mapping_tar.parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=WEIGHT_DECAY)
    encoder_optim = torch.optim.SGD(encoder.parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=WEIGHT_DECAY)


    # 权重初始化
    mapping_src.apply(utils.weights_init).to(GPU)
    mapping_tar.apply(utils.weights_init).to(GPU)
    encoder.apply(utils.weights_init).to(GPU)
    
    # 选取设备
    mapping_src.to(GPU)
    mapping_tar.to(GPU)
    encoder.to(GPU)

    
    # 设置训练模型
    mapping_src.train()
    mapping_tar.train()
    encoder.train()
    adca_augmentor = ADCA_Augmentor(patch_size=patch_size, spatial_mask_ratio=0.8)


    logger.info("Training...")
    last_accuracy = 0.0
    best_episode = 0
    total_hit_src, total_num_src, total_hit_tar, total_num_tar, acc_src, acc_tar = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    train_start = time.time()
    writer = SummaryWriter()

    target_ssl_iter = iter(target_ssl_dataloader)

    for episode in range(EPISODE):


        '''---在Task任务中进行采样,划分,进行小样本学习任务---'''
        ##############################################################################
        task_src = Task(metatrain_data, TAR_CLASS_NUM, SHOT_NUM_PER_CLASS, QUERY_NUM_PER_CLASS)
        support_dataloader_src = get_HBKC_data_loader(task_src, num_per_class=SHOT_NUM_PER_CLASS, split="train", shuffle=False)
        query_dataloader_src = get_HBKC_data_loader(task_src, num_per_class=QUERY_NUM_PER_CLASS, split="test", shuffle=False)
        
        task_tar = Task(target_da_metatrain_data, TAR_CLASS_NUM, SHOT_NUM_PER_CLASS, QUERY_NUM_PER_CLASS)
        support_dataloader_tar = get_HBKC_data_loader(task_tar, num_per_class=SHOT_NUM_PER_CLASS, split="train", shuffle=False)
        query_dataloader_tar = get_HBKC_data_loader(task_tar, num_per_class=QUERY_NUM_PER_CLASS, split="test", shuffle=False)
        ##############################################################################
       
       
        '''---获取真实采样的Label---'''
        ##############################################################################
        support_src, support_label_src = next((iter(support_dataloader_src)))
        query_src, query_label_src = next((iter(query_dataloader_src)))
        if support_src.shape[-1] != patch_size:
            support_src = F.interpolate(support_src, size=(patch_size, patch_size), mode='bilinear', align_corners=True)
            query_src = F.interpolate(query_src, size=(patch_size, patch_size), mode='bilinear', align_corners=True)
        support_real_labels_src = task_src.support_real_labels  #源域label
        support_real_labels_tar = task_tar.support_real_labels  #目标域label
        ##############################################################################



        '''---根据采样的Label来获取文本特征---'''
        ##############################################################################
        semantic_support_src = torch.zeros(TAR_CLASS_NUM, 768)
        for i, class_id in enumerate(support_real_labels_src) :
            semantic_support_src[i] = torch.from_numpy(semantic_mapping_src[class_id])

        semantic_support_tar = torch.zeros(TAR_CLASS_NUM, 768)
        for i, class_id in enumerate(support_real_labels_tar):
            semantic_support_tar[i] = torch.from_numpy(semantic_mapping_tar[class_id])
        ##############################################################################



        '''---根据采样的Label来获取源域&目标域图像样本---'''
        ##############################################################################
        support_tar, support_label_tar = next(iter(support_dataloader_tar))
        query_tar, query_label_tar = next(iter(query_dataloader_tar))
        ##############################################################################



        '''---特征提取-获取源域文本特征&图像特征---'''
        ##############################################################################
        support_features_src, semantic_feature_src = encoder(mapping_src(support_src.to(GPU)), semantic_feature=semantic_support_src.to(GPU), s_or_q = "support") # (9, 160)
        query_features_src = encoder(mapping_src(query_src.to(GPU)))
        ##############################################################################


        
        '''---特征提取-获取目标域文本特征&图像特征---'''
        ##############################################################################
        support_features_tar, semantic_feature_tar = encoder(mapping_tar(support_tar.to(GPU)), semantic_feature=semantic_support_tar.to(GPU), s_or_q = "support")  # (9, 160)
        query_features_tar = encoder(mapping_tar(query_tar.to(GPU)))
        ##############################################################################


        
        '''---若训练样本>1, 则取平均求原型---'''
        ##############################################################################
        if SHOT_NUM_PER_CLASS > 1:
            support_proto_src = support_features_src.reshape(TAR_CLASS_NUM, SHOT_NUM_PER_CLASS, -1).mean(dim=1)
            support_proto_tar = support_features_tar.reshape(TAR_CLASS_NUM, SHOT_NUM_PER_CLASS, -1).mean(dim=1)

        else:
            support_proto_src = support_features_src
            support_proto_tar = support_features_tar
        ##############################################################################


        

        
        '''---距离度量-小样本损失&对齐损失---'''
        ##############################################################################
        logits_src = CVDW_metric(query_features_src, support_proto_src, temperature=1.0)
        f_loss_src = crossEntropy(logits_src, query_label_src.long().to(GPU))

        logits_tar = CVDW_metric(query_features_tar, support_proto_tar, temperature=1.0)
        f_loss_tar = crossEntropy(logits_tar, query_label_tar.long().to(GPU))

        f_loss = f_loss_src + f_loss_tar
        
        # 文本图像特征空间损失  L_al
        text_align_loss = infoNCE_Loss(semantic_feature_src, support_proto_src) + infoNCE_Loss(semantic_feature_tar, support_proto_tar)
        ##############################################################################


        
        try:
            target_ssl_data, target_ssl_label = next(target_ssl_iter)
        except StopIteration:
            target_ssl_iter = iter(target_ssl_dataloader)
            target_ssl_data, target_ssl_label = next(target_ssl_iter)

        target_ssl_data = target_ssl_data.float().to(GPU)
        target_ssl_label = target_ssl_label.long().to(GPU)

        aug1_data, aug2_data = adca_augmentor.get_contrastive_views(target_ssl_data)

        aug_data_combined = torch.cat([aug1_data, aug2_data], dim=0)
        features_aug = encoder(mapping_tar(aug_data_combined))

        batch_sz = target_ssl_data.shape[0]
        f1, f2 = torch.split(features_aug, [batch_sz, batch_sz], dim=0)
        f1 = F.normalize(f1, dim=1)
        f2 = F.normalize(f2, dim=1)
        
        features_ssl = torch.cat([f1.unsqueeze(1), f2.unsqueeze(1)], dim=1)
        scl_loss_tar = SupConLoss_t(features_ssl, target_ssl_label)

        loss = f_loss + 2.0 * text_align_loss + 2.0 * scl_loss_tar 


        mapping_src.zero_grad()
        mapping_tar.zero_grad()
        encoder.zero_grad()



        loss.backward()

        mapping_src_optim.step()
        mapping_tar_optim.step()
        encoder_optim.step()


        total_hit_src += torch.sum(torch.argmax(logits_src, dim=1).cpu() == query_label_src).item()
        total_num_src += query_src.shape[0]
        acc_src = total_hit_src / total_num_src

        total_hit_tar += torch.sum(torch.argmax(logits_tar, dim=1).cpu() == query_label_tar).item()
        total_num_tar += query_tar.shape[0]
        acc_tar = total_hit_tar / total_num_tar

        if (episode + 1) % 100 == 0:
            logger.info('episode: {:>3d}, f_loss: {:6.4f}, text_align_loss: {:6.4f}, loss: {:6.4f}, acc_src: {:6.4f}, acc_tar: {:6.4f}'.format(

                episode + 1,
                f_loss.item(),
                text_align_loss.item(),
                loss.item(),
                acc_src,
                acc_tar))

            writer.add_scalar('Loss/f_loss', f_loss.item(), episode + 1)
            writer.add_scalar('Loss/text_align_loss', text_align_loss.item(), episode + 1)
            writer.add_scalar('Loss/loss', loss.item(), episode + 1)
            writer.add_scalar('Acc/acc_src', acc_src, episode + 1)
            writer.add_scalar('Acc/acc_tar', acc_tar, episode + 1)

        if (episode + 1) % 500 == 0 or episode == 0:
            with torch.no_grad():
                # test
                logger.info("Testing ...")
                train_end = time.time()
                mapping_tar.eval()
                encoder.eval()
                total_rewards = 0
                counter = 0
                accuracies = []
                predict = np.array([], dtype=np.int64)
                predict_gnn = np.array([], dtype=np.int64)
                labels = np.array([], dtype=np.int64)

                train_datas, train_labels = next(iter(train_loader))

                support_real_labels = train_labels

                semantic_support = torch.zeros(TAR_CLASS_NUM*TAR_LSAMPLE_NUM_PER_CLASS, 768)
                for i, class_id in enumerate(support_real_labels):
                    semantic_support[i] = torch.from_numpy(semantic_mapping_tar[class_id])

                train_features, _ = encoder(mapping_tar(Variable(train_datas).to(GPU)),
                                            semantic_feature=semantic_support.to(GPU), s_or_q="support")

                test_prototypes = []
                for c in range(TAR_CLASS_NUM): 
                    class_features = train_features[train_labels.to(GPU) == c] 
                    if class_features.shape[0] > 0:
                        test_prototypes.append(class_features.mean(dim=0))
                    else:
                        test_prototypes.append(torch.zeros_like(train_features[0]))
                test_prototypes = torch.stack(test_prototypes).to(GPU) 

                
                for test_datas, test_labels in test_loader:
                    batch_size = test_labels.shape[0]

                    test_features = encoder(mapping_tar((Variable(test_datas).to(GPU))))


                    test_logits = CVDW_metric(test_features, test_prototypes, temperature=1.0)
                    predict_labels = torch.argmax(test_logits, dim=1).cpu().numpy()
                    test_labels = test_labels.numpy()
                    rewards = [1 if predict_labels[j] == test_labels[j] else 0 for j in range(batch_size)]

                    total_rewards += np.sum(rewards)
                    counter += batch_size

                    predict = np.append(predict, predict_labels)
                    labels = np.append(labels, test_labels)

                    accuracy = total_rewards / 1.0 / counter
                    accuracies.append(accuracy)

                test_accuracy = 100. * total_rewards / len(test_loader.dataset)
                writer.add_scalar('Acc/acc_test', test_accuracy, episode + 1)

                logger.info('\t\tAccuracy: {}/{} ({:.2f}%)\n'.format(total_rewards, len(test_loader.dataset), 100. * total_rewards / len(test_loader.dataset)))
                

                test_accuracy = 100. * total_rewards / len(test_loader.dataset)

                print('\t\tAccuracy: {}/{} ({:.2f}%)\n'.format( total_rewards, len(test_loader.dataset),
                    100. * total_rewards / len(test_loader.dataset)))             
                
                test_end = time.time()


                mapping_tar.train()
                encoder.train()
                if test_accuracy > last_accuracy:
                    last_accuracy = test_accuracy
                    best_episode = episode
                    acc[iDataSet] = 100. * total_rewards / len(test_loader.dataset)
                    OA = acc
                    C = metrics.confusion_matrix(labels, predict)
                    A[iDataSet, :] = np.diag(C) / np.sum(C, 1, dtype=float)
                    best_predict_all = predict
                    best_G, best_RandPerm, best_Row, best_Column, best_nTrain = G, RandPerm, Row, Column, nTrain
                    k[iDataSet] = metrics.cohen_kappa_score(labels, predict)

                logger.info('best episode:[{}], best accuracy={}'.format(best_episode + 1, last_accuracy))

    logger.info('iter:{} best episode:[{}], best accuracy={}'.format(iDataSet, best_episode + 1, last_accuracy))
    logger.info ("train time per DataSet(s): " + "{:.5f}".format(train_end-train_start))
    logger.info("accuracy list: {}".format(acc))
    logger.info('***********************************************************************************')


OAMean = np.mean(acc)
OAStd = np.std(acc)

AA = np.mean(A, 1)
AAMean = np.mean(AA,0)
AAStd = np.std(AA)

kMean = np.mean(k)
kStd = np.std(k)

AMean = np.mean(A, 0)
AStd = np.std(A, 0)

logger.info ("train time per DataSet(s): " + "{:.5f}".format(train_end-train_start))
logger.info ("test time per DataSet(s): " + "{:.5f}".format(test_end-train_end))
logger.info ("average OA: " + "{:.2f}".format(OAMean) + " +- " + "{:.2f}".format( OAStd))
logger.info ("average AA: " + "{:.2f}".format(100 * AAMean) + " +- " + "{:.2f}".format(100 * AAStd))
logger.info ("average kappa: " + "{:.4f}".format(100 *kMean) + " +- " + "{:.4f}".format(100 *kStd))
logger.info ("accuracy list: {}".format(acc))
logger.info ("accuracy for each class: ")
for i in range(TAR_CLASS_NUM):
    logger.info ("Class " + str(i) + ": " + "{:.2f}".format(100 * AMean[i]) + " +- " + "{:.2f}".format(100 * AStd[i]))


#################classification map################################
for i in range(len(best_predict_all)):
    best_G[best_Row[best_RandPerm[best_nTrain + i]]][best_Column[best_RandPerm[best_nTrain + i]]] = best_predict_all[i] + 1

hsi_pic = np.zeros((best_G.shape[0], best_G.shape[1], 3))
for i in range(best_G.shape[0]):
    for j in range(best_G.shape[1]):
        if best_G[i][j] == 0:
            hsi_pic[i, j, :] = [0, 0, 0]
        if best_G[i][j] == 1:
            hsi_pic[i, j, :] = [0, 0, 1]
        if best_G[i][j] == 2:
            hsi_pic[i, j, :] = [0, 1, 0]
        if best_G[i][j] == 3:
            hsi_pic[i, j, :] = [0, 1, 1]
        if best_G[i][j] == 4:
            hsi_pic[i, j, :] = [1, 0, 0]
        if best_G[i][j] == 5:
            hsi_pic[i, j, :] = [1, 0, 1]
        if best_G[i][j] == 6:
            hsi_pic[i, j, :] = [1, 1, 0]
        if best_G[i][j] == 7:
            hsi_pic[i, j, :] = [0.5, 0.5, 1]
        if best_G[i][j] == 8:
            hsi_pic[i, j, :] = [0.65, 0.35, 1]
        if best_G[i][j] == 9:
            hsi_pic[i, j, :] = [0.75, 0.5, 0.75]
        if best_G[i][j] == 10:
            hsi_pic[i, j, :] = [0.75, 1, 0.5]
        if best_G[i][j] == 11:
            hsi_pic[i, j, :] = [0.5, 1, 0.65]
        if best_G[i][j] == 12:
            hsi_pic[i, j, :] = [0.65, 0.65, 0]
        if best_G[i][j] == 13:
            hsi_pic[i, j, :] = [0.75, 1, 0.65]
        if best_G[i][j] == 14:
            hsi_pic[i, j, :] = [0, 0, 0.5]
        if best_G[i][j] == 15:
            hsi_pic[i, j, :] = [0, 1, 0.75]
        if best_G[i][j] == 16:
            hsi_pic[i, j, :] = [0.5, 0.75, 1]

halfwidth = patch_size // 2
utils.classification_map(hsi_pic[halfwidth:-halfwidth, halfwidth:-halfwidth, :], best_G[halfwidth:-halfwidth, halfwidth:-halfwidth], 24,  "classificationMap/IP_{}shot.png".format(TAR_LSAMPLE_NUM_PER_CLASS))









