# 在fuck2pro上修改l=l+
import random
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from tqdm import tqdm
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture  # 新增导入
import pandas as pd
import os
import csv
import warnings

import utils
import load_data
from modelfinal import DILCR, loss_funcation
import config  # 新增导入
warnings.filterwarnings("ignore")
DATASET_PATH = "/home/zhangchunlong/hxg/DILCR-master2/"
seed = 123456
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

def setup_seed(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

if __name__ == '__main__':
    cancer_type = "sarc"
    conf = config.CONFIG[cancer_type]
    # conf = dict()
    conf['dataset'] = cancer_type
    exp, methy, mirna, survival = load_data.load_TCGA(DATASET_PATH+"data/", cancer_type,'mean') # Preprocessing method
    sample_num = exp.shape[1]
    exp_df = torch.tensor(exp.values.T, dtype=torch.float32).to(device)
    methy_df = torch.tensor(methy.values.T, dtype=torch.float32).to(device)
    mirna_df = torch.tensor(mirna.values.T, dtype=torch.float32).to(device)
    full_data = [utils.p_normalize(exp_df), utils.p_normalize(methy_df), utils.p_normalize(mirna_df)]
    

    # params
    # conf = dict()
    conf['dataset'] = cancer_type
    conf['view_num'] = 3
    conf['batch_size'] = 128
    conf['encoder_dim'] = [1024]
    conf['feature_dim'] = 512
    conf['peculiar_dim'] = 128
    conf['common_dim'] = 128
    conf['mu_logvar_dim'] = 10
    conf['cluster_var_dim'] = 3 * conf['common_dim']
    conf['up_and_down_dim'] = 512
    conf['use_cuda'] = True
    conf['stop'] = 1e-6
    eval_epoch = 500
    lmda_list = dict()
    lmda_list['rec_lmda'] = conf['λ_rec']
    lmda_list['KLD_lmda'] = conf['λ_KLD']
    lmda_list['I_loss_lmda'] = conf['λ_I_loss']
    conf['kl_loss_lmda'] = 10
    # conf['update_interval'] = 50
    conf['lr'] = 1e-4
    # conf['pre_epochs'] = 2000
    # conf['idec_epochs'] = 1000
    # If the DILCR effect is not good, we recommend adjusting the preprocessing epoch.
    if conf['dataset'] == "aml":
        conf['cluster_num'] = 3
    if conf['dataset'] == "brca":
        conf['cluster_num'] = 5
    if conf['dataset'] == "skcm":
        conf['cluster_num'] = 5
    if conf['dataset'] == "lihc":
        conf['cluster_num'] = 5
    if conf['dataset'] == "coad":
        conf['cluster_num'] = 4
    if conf['dataset'] == "kirc":
        conf['cluster_num'] = 4
    if conf['dataset'] == "gbm":
        conf['cluster_num'] = 3
    if conf['dataset'] == "ov":
        conf['cluster_num'] = 3
    if conf['dataset'] == "lusc":
        conf['cluster_num'] = 3
    if conf['dataset'] == "sarc":
        conf['cluster_num'] = 5
    seed = 123456
    setup_seed(seed=seed)
    
    # ========================Result File====================
    folder = "result/{}_result".format(conf['dataset'])
    if not os.path.exists(folder):
        os.makedirs(folder)

    result = open("{}/{}_{}.csv".format(folder, conf['dataset'], conf['cluster_num']), 'w+')
    writer = csv.writer(result)
    writer.writerow(['p', 'logp', 'log10p', 'epoch', 'step'])
    # =======================Initialize the model and loss function====================
    in_dim = [exp_df.shape[1], methy_df.shape[1], mirna_df.shape[1]]
    model = DILCR(in_dim=in_dim, encoder_dim=conf['encoder_dim'], feature_dim=conf['feature_dim'],
                  common_dim=conf['common_dim'],
                  mu_logvar_dim=conf['mu_logvar_dim'], cluster_var_dim=conf['cluster_var_dim'],
                  up_and_down_dim=conf['up_and_down_dim'], cluster_num=conf['cluster_num'],
                  peculiar_dim=conf['peculiar_dim'], view_num=conf['view_num'], device = device)
    model = model.to(device=device)
    opt = torch.optim.AdamW(lr=conf['lr'], params=model.parameters())
    beta = conf['beta']   
    loss = loss_funcation(beta=beta)
    # =======================pre-training VAE====================
    print("pre-----------------------train-dataset-: {} cluster_num-: {}".format(conf['dataset'], conf['cluster_num']))
    pbar = tqdm(range(conf['pre_epochs']), ncols=120)
    max_log = 0.0
    max_label = []
    for epoch in pbar:
        # 抽取数据 训练batch
        sample_num = exp_df.shape[0]
        randidx = torch.randperm(sample_num)
        for i in range(round(sample_num / conf['batch_size'])):
            idx = randidx[conf['batch_size'] * i:(conf['batch_size'] * (i + 1))]
            data_batch = [utils.p_normalize(exp_df[idx]), utils.p_normalize(methy_df[idx]), utils.p_normalize(mirna_df[idx])]
            out_list, latent_dist = model(data_batch)

            l, loss_dict = loss(view_num=conf['view_num'], data_batch=data_batch, out_list=out_list,
                                latent_dist=latent_dist,
                                lmda_list=lmda_list, batch_size=conf['batch_size'])
            l.backward()
            opt.step()
            opt.zero_grad()
        # Evaluation model
        if (epoch + 1) % eval_epoch == 0:
            with torch.no_grad():
                model.eval()
                out_list, latent_dist = model(full_data)
                if conf['dataset'] == "coad":
                    gmm = GaussianMixture(n_components=conf['cluster_num'], random_state=seed)
                    gmm.fit(latent_dist['cluster_var'].cpu().numpy())
                    pred = gmm.predict(latent_dist['cluster_var'].cpu().numpy())
                    cluster_center = gmm.means_
                else:
                    # ninit=0
                    # if conf['dataset']=="kirc":
                    #     ninit=50
                    # else:
                    #     ninit=20
                    kmeans = KMeans(n_clusters=conf['cluster_num'], n_init=50, random_state=seed, init="k-means++")
                    kmeans.fit(latent_dist['cluster_var'].cpu().numpy())
                    pred = kmeans.labels_
                    cluster_center = kmeans.cluster_centers_
                survival["label"] = np.array(pred)
                df = survival
                res = utils.log_rank(df)
                writer.writerow([res['p'], res['log2p'], res['log10p'], epoch, "pre"])
                result.flush()
                model.train()

            if (res['log10p'] > max_log):
                max_log = res['log10p']
                max_label = pred
                torch.save(model.state_dict(), "{}/{}_max_log.pdparams".format(folder, conf['dataset']))

        pbar.set_postfix(loss="{:3.4f}".format(loss_dict['loss'].item()),
                         rec_loss="{:3.4f}".format(loss_dict['rec_loss'].item()),
                         KLD="{:3.4f}".format(loss_dict['KLD'].item()),
                         I_loss="{:3.4f}".format(loss_dict['I_loss'].item()))
    # =======================training IDEC=====================
    # ========================Initialize cluster centers via K-means==============
    out_list, latent_dist = model(full_data)
    print("idec-----------------------train-dataset-: {} cluster_num-: {}".format(conf['dataset'], conf['cluster_num']))
    if conf['dataset'] == "coad":
        gmm = GaussianMixture(n_components=conf['cluster_num'], random_state=seed)
        gmm.fit(latent_dist['cluster_var'].detach().cpu().numpy())
        pred = gmm.predict(latent_dist['cluster_var'].detach().cpu().numpy())
        model.cluster_layer.data = torch.tensor(gmm.means_, dtype=torch.float32).to(device)
    else:
        kmeans = KMeans(n_clusters=conf['cluster_num'], random_state=seed, init="k-means++").fit(
            latent_dist['cluster_var'].detach().cpu().numpy())
        model.cluster_layer.data = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32).to(device)
        pred = kmeans.labels_
    y_pred_last = pred
    max_label_log = 0.0
    max_label_pred = y_pred_last

    pbar = tqdm(range(conf['idec_epochs']), ncols=120)
    for epoch in pbar:
        if epoch % conf['update_interval'] == 0:
            with torch.no_grad():
                _, latent_dist = model(full_data)
                tmp_q = latent_dist['q']
                y_pred = tmp_q.cpu().numpy().argmax(1)
                weight = tmp_q ** 2 / tmp_q.sum(0)
                p = (weight.t() / weight.sum(1)).t()
                delta_label = np.sum(y_pred != y_pred_last).astype(np.float32) / y_pred.shape[0]
                y_pred_last = y_pred
                # 评估
                df = survival
                df["label"] = np.array(y_pred)
                res = utils.log_rank(df)
                writer.writerow([res['p'], res['log2p'], res['log10p'], epoch, "IDEC"])
                result.flush()
                if res['log10p'] > max_label_log:
                    max_label_log = res['log10p']
                    # print(max_label_log)
                    max_label_pred = y_pred
                    torch.save(model.state_dict(), "{}/{}_max_label_log.pdparams".format(folder, conf['dataset']))

                if epoch > 0 and delta_label < conf['stop']:
                    print('delta_label {:.4f}'.format(delta_label), '< tol',
                        conf['stop'])
                    print('Reached tolerance threshold. Stopping training.')
                    break
                save_dir = DATASET_PATH+"result/"
                # utils.visualize_latent_space(latent_dist, epoch, save_dir=save_dir, title="Latent Space", method='tSNE',
                #                               labels=pred)
                # # utils2.lifeline_analysis(df, title_g=conf['dataset']+" Survival Analysis", save_path=DATASET_PATH+"result/survival_analysis.png")            
                utils.lifeline_analysis(df, title_g=f"{conf['dataset'].upper()} Survival Analysis", save_path=DATASET_PATH+"result/{}_result/survival_analysis.pdf".format(conf['dataset']), p_value=res['p'])

        # 抽取数据 训练batch
        sample_num = exp_df.shape[0]
        randidx = torch.randperm(sample_num)
        for i in range(round(sample_num / conf['batch_size'])):
            idx = randidx[conf['batch_size'] * i:(conf['batch_size'] * (i + 1))]
            data_batch = [utils.p_normalize(exp_df[idx]), utils.p_normalize(methy_df[idx]), utils.p_normalize(mirna_df[idx])]
            out_list, latent_dist = model(data_batch)
            kl_loss = F.kl_div(latent_dist['q'].log(), p[idx])
            l, loss_dict = loss(view_num=conf['view_num'], data_batch=data_batch, out_list=out_list,
                                latent_dist=latent_dist,
                                lmda_list=lmda_list, batch_size=conf['batch_size'])
            # # 假设 idec_epochs = 1000
            lambda_start, lambda_end = 0.5, 10.0
            current = epoch / (conf['idec_epochs'] - 1)
            conf['kl_loss_lmda'] = lambda_start + (lambda_end - lambda_start) * current

            l = l + conf['kl_loss_lmda'] * kl_loss
            l.backward()
            opt.step()
            opt.zero_grad()

        # scheduler.step()
        pbar.set_postfix(loss="{:3.4f}".format(loss_dict['loss'].item()),
                         rec_loss="{:3.4f}".format(loss_dict['rec_loss'].item()),
                         KLD="{:3.4f}".format(loss_dict['KLD'].item()),
                         I_loss="{:3.4f}".format(loss_dict['I_loss'].item()),
                         KL_loss="{:3.4f}".format(kl_loss.item()))
    survival["label"] = np.array(max_label)
    clinical_data = utils.get_clinical(DATASET_PATH + "data/clinical", survival, conf["dataset"])
    cnt_NI = utils.clinical_enrichement(clinical_data['label'],clinical_data)
    survival["label"] = np.array(max_label_pred)
    clinical_data = utils.get_clinical(DATASET_PATH + "data/clinical", survival, conf["dataset"])
    cnt = utils.clinical_enrichement(clinical_data['label'],clinical_data)
    print("{}:    DILCR-NI:  {}/{:.2f}   DILCR-ALL:   {}/{:.2f}".format(conf['dataset'],cnt_NI,max_log,cnt,max_label_log))
    exp = exp.T
    sample_ids = exp.index   
    # 保存 IDEC 训练阶段的聚类标签
    idec_clustering_result = pd.DataFrame({
        'Sample_ID': sample_ids,
        'IDEC_Cluster_Label': max_label_pred
    })
    # idec_clustering_result.to_csv(f"{folder}/{conf['dataset']}_clustering_result.csv", index=False)
    filename = f"{conf['dataset']}_cnt{cnt:.1f}_log{max_label_log:.2f}_clustering_result.csv"
    idec_clustering_result.to_csv(f"{folder}/{filename}", index=False)
    # 关闭之前打开的结果文件
    result.close()